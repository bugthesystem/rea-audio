"""Remix: change the numbers a replay is made of, and play them again. Every hit and note has a place on the beat grid, so the
tempo, the key, the kick and the layers can change without stretching any audio."""
import copy
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np

from . import media, package, pipeline, rebuild, replay, synth, vary

SR = synth.SR
KICKS = {"four": "x...", "broken": "x.....x....x....x.....x..x......", "half": "x.........x....."}  # in 16ths, from the downbeat
PHRASE = 16  # beats of another track's drums that stay together


def _shift(text, music):
    """Semitones up or down: given as a number, or as the key to go to, the short way."""
    try:
        shift = float(text)
    except ValueError:
        (to, mode), key = vary.parse_key(text), music.get("key") or {}
        if not key:
            raise media.AnalysisError("this breakdown has no key; give semitones instead, such as --key -3")
        tonic, own = vary.parse_key(f"{key['tonic']} {key['mode']}")
        if own != mode:
            raise media.AnalysisError(f"the track is in {key['tonic']} {own}, and moving it cannot make it {mode}")
        shift = (to - tonic + 5) % 12 - 5
    if abs(shift) > 12:
        raise media.AnalysisError("an octave, 12 semitones, is as far as the key can move")
    return shift


def _kick(text):
    pattern = KICKS.get(text, text)
    if set(pattern) != {"x", "."} or len(pattern) % 4:
        raise media.AnalysisError(f"the kick is {', '.join(KICKS)} or your own 16ths, such as x...x..x..x.x..., not {text!r}")
    return pattern


def _move(block, beat, shift):
    """A block of a score at an even tempo, `beat` seconds each, and in another key."""
    block = copy.deepcopy(block)
    beats = np.array(block["melody"]["beats"])

    def new(t):
        return np.interp(t, beats, np.arange(len(beats))) * beat

    def curve(gaps, start):  # its moments, in 10 ms from the start of the phrase
        at = np.round((new(start + np.cumsum(gaps) / 100) - new(start)) * 100).astype(int)
        return np.diff(np.maximum.accumulate(at - np.arange(len(at))) + np.arange(len(at)), prepend=0).tolist()
    for hit in block["drums"]["lows"] + block["drums"]["hits"]:
        hit[0] = float(new(hit[0]))
    for note in block["bass"]["events"]:
        start, end = new(note[1]), new(note[1] + note[2])
        note[1:4] = float(start), float(end - start), note[3] + shift
    for phrase in block["voice"]["phrases"]:
        start = phrase["start"]
        phrase["start"] = float(new(start))
        for part in [*phrase["voices"], phrase["breath"]]:
            part["gaps"] = curve(part["gaps"], start)
        for voice in phrase["voices"]:
            voice["pitch"] = [curve(voice["pitch"][0], start), [note + shift for note in voice["pitch"][1]]]
    for note in block["melody"]["notes"]:
        note[2] += shift
    block["melody"]["beats"] = (np.arange(len(beats)) * beat).tolist()
    return block


def _rekick(drums, beat, first, pattern):
    """Move the kick of a block at an even tempo to a pattern that begins on beat `first`, maybe before the block. It plays
    where a beat had a kick, so breaks stay breaks. The other drums stay as they are."""
    moments = []  # what sounds together, and how strong it is
    for hit in sorted(drums["lows"], key=lambda hit: hit[0]):
        if not moments or hit[0] - moments[-1][0][0] > 0.03:
            moments.append([])
        moments[-1].append(hit)
    power = [sum(hit[2] for hit in hits) for hits in moments]
    beats = [hits[0][0] / beat for hits in moments]
    kicks = {round(beats[i]): i for i in np.argsort(power) if abs(beats[i] - round(beats[i])) < 0.1}  # the strongest on each
    least = 0.3 * np.percentile([power[i] for i in kicks.values()], 90) if kicks else 0
    kicks = {k: i for k, i in kicks.items() if power[i] > least}
    if not kicks:
        return
    loudest = [max(hits, key=lambda hit: hit[2])[1] for hits in moments]
    bodies = {loudest[i] for i in kicks.values()}  # a kick off the beat is known by them
    gone = [i for i in range(len(moments)) if power[i] > least and loudest[i] in bodies and {int(beats[i]), round(beats[i])} & set(kicks)]
    times = np.array([moments[i][0][0] for i in gone])
    with_kick = lambda hit: np.abs(times - hit[0]).min() < 0.03
    # the click of the kick: sounds heard with it, on 1 and 3 as on 2 and 4. A clap is not, and a hat is heard elsewhere too
    heard = {}
    for hit in drums["hits"]:
        for sound, *_ in hit[1:]:
            heard.setdefault(sound, []).append((round(hit[0] / beat) - first) % 2 if with_kick(hit) else 2)
    clicks = {s for s, at in heard.items() if at.count(2) < 0.3 * len(at) and at.count(0) > at.count(1) / 2}
    alone = [i for k, i in kicks.items() if (k - first) % 2 == 0] or list(kicks.values())
    model = moments[sorted(alone, key=lambda i: power[i])[len(alone) // 2]]
    start = round(model[0][0] / beat) * beat
    click = [[t - start, *own] for t, *struck in drums["hits"] if abs(t - model[0][0]) < 0.03
             for own in [[s for s in struck if s[0] in clicks]] if own]
    places = [s / 4 for s in range(4 * max(kicks) + 4) if pattern[(s - 4 * first) % len(pattern)] == "x" and s // 4 in kicks]
    drums["lows"] = [hit for i, hits in enumerate(moments) if i not in gone for hit in hits]
    drums["hits"] = [[t, *kept] for t, *struck in drums["hits"]
                     for kept in [[s for s in struck if s[0] not in clicks or not with_kick([t])]] if kept]
    for place, after in zip(places, places[1:] + [max(kicks) + 4]):  # a kick ends where the next one begins
        drums["lows"] += [[max(0, place * beat + t - start), c, strength, turn, round(min(long, (after - place) * beat), 3)]
                          for t, c, strength, turn, long in model]
        drums["hits"] += [[max(0, place * beat + t), *struck] for t, *struck in click]
    drums["lows"].sort(key=lambda hit: hit[0])
    drums["hits"].sort(key=lambda hit: hit[0])


def _score(out_dir, log):
    """The numbers of a track, rebuilt now if they are missing, its music, and which of its first four beats is a downbeat."""
    out = Path(out_dir)
    music, _ = package.effective(pipeline.load(out))
    path = out / "replay.json"
    blocks = json.loads(path.read_text())["measured"] if path.exists() else []
    if not isinstance(blocks, list) or not blocks or "beats" not in blocks[0].get("melody", {}):  # missing, or an older format
        log(f"writing {out.name} down as numbers first; this takes some minutes")
        replay.replay(out, log=log)
        blocks = json.loads(path.read_text())["measured"]
    return blocks, music, rebuild.grid(music["beats"], 0, music.get("downbeat_phase") or 0)[1]


def _play(blocks, phase, beat, shift, kick, names):
    """The layers of a whole track, changed. It begins with the first beat of the grid."""
    moved, first = [_move(block, beat, shift) for block in blocks], [0]
    for block in blocks[:-1]:  # blocks share two beats
        first.append(first[-1] + len(block["melody"]["beats"]) - 3)
    if kick:
        for block, a in zip(moved, first):
            _rekick(block["drums"], beat, phase - a, kick)
    long = [len(block["melody"]["beats"]) - 1 for block in blocks]
    out = {name: np.zeros((2, round((first[-1] + long[-1]) * beat * SR)), np.float32) for name in names}
    with ProcessPoolExecutor(3) as pool:
        played = pool.map(rebuild.play, moved, [round(b * beat * SR) for b in long], repeat(names))
        for k, layers in enumerate(played):
            a = round(first[k] * beat * SR)
            for name, y in layers.items():
                y = y[:, :out[name].shape[1] - a]
                t, fade = np.arange(y.shape[1]), np.ones(y.shape[1], np.float32)
                if k:  # hand over in 10 ms, just before the bar line
                    fade = np.clip((t - beat * SR + 882) / 441, 0, 1)
                if k < len(moved) - 1:
                    fade = fade - np.clip((t - (long[k] - 1) * beat * SR + 882) / 441, 0, 1)
                out[name][:, a:a + len(t)] += (y * fade).astype(np.float32)
    return out


def _borrow(own, other, phase, others_phase, beat):
    """Another track's drums, as loud as ours and only in the bars where ours play: its full phrases, one after the other."""
    def cut(x, start, beats):  # from a downbeat, in pieces of so many beats
        at = np.arange(start * beat * SR, x.shape[1] + 1, beats * beat * SR).round().astype(int)
        level = np.array([np.sqrt((x[:, a:b] ** 2).mean()) for a, b in zip(at[:-1], at[1:])])
        return at, level, np.percentile(level, 90) if len(level) else 0
    at, level, loud = cut(own, phase % 4, 4)
    there, full, most = cut(other, others_phase % 4, PHRASE)
    good = np.flatnonzero(full > 0.7 * most)
    out = np.zeros_like(own)
    if not len(good) or not loud:
        return out
    for bar, a in enumerate(at[:-1]):
        if level[bar] > 0.2 * loud:
            b = there[good[bar * 4 // PHRASE % len(good)]] + round(bar * 4 % PHRASE * beat * SR)
            piece = other[:, max(0, b - 441):b + round(4 * beat * SR)]  # 10 ms early, for hits that come before the bar line
            fade = np.minimum(1, np.minimum(np.arange(piece.shape[1]) + 1, piece.shape[1] - np.arange(piece.shape[1])) / 441)
            i = max(0, a - 441)
            out[:, i:i + piece.shape[1]] += (piece * fade)[:, :out.shape[1] - i] * (loud / most)
    return out


def remix(out_dir, tempo=None, key=None, kick=None, without=(), drums=None, output=None, mp3=False, log=print):
    """Play a decomposed track again, changed. Returns the files written, the tempo and the shift in semitones."""
    if tempo and not 40 <= tempo <= 240:
        raise media.AnalysisError("the tempo must be 40 to 240 BPM")
    names = [name for name in rebuild.LAYERS if name not in without]
    if not names:
        raise media.AnalysisError("that leaves no layer to play")
    kick = _kick(kick) if kick else None
    blocks, music, phase = _score(out_dir, log)
    shift = _shift(key, music) if key else 0
    own = np.concatenate([np.diff(block["melody"]["beats"]) for block in blocks])
    tempo = tempo or round(60 / float(np.median(own)), 2)
    layers = _play(blocks, phase, 60 / tempo, shift, None if drums else kick, names)
    if drums and "drums" in layers:
        theirs, _, others_phase = _score(drums, log)
        other = _play(theirs, others_phase, 60 / tempo, 0, kick, ["drums"])["drums"]
        layers["drums"] = _borrow(layers["drums"], other, phase, others_phase, 60 / tempo)
    path = Path(output or Path(out_dir) / "remix.wav")
    synth.write_wav(path, replay.round_off(sum(layers.values())))
    files = [path]
    if mp3:
        files.append(path.with_suffix(".mp3"))
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(path), "-b:a", "256k", str(files[1])], check=True)
    return files, tempo, shift
