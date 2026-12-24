"""Replay: play a track back from what was measured and score how close it sounds. Also the drum groove of a track,
read per 16th from its drums stem."""

import json
import subprocess
from pathlib import Path

import numpy as np

from . import analyze, media, rebuild, synth
from .rebuild import ear

A_SR = analyze.SR
HOP = 128
DRUM_BANDS = {"kick": (35, 120), "clap": (1500, 5000), "hat": (7000, 11000)}
FPS = A_SR / HOP
QUIET = 0.02  # a layer that stays 34 dB under the track's peak is what separation left behind: too little to score


def step_times(beats, steps_per_beat=4):
    """16th-note times between measured beats (the last beat's spacing is reused at the end)."""
    beats = np.asarray(beats, dtype=float)
    edges = np.append(beats, beats[-1] + (beats[-1] - beats[-2]))
    return np.concatenate([np.linspace(a, b, steps_per_beat, endpoint=False) for a, b in zip(edges[:-1], edges[1:])])


def band_onsets(y, bands=DRUM_BANDS):
    """Onset strength per band: rise of log band energy, frames at HOP."""
    mag = analyze.stft(y, 512, HOP)
    freqs = np.fft.rfftfreq(512, 1 / A_SR)
    out = {}
    for name, (lo, hi) in bands.items():
        energy = np.log1p(100 * mag[:, (freqs >= lo) & (freqs < hi)].sum(axis=1))
        out[name] = np.concatenate([[0], np.maximum(0, np.diff(energy))])
    return out


def _at(curve, times, before=0.02, after=0.05):
    """Largest value of a frame curve from `before` ahead of each time to `after` past it
    (low bands register late: the window that resolves them is long)."""
    lo, hi = int(before * FPS), int(after * FPS)
    idx = np.clip((np.asarray(times) * FPS).astype(int), 0, len(curve) - 1)
    return np.array([curve[max(0, i - lo):i + hi + 1].max() for i in idx])


def _unit(x):
    return np.clip(x / (np.quantile(x, 0.95) + 1e-9), 0, 1.5)


def _hits(strength):
    """Hit or not per step, with velocity, against the track's own scale for that band."""
    top = np.quantile(strength, 0.95) + 1e-9
    floor = np.quantile(strength, 0.5)
    vel = np.clip((strength - floor) / (top - floor), 0, 1)
    return vel > 0.15, 0.15 + 0.85 * vel


def step_strengths(y, steps):
    """Hit strength per step for kick, clap, hat and bass onsets."""
    onsets = band_onsets(y, {**DRUM_BANDS, "bass": (120, 250)})
    strength = {part: _at(onsets[part], steps, after=0.05 if part == "kick" else 0.02) for part in onsets}
    # A kick is a low thump and a click together; a bass note has the thump without the click.
    strength["kick"] = np.sqrt(_unit(strength["kick"]) * _unit(strength["clap"]))
    return strength


def find_stems(out_dir, separate=False):
    """Paths of the package's drums, bass and other stems (from `decompose --stems`); with `separate`,
    run the separation first when they are missing. Returns {} when there are none."""
    out = Path(out_dir)
    found = {p.stem: p for p in (out / "stems").glob("**/*.wav")} if (out / "stems").exists() else {}
    if not {"drums", "bass", "other"} <= set(found) and separate:
        from . import acoustics, pipeline
        acoustics.stems(pipeline.load(out)["source"]["path"], out / "stems")
        return find_stems(out_dir)
    return {k: found[k] for k in ("drums", "bass", "other") if k in found}


def groove(y, beats, phase=0):
    """The drum pattern as one bar, from mono audio at the analysis rate: per part and 16th position, how often a hit
    lands there and how hard."""
    steps = step_times(beats)
    steps = steps[steps < len(y) / A_SR - 0.05]
    strength, bars, out = step_strengths(y, steps), max(1, len(steps) // 16), {}
    for part in DRUM_BANDS:
        hit, vel = _hits(strength[part])
        table = {}
        for i in np.flatnonzero(hit):
            table.setdefault(int((i // 4 - phase) % 4 * 4 + i % 4), []).append(vel[i])
        out[part] = {pos: (round(len(h) / bars, 3), round(float(np.mean(h)), 3)) for pos, h in sorted(table.items())}
    return out


def source_groove(out_dir):
    """A decomposed track's groove, measured once and kept in groove.json beside it."""
    from . import package, pipeline
    out = Path(out_dir)
    cached = out / "groove.json"
    if cached.exists():
        return {part: {int(k): tuple(v) for k, v in table.items()} for part, table in json.loads(cached.read_text()).items()}
    breakdown = pipeline.load(out)
    music, _ = package.effective(breakdown)
    beats = music.get("beats") or []
    if len(beats) < 32:
        return None
    y = media.decode(find_stems(out).get("drums", breakdown["source"]["path"]), A_SR, 1)[0]
    result = groove(y, beats, music.get("downbeat_phase", 0))
    cached.write_text(json.dumps(result, indent=1))
    return result


def hat_pattern(grooves, keep=0.3):
    """The sources' hat feel as one bar: off-beat 16ths only (on the beat the kick bleeds into every
    band, so those readings are not the hat's), velocity from how often the sources hit each one.
    Off-beat positions the sources hit at least `keep` of the time play; the most-hit one at 0.7."""
    rows = {pos: float(np.mean([g.get("hat", {}).get(pos, (0.0,))[0] for g in grooves])) for pos in range(16) if pos % 4}
    top = max(rows.values()) if rows else 0
    return {pos: round(0.7 * p / top, 3) for pos, p in rows.items() if top and p >= keep}


def layers_of(out_dir, track):
    """The track's separated drums, bass and voice in stereo at 44.1 kHz, separated now if they are missing."""
    paths, n = find_stems(out_dir, separate=True), track.shape[1]
    stems = {"drums": paths["drums"], "bass": paths["bass"], "voice": paths["other"].with_name("vocals.wav")}
    layers = {name: np.zeros_like(track) for name in stems}
    for name, path in stems.items():
        if path.exists():
            x = media.decode(path, synth.SR, 2)[:, :n]  # stems made elsewhere may differ by some samples
            layers[name][:, :x.shape[1]] = x
    return layers


def score(track, layers, played, made, beats):
    """Closeness to the track and to each layer, and what noise of the same colour and level would get. The beats begin on a
    downbeat."""
    floor, least = ear.floors(track), QUIET * np.abs(track).max()
    pairs = {"overall": (track, made), **{k: (x, played[k]) for k, x in layers.items() if np.abs(x).max() > least}}
    return ({k: ear.closeness(a, b, floor) for k, (a, b) in pairs.items()},
            {k: ear.closeness(a, ear.noise(a, beats), floor) for k, (a, _) in pairs.items()})


def round_off(x):
    """The layers add up past full scale: round the peaks off, as mastering did."""
    over = np.maximum(np.abs(x) - 0.8, 0)
    return np.where(over > 0, np.sign(x) * (0.8 + 0.19 * np.tanh(over / 0.19)), x).astype(np.float32)


def replay(out_dir, mp3=False, log=print):
    """Rebuild a decomposed track from numbers. Writes replay.wav, turns.wav (original and rebuild take turns every
    four bars) and replay.json (the numbers and the scores)."""
    from . import package, pipeline
    out = Path(out_dir)
    breakdown = pipeline.load(out)
    music, _ = package.effective(breakdown)
    beats, phase = music.get("beats") or [], music.get("downbeat_phase") or 0
    if len(beats) < 8:
        raise media.AnalysisError("no beat grid in this breakdown, so there is nothing to replay")
    track = media.decode(breakdown["source"]["path"], synth.SR, 2)
    layers = layers_of(out, track)
    measured, played, layers["melody"] = rebuild.rebuild(track, layers, beats, phase)
    made = round_off(sum(played.values()))
    whole, first = rebuild.grid(beats, track.shape[1] / synth.SR, phase)
    scores, noise = score(track, layers, played, made, whole[first:])
    (out / "replay.json").write_text(json.dumps({"score": scores, "noise": noise, "measured": measured}))
    bars = np.asarray(beats[phase + 16::16])  # the two hand over in 10 ms, just before the bar line
    turn = np.interp(np.arange(made.shape[1]) / synth.SR, np.r_[0, np.stack([bars - 0.01, bars], 1).ravel()], np.arange(2 * len(bars) + 1) // 2 % 2)
    synth.write_wav(out / "replay.wav", made)
    synth.write_wav(out / "turns.wav", (made * turn + track * (1 - turn)).astype(np.float32))
    files = [out / "replay.wav", out / "turns.wav"]
    if mp3:
        for path in list(files):
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(path), "-b:a", "256k",
                            str(path.with_suffix(".mp3"))], check=True)
            files.append(path.with_suffix(".mp3"))
    log("closeness, 0-100 (noise of the same colour and level in brackets): "
        + " · ".join(f"{k} {v} ({noise[k]})" for k, v in scores.items()))
    return files, scores
