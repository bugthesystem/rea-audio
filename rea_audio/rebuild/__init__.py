"""Play a track again from numbers alone.

Each separated layer has a module with two functions. `measure(x, beats)` writes a score that fits in JSON: instruments,
notes or hits, and their levels, never audio. `play(score, samples)` turns that score back into sound. Drums, bass and
voice are written down first. The melody is the rest of the track: all that is in none of them, and what they could not
play. `ear` tells how close the result came."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import bass, drums, melody, voice
from .common import SR, overlap

LAYERS = {"drums": drums, "bass": bass, "voice": voice, "melody": melody}  # in this order: the melody takes what is left
BLOCK = 90  # seconds measured together, about; the next block may have other sounds
THIRDS = 50 * 2 ** (np.arange(25) / 3)  # where the tone of a block is given, Hz


def grid(beats, seconds, phase=0):
    """The beats carried on evenly to both ends of the file, and which of the first four is a downbeat."""
    beats = np.asarray(beats, float)
    first, last = np.median(np.diff(beats[:16])), np.median(np.diff(beats[-16:]))
    before = int(np.ceil(max(beats[0], 0) / first))
    after = int(np.ceil(max(seconds - beats[-1], 0) / last))
    whole = np.concatenate([beats[0] - first * np.arange(before, 0, -1), beats, beats[-1] + last * np.arange(1, after + 1)])
    return whole, (before + phase) % 4


def missing(x, y):
    """What a layer x has above 350 Hz that its rebuild y lacks: x, turned down in each bin and moment by the power that is
    there already and a little more. Levels are compared and not waves, so noise played with other random numbers is not missing."""
    size, hop = 2048, 512
    window, at = np.sqrt(np.hanning(size + 1)[:-1]).astype(np.float32), np.arange(0, x.shape[1] + size, hop)

    def spectra(z):
        return np.fft.rfft(np.pad(z, ((0, 0), (size, size)))[:, at[:, None] + np.arange(size)] * window)

    def power(Z):  # smooth over 60 ms and three bins
        P = np.cumsum(np.pad((np.abs(Z) ** 2).sum(0), ((3, 2), (0, 0)), "edge"), 0, dtype=float)
        P = np.pad((P[5:] - P[:-5]) / 5, ((0, 0), (1, 1)), "edge")
        return P[:, :-2] + P[:, 1:-1] + P[:, 2:] + 1e-9
    X = spectra(x)
    gain = np.sqrt(np.clip(1 - 1.4 * power(spectra(y)) / power(X), 0, 1)) * np.clip(np.fft.rfftfreq(size, 1 / SR) / 40 - 3, 0, 1)
    X *= gain.astype(np.float32)
    return overlap(np.fft.irfft(X, size) * window / 2, hop)[:, size:size + x.shape[1]]


def _thirds(n):
    """Where each frequency of n samples lies among THIRDS."""
    return np.interp(np.log(np.maximum(np.fft.rfftfreq(n, 1 / SR), 1)), np.log(THIRDS), np.arange(len(THIRDS)))


def _tone(track, mix):
    """What the mix lacks beside the track in each third of an octave, in dB, at most 6."""
    want, have = (np.bincount(_thirds(z.shape[1]).round().astype(int), (np.abs(np.fft.rfft(z)) ** 2).sum(0)) + 1e-3
                  for z in (track, mix))
    return np.clip(10 * np.log10(want / have), -6, 6).round(1)


def measure(track, layers, beats):
    """The score of a block: one for each layer, and the `tone`, a last correction in dB for each third of an octave. Also
    what was left for the melody to play."""
    score, rest, mix = {}, track, 0
    for name, layer in LAYERS.items():
        x = layers.get(name, rest)
        score[name] = layer.measure(x, beats)
        y = layer.play(score[name], x.shape[1])
        mix = mix + y
        if name in layers:
            rest = rest - x + missing(x, y)
    return {**score, "tone": _tone(track, mix).tolist()}, rest


def play(score, n, names=tuple(LAYERS)):
    """The layers of a block from its score alone. The sum of all is the track."""
    gain = 10 ** (np.interp(_thirds(n), np.arange(len(THIRDS)), score["tone"]) / 20)
    return {name: np.fft.irfft(np.fft.rfft(LAYERS[name].play(score[name], n)) * gain, n).astype(np.float32) for name in names}


def _block(job):
    track, layers, beats = job
    score, rest = measure(track, layers, beats)
    return score, {**play(score, track.shape[1]), "rest": rest}


def rebuild(track, layers, beats, phase=0, block=BLOCK, jobs=3):
    """Measure and play a track, given with its separated drums, bass and voice (stereo at 44.1 kHz). Returns the score, a
    list of blocks with their `start` in seconds, the played layers, and what was left for the melody to play."""
    n = track.shape[1]
    beats, phase = grid(beats, n / SR, phase)
    shift = int(np.ceil(max(0, -beats[0]) * SR))  # the first beat may lie before the file starts
    at = np.round(beats * SR).astype(int) + shift
    size = 4 * max(1, round(block / 4 / float(np.median(np.diff(beats)))))  # whole bars, in beats
    edges = [0, *range(phase + size, len(beats) - size // 2, size), len(beats) - 1]
    spans = [(max(a - 1, 0), min(b + 1, len(beats) - 1)) for a, b in zip(edges[:-1], edges[1:])]  # a beat over at both ends
    louder = max(1, 0.25 / max(np.abs(track).max(), 1e-3))  # or the layers of a very quiet track would pass for bleed
    pad = lambda x: np.pad(x * np.float32(louder), ((0, 0), (shift, max(0, at[-1] - n) + SR // 10)))
    track, layers = pad(track), {name: pad(x) for name, x in layers.items()}
    work = [(track[:, at[a]:at[b]], {name: x[:, at[a]:at[b]] for name, x in layers.items()}, (at[a:b + 1] - at[a]) / SR) for a, b in spans]
    scores, played = [], {name: np.zeros_like(track) for name in (*LAYERS, "rest")}
    with ProcessPoolExecutor(jobs) as pool:
        for k, (score, layers) in enumerate(pool.map(_block, work)):
            a, b = at[spans[k][0]], at[spans[k][1]]
            t, fade = np.arange(a, b), np.ones(b - a, np.float32)
            if k:  # blocks hand over in 10 ms, just before the bar line
                fade = np.clip((t - at[edges[k]] + 882) / 441, 0, 1)
            if k < len(spans) - 1:
                fade = fade - np.clip((t - at[edges[k + 1]] + 882) / 441, 0, 1)
            for name, y in layers.items():
                played[name][:, a:b] += (y * fade / louder).astype(np.float32)
            score["tone"] = [round(v - 20 * float(np.log10(louder)), 1) for v in score["tone"]]
            scores.append({"start": round((a - shift) / SR, 4), **score})
    played = {name: y[:, shift:shift + n] for name, y in played.items()}
    return scores, played, played.pop("rest")
