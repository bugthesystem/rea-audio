"""How close a rebuild sounds to the original, from two views averaged:
  time   10 ms steps, 64 mel bands: attacks, gaps, punch, brightness
  pitch  46 ms steps, semitones: notes, tuning, tone against noise
Both compare dB above what the full mix would mask. 100 is identical, 0 is no better than silence; which side a sound
comes from is not judged. Read it beside the score of `noise`: noise shaped to the original's level per third of an
octave and bar, with no music in it."""
import numpy as np

from .common import SR

_MEL = 2595 * np.log10(1 + np.array([30, 16000]) / 700)
_EDGES = {"time": 700 * (10 ** (np.linspace(*_MEL, 66) / 2595) - 1), "pitch": 440 * 2 ** ((np.arange(22, 121) - 69) / 12)}


def _bands(edges, n):
    """Triangles over FFT bins (bands x bins) that sum to one; the nearest bin where a band is narrower than that."""
    f = np.fft.rfftfreq(n, 1 / SR)
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    w = np.maximum(0, np.minimum((f - lo) / (mid - lo), (hi - f) / (hi - mid)))
    for row, centre in zip(w, edges[1:-1]):
        if row.max() < 0.3:
            row[:] = 0
            row[np.abs(f - centre).argmin()] = 1
    return (w / w.sum(1, keepdims=True)).astype(np.float32)


VIEWS = {"time": (1024, 441, _bands(_EDGES["time"], 1024)), "pitch": (8192, 2048, _bands(_EDGES["pitch"], 8192))}


def _power(x, view):
    n, hop, bands = VIEWS[view]
    window, at, out = np.hanning(n).astype(np.float32), np.arange(0, x.shape[1], hop), 0
    for channel in np.pad(x, ((0, 0), (n // 2, n))):
        out = out + np.concatenate([np.abs(np.fft.rfft(channel[at[i:i + 1000, None] + np.arange(n)] * window)) ** 2 @ bands.T
                                    for i in range(0, len(at), 1000)])
    return out / len(x)


def floors(mix):
    """The level per band below which nothing is heard, set by the full mix."""
    loud = {view: np.percentile(_power(mix, view), 95, axis=0) for view in VIEWS}
    return {view: np.maximum(p * 1e-4, p.max() * 1e-6) + 1e-12 for view, p in loud.items()}


def closeness(original, rebuilt, floor):
    """0-100 for two stereo arrays of the same length."""
    scores = []
    for view, f in floor.items():
        a, b = (10 * np.log10(np.maximum(_power(x, view), f) / f) for x in (original, rebuilt))
        scores.append(1 - float(np.abs(a - b).sum() / max(a.sum(), 1e-9)))
    return round(100 * max(0.0, float(np.mean(scores))), 1)


def noise(x, beats):
    """Noise with the level of `x` per third of an octave and bar (the first beat is a downbeat): what a
    rebuild has to beat."""
    white = np.random.default_rng(0).normal(0, 0.1, x.shape)
    edges = np.unique(np.r_[0, (np.asarray(beats[::4]) * SR).astype(int).clip(0, x.shape[1]), x.shape[1]])
    out = np.zeros_like(x)
    for a, b in zip(edges[:-1], edges[1:]):
        band = np.digitize(np.fft.rfftfreq(b - a, 1 / SR), 20 * 2 ** (np.arange(31) / 3))
        for c in range(len(x)):
            want, have = np.fft.rfft(x[c, a:b]), np.fft.rfft(white[c, a:b])
            level = [np.bincount(band, np.abs(z) ** 2, 32) for z in (want, have)]
            out[c, a:b] = np.fft.irfft(have * np.sqrt(level[0] / (level[1] + 1e-12))[band], b - a)
    return out
