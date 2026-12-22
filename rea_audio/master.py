"""Mastering by reference: bring a render's tonal balance and loudness to what its reference tracks measure.

A reference's profile is its long-term spectrum in third-octave bands (peak-normalized), its integrated
loudness and its crest factor. The master is an EQ toward the references' average balance, limited so it
corrects rather than imitates, then gain into a soft clipper until the loudness matches."""
import json
import tempfile
from pathlib import Path

import numpy as np

from . import media, synth

EQ_LIMIT_DB = 6.0
CEILING = 10 ** (-1.0 / 20)  # -1 dBFS true-peak headroom


def spectrum(mono):
    """Long-term spectrum, dB per band of synth.BANDS, peak-normalized."""
    n = 8192
    frames = np.lib.stride_tricks.sliding_window_view(mono, n)[::n]
    power = (np.abs(np.fft.rfft(frames * np.hanning(n), axis=1)) ** 2).mean(axis=0)
    f = np.fft.rfftfreq(n, 1 / synth.SR)
    db = np.array([10 * np.log10(power[(f >= a) & (f < b)].sum() + 1e-12) for a, b in zip(synth.BANDS[:-1], synth.BANDS[1:])])
    return db - db.max()


def _lufs(stereo):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "probe.wav"
        synth.write_wav(path, stereo)
        return media.loudness(path).get("integrated_lufs")


def profile(out_dir):
    """The reference's profile, measured once and kept as master.json beside its breakdown."""
    out = Path(out_dir)
    cached = out / "master.json"
    if cached.exists():
        return json.loads(cached.read_text())
    source = json.loads((out / "breakdown.json").read_text())["source"]["path"]
    stereo = media.decode(source, synth.SR, 2)
    mono = stereo.mean(axis=0)
    result = {"spectrum": spectrum(mono).round(2).tolist(),
              "lufs": media.loudness(source).get("integrated_lufs"),
              "crest": round(float(20 * np.log10(np.abs(mono).max() / np.sqrt(np.mean(mono ** 2)))), 2)}
    cached.write_text(json.dumps(result))
    return result


def target(profiles):
    """The average of several references' profiles."""
    return {"spectrum": np.mean([p["spectrum"] for p in profiles], axis=0).round(2).tolist(),
            "lufs": round(float(np.mean([p["lufs"] for p in profiles if p.get("lufs") is not None])), 1)}


def apply(stereo, goal):
    """EQ toward the goal's balance (at most EQ_LIMIT_DB per band), then loudness into a soft clipper."""
    gap = np.asarray(goal["spectrum"]) - spectrum(stereo.mean(axis=0))
    gap = np.convolve(gap - np.median(gap), np.ones(3) / 3, mode="same")
    eq = np.clip(gap, -EQ_LIMIT_DB, EQ_LIMIT_DB)
    shaped = np.stack([synth.band_eq(ch, eq) for ch in stereo])
    shaped = shaped / (np.abs(shaped).max() or 1.0) * CEILING
    gain_db = 0.0
    for _ in range(4):  # gain into the clipper, re-measured, until the loudness lands within half a dB
        loud = CEILING * np.tanh(shaped * 10 ** (gain_db / 20) / CEILING)
        measured = _lufs(loud)
        if measured is None or abs(goal["lufs"] - measured) < 0.5:
            break
        gain_db += goal["lufs"] - measured
    return loud.astype(np.float32), {"eq": eq.round(1).tolist(), "gain_db": round(gain_db, 1), "lufs": measured}
