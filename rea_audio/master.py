"""Mastering by reference: bring a render's tonal balance and loudness to what its reference tracks measure.

A reference's profile is its long-term spectrum in third-octave bands (peak-normalized), its integrated
loudness, its crest factor and its stereo width per band. The master is an EQ toward the references' average balance
and width, limited so it corrects rather than imitates, then gain into a soft clipper until the loudness matches."""
import json
import tempfile
from pathlib import Path

import numpy as np

from . import media, synth

EQ_LIMIT_DB = 6.0
LIFT_LIMIT_DB = 1.0  # a lift cannot add what a track lacks, it only makes a lone harsh hit louder
CEILING = 10 ** (-1.0 / 20)  # -1 dBFS true-peak headroom


def powers(mono):
    """Long-term power per band of synth.BANDS."""
    n = 8192
    frames = np.lib.stride_tricks.sliding_window_view(mono, n)[::n]
    power = (np.abs(np.fft.rfft(frames * np.hanning(n), axis=1)) ** 2).mean(axis=0)
    f = np.fft.rfftfreq(n, 1 / synth.SR)
    return np.array([power[(f >= a) & (f < b)].sum() for a, b in zip(synth.BANDS[:-1], synth.BANDS[1:])])


def spectrum(mono):
    """Long-term spectrum, dB per band of synth.BANDS, peak-normalized."""
    db = 10 * np.log10(powers(mono) + 1e-12)
    return db - db.max()


def width(stereo):
    """How loud the sides are against the middle, dB per band: -40 is mono."""
    mid, side = powers(stereo.mean(axis=0)), powers((stereo[0] - stereo[1]) / 2)
    return np.maximum(-40, 10 * np.log10((side + 1e-12) / (mid + 1e-12)))


def _lufs(stereo):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "probe.wav"
        synth.write_wav(path, stereo)
        return media.loudness(path).get("integrated_lufs")


def profile(out_dir):
    """The reference's profile, measured once and kept as master.json beside its breakdown."""
    out = Path(out_dir)
    cached = out / "master.json"
    if cached.exists() and "width" in (kept := json.loads(cached.read_text())):
        return kept
    source = json.loads((out / "breakdown.json").read_text(encoding="utf-8"))["source"]["path"]
    stereo = media.decode(source, synth.SR, 2)
    mono = stereo.mean(axis=0)
    result = {"spectrum": spectrum(mono).round(2).tolist(), "width": width(stereo).round(2).tolist(),
              "lufs": media.loudness(source).get("integrated_lufs"),
              "crest": round(float(20 * np.log10(np.abs(mono).max() / np.sqrt(np.mean(mono ** 2)))), 2)}
    cached.write_text(json.dumps(result))
    return result


def target(profiles):
    """The average of several references' profiles."""
    return {"spectrum": np.mean([p["spectrum"] for p in profiles], axis=0).round(2).tolist(),
            "width": np.mean([p["width"] for p in profiles], axis=0).round(2).tolist(),
            "lufs": round(float(np.mean([p["lufs"] for p in profiles if p.get("lufs") is not None])), 1)}


def apply(stereo, goal):
    """EQ toward the goal's balance and stereo width (cutting freely, lifting gently), then loudness into a soft clipper."""
    own = spectrum(stereo.mean(axis=0))
    gap = np.asarray(goal["spectrum"] or own) - own  # no references: loudness only
    gap = np.convolve(gap - np.median(gap), np.ones(3) / 3, mode="same")
    eq = np.clip(gap, -EQ_LIMIT_DB, LIFT_LIMIT_DB)
    shaped = np.stack([synth.band_eq(ch, eq) for ch in stereo])
    if goal.get("width"):
        move = np.clip(np.asarray(goal["width"]) - width(shaped), -EQ_LIMIT_DB, EQ_LIMIT_DB)
        mid, side = shaped.mean(axis=0), synth.band_eq((shaped[0] - shaped[1]) / 2, move)
        shaped = np.stack([mid + side, mid - side])
    shaped = shaped / (np.abs(shaped).max() or 1.0) * CEILING
    gain_db = 0.0
    for _ in range(4):  # gain into the clipper, re-measured, until the loudness lands within half a dB
        loud = CEILING * np.tanh(shaped * 10 ** (gain_db / 20) / CEILING)
        measured = _lufs(loud)
        if measured is None or abs(goal["lufs"] - measured) < 0.5:
            break
        gain_db += goal["lufs"] - measured
    return loud.astype(np.float32), {"eq": eq.round(1).tolist(), "gain_db": round(gain_db, 1), "lufs": measured}
