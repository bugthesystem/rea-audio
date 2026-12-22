"""Drum lab: measure each drum of a reference track from its drums stem, then fit our synthesized drum to it.

A drum's fingerprint is its energy in third-octave bands over short windows after the hit (finer near
the attack), averaged over every hit with what plays underneath subtracted. Only these measurements
cross over: the fitted drums are still synthesized in code, so the output stays free to use."""
import json
from pathlib import Path

import numpy as np

from . import media, replay, synth

SR = synth.SR
WINDOWS_MS = (0, 2, 5, 9, 14, 20, 28, 40, 55, 75, 100, 135, 180, 240, 320)
SEGMENT = 0.34  # seconds of each hit that are averaged
# part: (lowest band, highest band, where "no hit" is measured, in 16th steps from the hit). The kick's
# is a 16th before, since after it its own tail is still sounding.
# Bands the hit's start is found in; the kick's is wide because its pitch starts high and falls.
ALIGN = {"kick": (35, 1500), "clap": (1500, 5000), "hat": (7000, 11000)}
PARTS = {"kick": (30, 12000, -1), "clap": (300, 16000, -4), "hat": (1500, 18000, -2)}


def _bands(lo, hi):
    return [(a, b) for a, b in zip(synth.BANDS[:-1], synth.BANDS[1:]) if a >= lo * 0.8 and b <= hi * 1.25]


def energies(x, lo, hi):
    """Energy per (time window, band) of a hit that starts at x[0]."""
    n = int(SEGMENT * SR)
    x = np.pad(x[:n], (0, max(0, n - len(x))))
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / SR)
    edges = (np.array(WINDOWS_MS) / 1000 * SR).astype(int)
    out = []
    for a, b in _bands(lo, hi):
        band = np.fft.irfft(np.where((f >= a) & (f < b), spec, 0), n) ** 2
        out.append([band[s:e].mean() for s, e in zip(edges[:-1], edges[1:])])
    return np.array(out).T  # windows x bands


def to_db(e, floor=50.0):
    db = 10 * np.log10(np.maximum(e, 1e-12))
    return np.maximum(db - db.max(), -floor)


def distance(a, b):
    """Mean difference in dB between two peak-normalized fingerprints, weighted by loudness (a cell counts
    as much as it is loud in either), so what is heard decides, not the noise floor: 0 is identical."""
    w = 10 ** (np.maximum(a, b) / 20)
    return float((np.abs(a - b) * w).sum() / w.sum())


def _align(y, t, lo, hi):
    """The hit's true start near grid time t: where its band first reaches half its local peak."""
    a, b = int((t - 0.03) * SR), int((t + 0.09) * SR)  # beat grids often run a few tens of ms early
    if a < 0 or b > len(y):
        return None
    seg = y[a:b]
    spec = np.fft.rfft(seg)
    f = np.fft.rfftfreq(len(seg), 1 / SR)
    band = np.abs(np.fft.irfft(np.where((f >= lo) & (f < hi), spec, 0), len(seg)))
    env = np.convolve(band, np.ones(32) / 32, mode="same")
    return (a + int(np.argmax(env >= 0.3 * env.max())) - int(0.002 * SR)) / SR


def reference(out_dir, max_hits=400):
    """Fingerprints of the kick, clap and hat of an analysed track, from its drums stem, plus where they hit."""
    out = Path(out_dir)
    breakdown = json.loads((out / "breakdown.json").read_text(encoding="utf-8"))
    beats = (breakdown.get("music") or {}).get("beats") or []
    stems = replay.find_stems(out)
    if "drums" not in stems or len(beats) < 8:
        raise ValueError(f"{out}: needs a drums stem (decompose --stems) and a beat grid")
    y = media.decode(stems["drums"], SR, 1)[0]
    low = media.decode(stems["drums"], replay.A_SR, 1)[0]
    steps = replay.step_times(beats)
    steps = steps[steps < len(y) / SR - 0.5]
    strength = replay.step_strengths(low, steps)
    step = float(np.median(np.diff(steps)))
    result = {"steps": steps.tolist(), "hits": {}, "fingerprints": {}}
    for part, (lo, hi, off) in PARTS.items():
        hit, vel = replay._hits(strength[part])
        idx = [i for i in np.flatnonzero(hit) if vel[i] > 0.6]
        result["hits"][part] = [(int(i), round(float(vel[i]), 3)) for i in np.flatnonzero(hit)]
        if len(idx) < 8:
            continue
        band_lo, band_hi = ALIGN[part]
        times = [_align(y, steps[i], band_lo, band_hi) for i in idx[:max_hits]]
        times = [t for t in times if t is not None and t + off * step > 0 and t + off * step + SEGMENT < len(y) / SR]
        n = int(SEGMENT * SR)
        on = np.mean([y[int(t * SR):int(t * SR) + n] for t in times], axis=0)
        offs = np.mean([y[int((t + off * step) * SR):int((t + off * step) * SR) + n] for t in times], axis=0)
        e_on = energies(on, lo, hi)
        # What sounds at the hit minus what sounds without it; never below a tenth of the hit's own energy,
        # because other parts that also play at the "no hit" spot would otherwise carve false holes.
        excess = np.maximum(e_on - energies(offs, lo, hi), 0.1 * e_on)
        result["fingerprints"][part] = to_db(excess).round(2).tolist()
    return result


# Fitting ---------------------------------------------------------------------

SPACE = {  # parameter: (low, high, log scale)
    "kick": {"tune": (35, 70, False), "punch": (0.3, 2.5, True), "sweep": (12, 120, True), "hold": (0.0, 0.15, False),
             "decay": (2, 30, True), "drive": (1, 8, True), "click": (0.0, 1.2, False),
             "click_tone": (1000, 12000, True), "click_decay": (80, 900, True), "length": (0.25, 0.6, False)},
    "clap": {"low": (300, 2500, True), "high": (3000, 14000, True), "bursts": (1, 5, False), "spacing": (0.004, 0.02, False),
             "snap": (20, 400, True), "tail": (4, 40, True), "tail_level": (0.02, 1.0, True), "predelay": (0.0, 0.06, False),
             "length": (0.15, 0.34, False)},
    "hat": {"low": (700, 11000, True), "high": (3500, 20000, True), "decay": (6, 160, True),
            "metal": (0.0, 1.5, False), "hiss": (0.0, 1.5, False)},
}


def _params(part, u):
    out = {}
    for (name, (a, b, log)), v in zip(SPACE[part].items(), u):
        out[name] = float(np.exp(np.log(a) + v * (np.log(b) - np.log(a))) if log else a + v * (b - a))
    if "bursts" in out:
        out["bursts"] = int(round(out["bursts"]))
    return out


def sound(part, params, seed=1):
    voice = {"kick": synth.kick, "clap": synth.clap, "hat": synth.hat}[part]
    return voice(1.0, seed, **params)


def print_of(part, params, seed=1):
    lo, hi, _ = PARTS[part]
    return to_db(energies(sound(part, params, seed), lo, hi))


def fit(part, target, rounds=300, restarts=4, seed=0):
    """Search the voice's parameters for the closest fingerprint, then fit an EQ for what is left."""
    target = np.asarray(target)
    rng = np.random.default_rng(seed)
    dim = len(SPACE[part])
    cost = lambda u: distance(print_of(part, _params(part, u)), target)
    runs = []
    for _ in range(restarts):  # (1+1) evolution strategies with the one-fifth success rule, from fresh starts
        u = min((rng.random(dim) for _ in range(30)), key=cost)
        c, sigma = cost(u), 0.25
        for _ in range(rounds):
            trial = np.clip(u + rng.normal(0, sigma, dim), 0, 1)
            tc = cost(trial)
            if tc < c:
                u, c, sigma = trial, tc, min(0.5, sigma * 1.5)
            else:
                sigma = max(0.01, sigma * 0.92)
        runs.append((c, u))
    best_cost, best = min(runs, key=lambda r: r[0])
    params = _params(part, best)
    # What the voice cannot reach, a fixed EQ can: the energy-weighted mean dB gap per band.
    mine = print_of(part, params)
    weight = 10 ** (np.maximum(target, mine) / 20)
    gap = ((target - mine) * weight).sum(0) / weight.sum(0)
    lo, hi, _ = PARTS[part]
    first = next(i for i, (a, _) in enumerate(zip(synth.BANDS[:-1], synth.BANDS[1:])) if a >= lo * 0.8)
    gains = np.zeros(len(synth.BANDS) - 1)
    gains[first:first + len(gap)] = np.clip(np.convolve(gap, [0.25, 0.5, 0.25], mode="same"), -15, 15)
    eq_params = dict(params, eq=tuple(round(float(g), 1) for g in gains))
    after = distance(print_of(part, eq_params), target)
    if after < best_cost:
        params, best_cost = eq_params, after
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in params.items()}, round(best_cost, 2)


def default_distance(part, target):
    """How far our previous, unfitted drum was from the reference (the baseline to beat)."""
    defaults = {"kick": {"drive": 4.0, "punch": 1.2, "length": 0.5}, "clap": {}, "hat": {}}[part]
    return round(distance(print_of(part, defaults), np.asarray(target)), 2)


def ab_clip(out_dir, kit, ref, seconds=16.0, start=None):
    """Reference drums, then our fitted kit playing the reference's own pattern, then both at once."""
    out = Path(out_dir)
    y = media.decode(replay.find_stems(out)["drums"], SR, 1)[0]
    steps = np.array(ref["steps"])
    if start is None:
        start = float(steps[len(steps) // 3])
    a, b = int(start * SR), int((start + seconds) * SR)
    ours = np.zeros(b - a, np.float32)
    for part, hits in ref["hits"].items():
        if part not in kit:
            continue
        one = sound(part, kit[part])
        for i, vel in hits:
            t = int(steps[i] * SR) - a
            if 0 <= t < len(ours):
                synth.place(ours, one.astype(np.float32), t, vel)
    theirs = y[a:b]
    rms = lambda x: np.sqrt(np.mean(x ** 2)) + 1e-9
    ours *= rms(theirs) / rms(ours)
    gapped = np.concatenate([theirs, np.zeros(int(0.6 * SR)), ours])
    return np.stack([gapped, gapped]) * 0.9 / max(1e-9, np.abs(gapped).max())


def crest(x):
    return float(20 * np.log10(np.abs(x).max() / (np.sqrt(np.mean(x ** 2)) + 1e-12) + 1e-12))


def band_levels(x):
    spec = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return np.array([10 * np.log10(spec[(f >= a) & (f < b)].sum() + 1e-12) for a, b in zip(synth.BANDS[:-1], synth.BANDS[1:])])


def clip(x, drive):
    """Soft clipper: peaks rounded off by tanh, so the hits hit harder at the same peak level."""
    peak = np.abs(x).max() or 1.0
    return np.tanh(x / peak * drive) / np.tanh(drive) * peak


def fit_bus(ours, theirs, limit_db=12.0):
    """The drum bus: an EQ (dB per band) that brings our kit's long-term spectrum to the reference drums',
    covering the percussion we do not model, then a clipper driven until the punch (crest factor) matches."""
    gap = band_levels(theirs) - band_levels(ours)
    gap = np.clip(np.convolve(gap - np.median(gap), [0.25, 0.5, 0.25], mode="same"), -limit_db, limit_db)
    eq = tuple(round(float(g), 1) for g in gap)
    shaped = synth.band_eq(ours, eq)
    target, lo, hi = crest(theirs), 1.0, 12.0
    for _ in range(18):  # the drive whose clipped crest factor meets the reference's
        mid = (lo + hi) / 2
        if crest(clip(shaped, mid)) > target:
            lo = mid
        else:
            hi = mid
    return {"eq": eq, "drive": round((lo + hi) / 2, 2)}


def apply_bus(x, bus):
    return clip(synth.band_eq(x, bus["eq"]), bus["drive"])


def morph(kits, weights):
    """A kit between fitted kits: each parameter mixed by weight (geometrically where its range is
    logarithmic), EQ curves and the bus averaged. Any mix of real-sounding kits is itself plausible,
    which gives a wide range of drum sounds that all stay close to real ones."""
    weights = np.asarray(weights, float) / np.sum(weights)
    out = {}
    for part, space in SPACE.items():
        have = [(k[part], w) for k, w in zip(kits, weights) if part in k]
        if not have:
            continue
        total = sum(w for _, w in have)
        mixed = {}
        for name, (_, _, log) in space.items():
            vals = [(p[name], w / total) for p, w in have if name in p]
            if not vals:
                continue
            v = float(np.exp(sum(w * np.log(x) for x, w in vals))) if log else float(sum(w * x for x, w in vals))
            mixed[name] = int(round(v)) if name == "bursts" else round(v, 4)
        eqs = [(np.asarray(p["eq"], float), w / total) for p, w in have if p.get("eq")]
        if eqs:
            mixed["eq"] = tuple(round(float(x), 1) for x in sum(e * w for e, w in eqs) / sum(w for _, w in eqs))
        out[part] = mixed
    buses = [(k["bus"], w) for k, w in zip(kits, weights) if k.get("bus")]
    if buses:
        total = sum(w for _, w in buses)
        out["bus"] = {"eq": tuple(round(float(x), 1) for x in sum(np.asarray(b["eq"], float) * w for b, w in buses) / total),
                      "drive": round(sum(b["drive"] * w for b, w in buses) / total, 2)}
    return out
