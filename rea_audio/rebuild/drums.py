"""Drums: a separated drum layer as a score, and back. The score holds two kinds of sound, each with its hits:

bodies  what a drum sings, below 1200 Hz: one gliding tone, its level and pitch from knot to knot. A hit on a body also
        says how far its phase is turned, so a kick adds to the bass as the real one does.
sounds  all the rest: noise with a level curve per band. A hit says how long it lasts and how loud it is in four parts,
        from the lows to the highs.

Finding them: hits are where bands rise together, timed to the sample. What hits share, wave for wave, becomes the bodies.
The power that is left is split into the few sounds that explain it best, corrected in dB until they measure like the
real layer. In the end every hit is played and made as loud as the real one."""
from functools import lru_cache

import numpy as np

from .common import SR

HOP = 128
PRE = 2  # frames a sound begins before its hit
STEP, LEAD = 48, 10  # a body is looked at every STEP samples and begins LEAD steps before its hit
# From Hz, to Hz, pitch near Hz, at most: beats long, bodies. The second is for booms that outlast a beat.
RANGES = ((22, 400, 0, 1.0, 28), (22, 160, 0, 4.0, 12), (110, 400, 250, 0.5, 12), (400, 1200, 800, 0.3, 8))
SOUNDS = 12  # at most
_mel = lambda f: 2595 * np.log10(1 + np.asarray(f, float) / 700)
BANDS = 700 * (10 ** (np.linspace(_mel(250), _mel(16500), 32) / 2595) - 1)  # centres in Hz
PARTS, WIDE = 4, 8  # a hit has its own strength in each part, that many bands wide
ATTACK = 14  # frames: the first 40 ms of a hit
WINDOWS = ((2048, 0, 300), (1024, 300, 900), (512, 900, 2500), (256, 2500, 99999))  # samples, for bands from, to
TINY = 1e-9
_windows = np.lib.stride_tricks.sliding_window_view


# Finding the hits --------------------------------------------------------------------

def _weights(f):
    """Triangular bands (bands x frequencies) that sum to one."""
    p = np.interp(_mel(f), _mel(BANDS), np.arange(len(BANDS)))
    return (np.maximum(0, 1 - np.abs(p - np.arange(len(BANDS))[:, None])) * ((f > 200) & (f < 18000))).astype(np.float32)


def _power(x, centres=None):
    """Power density (frames x bands), channels averaged. Frames sit every HOP samples, or at the given centres."""
    centres = np.arange(1 + x.shape[1] // HOP) * HOP if centres is None else centres
    out = np.zeros((len(centres), len(BANDS)), np.float32)
    for n, lo, hi in WINDOWS:
        own = (BANDS >= lo) & (BANDS < hi)
        w = _weights(np.fft.rfftfreq(n, 1 / SR))[own]
        w /= w.sum(1, keepdims=True)
        window = np.hanning(n).astype(np.float32)
        window /= np.sqrt((window ** 2).sum())
        for channel in x:
            frames = _windows(np.pad(channel, (n // 2, n)), n)
            for a in range(0, len(centres), 2000):
                spectrum = np.fft.rfft(frames[centres[a:a + 2000]] * window, axis=1)
                out[a:a + 2000, own] += np.abs(spectrum) ** 2 @ w.T / len(x)
    return out


def _onsets(x):
    """The frames where bands rise together, the exact sample each of those hits starts on, and centres for all frames,
    moved by about a hop at most so that every hit starts exactly on its frame."""
    V = _power(x)
    L = np.log10(V + np.percentile(V, 95, axis=0) * 1e-3 + TINY)
    L = np.pad(L, ((3, 2), (0, 0)), constant_values=L.min())
    L = (L[:-1] + L[1:]) / 2
    up = np.maximum(0, L[4:] - L[:-4])
    rise = (up.mean(1) + up.reshape(len(up), 8, -1).mean(2).max(1)) / 2
    peak = rise == _windows(np.pad(rise, 9), 19).max(1)
    at = np.flatnonzero(peak & (rise > 0.3))
    at = at if len(at) else np.zeros(1, int)
    total = np.cumsum(np.pad((np.diff(x) ** 2).sum(0), 1024), dtype=float)  # it starts where the highs step up most
    n = np.maximum(at[:, None] * HOP + np.arange(-256, 257), 0) + 1024
    after, before = total[n + 66] - total[n], total[n] - total[n - 66]
    floor = 0.03 * after.max(1, keepdims=True) + TINY
    start = np.maximum(n[np.arange(len(at)), ((after + floor) / (before + floor)).argmax(1)] - 1024, 0)
    grid = np.arange(len(V))
    held = np.stack([at - 3, np.minimum(at + 24, np.append(at[1:] - 4, len(V)))], 1)
    moved = np.interp(grid, held.ravel(), np.repeat(start - at * HOP, 2)).astype(int)
    return at, start, np.clip(grid * HOP + moved, 0, x.shape[1])


# Bodies ------------------------------------------------------------------------------
# A range of frequencies is one turning vector: its length is the level, its angle the phase. A body is such a vector over
# time, and a hit on it is [seconds, body, strength, turns its phase is ahead, seconds it lasts].

def _turning(x, low, high):
    m = np.pad(x.mean(0), (0, 4096))
    f = np.fft.fftfreq(len(m), 1 / SR)
    keep = np.where(f > 0, 2 / (1 + (f / high) ** 12) / (1 + (low / np.maximum(f, 1)) ** 12), 0)
    return np.fft.ifft(np.fft.fft(m) * keep)[:x.shape[1]].astype(np.complex64)


def _attacks(z, start):
    """Where this range is set off anew: at the hits that make it louder or start its fall in pitch over, and where it swells
    alone, as a soft low note does."""
    total = np.cumsum(np.pad(np.abs(z) ** 2, (2048, 4096)), dtype=float)
    mean = lambda at, a, b: (total[at + 2048 + b] - total[at + 2048 + a]) / (b - a)
    after, before = mean(start, 240, 2160), mean(start, -480, -192)
    turned = np.cumsum(np.pad(z[1:] * z[:-1].conj(), (2049, 4096)))
    pitch = lambda a, b: np.angle(turned[start + 2048 + b] - turned[start + 2048 + a])
    again = (after > before / 2) & (pitch(100, 700) > 1.3 * np.abs(pitch(-700, -100)))  # as in a roll: as loud, but high again
    start = start[((after > 2 * before) | again) & (after > 3e-4 * np.percentile(after, 95))]
    grid = np.arange(0, len(z), HOP)
    level = mean(grid, -512, 512)
    level = np.log10(level + 1e-3 * np.percentile(level, 95) + TINY)
    rise = np.pad(level[8:] - level[:-8], 4)
    swells = grid[(rise == _windows(np.pad(rise, 17), 35).max(1)) & (rise > 0.5)]
    return np.sort(np.append(start, [max(s - 441, 0) for s in swells if (np.abs(start - s) > 2000).all()])).astype(int)


def _room(S, start):
    """Where in each row a hit may sound: until the next one, or silence."""
    may = _windows(np.pad(np.abs(S), ((0, 0), (5, 5))), 11, axis=1).max(2) > 0.003
    may[:, :LEAD + 8] = True
    may &= np.arange(S.shape[1]) * STEP < np.diff(start, append=1 << 40)[:, None] + (LEAD - 3) * STEP
    return np.logical_and.accumulate(may, axis=1)


def _match(S, body, may):
    """Strength and turn of the body in each row (one complex number), where it stops helping, and the energy it explains
    until there, or 0 where that is too little."""
    n = len(body)
    on = may & (np.arange(n) < 2 * n // 3)
    g = (S * on) @ body.conj() / (on @ np.abs(body) ** 2 + TINY)
    won = np.where(may, np.cumsum(np.abs(S) ** 2 - np.abs(S - g[:, None] * body) ** 2, axis=1), 0)
    size = won.argmax(1)
    won, had = won.max(1), np.cumsum(np.abs(S) ** 2, axis=1)[np.arange(len(S)), size]
    return g, size, np.where((won > 0.5 * had) & (size > LEAD + 20), won, 0)


def _bodies(z, start, length, centre, most):
    """The few bodies in one range, and their hits. The hit that explains most of all others, soft ones counting nearly as
    much as loud ones, gives the next body: averaged over its hits, which are moved, turned and cut to fit, and taken
    away before the search goes on."""
    n, start = LEAD + length, _attacks(z, start)
    left = np.pad(z, (LEAD * STEP + 200, (n + 1) * STEP + 200))  # 200 samples to move in
    spots = start[:, None] + np.arange(n) * STEP + 200
    may, bodies, hits = _room(left[spots], start), [], []
    whole = (np.abs(left[spots] * may) ** 2).sum(1) + TINY
    least, hope = 1e-4 * np.percentile(whole, 95) if len(start) else 0, np.ones(len(start))
    while len(start) and len(bodies) < most and (hope == 0).sum() < 60:
        S, at = left[spots] * may, np.zeros(len(start), int)
        alike = np.abs(S @ S.conj().T) ** 2 / ((np.abs(S) ** 2).sum(1) + TINY)
        shared = np.where((alike > 0.64 * alike.diagonal()[:, None]) & (alike > least), alike, 0)
        gain = (shared / np.sqrt(whole)[:, None]).sum(0) * hope
        if gain.max() <= 0:
            break
        body = S[gain.argmax()]
        for i in range(8):
            if i in (2, 4):  # when it fits best, within 4 ms
                moves = np.arange(-160, 161, 16)
                at = moves[np.argmax([np.abs(left[spots + m] @ body.conj()) for m in moves], axis=0)]
                S = left[spots + at[:, None]]
            g, size, won = _match(S, body, may)
            share = np.where(won > least, g, 0)[:, None] * (np.arange(n) <= size[:, None])
            weight, count = (np.abs(share) ** 2).sum(0), (share != 0).sum(0)
            body = np.where(weight > 0.02 * weight.max(), (S * share.conj()).sum(0) / (weight + TINY), 0)
            near = lambda v: np.convolve(v, np.ones(9), "same")  # what the hits do not share is left out
            common = near(np.abs(body) ** 2 * weight) / (near((np.abs(S) ** 2 * (share != 0)).sum(0)) + TINY)
            body *= np.sqrt(np.where(count > 1, np.clip((common * count - 1) / np.maximum(count - 1, 1), 0, 1), 1))
            body /= np.abs(body).max() + TINY
        if not (won > least).any():
            hope[gain.argmax()] = 0  # it does not even fit itself
            continue
        curve = _curve(body, centre)
        for k in np.argsort(-won)[:(won > least).sum()]:  # the clearest first: what a neighbour took is gone
            i = spots[k, 0] + at[k]
            g, size, won = _match(left[None, i:i + n * STEP:STEP], body, may[k:k + 1])
            if won[0] > least:
                hits.append([round(float(start[k] + at[k]) / SR, 5), len(bodies), round(float(np.abs(g[0])), 3),
                             round(float(np.angle(g[0]) / 2 / np.pi), 2), round(float(size[0] - LEAD) * STEP / SR, 3)])
                tone = _tone(curve, *hits[-1][2:])
                left[i:i + len(tone)] -= tone[:len(left) - i]
        bodies.append(curve)
    return bodies, hits


def _curve(body, centre):
    """Level in dB and pitch in Hz between knots, set wherever straight lines would miss the body."""
    t, db = np.arange(len(body)), 20 * np.log10(np.abs(body) + 1e-5)
    turn = np.unwrap(np.angle(body * np.exp(-2j * np.pi * centre * STEP / SR * t))) / 2 / np.pi + centre * STEP / SR * t
    knots = np.array([0, len(body) - 1])
    for _ in range(10):
        line = 10 ** (np.interp(t, knots, db[knots]) / 20) * np.exp(2j * np.pi * np.interp(t, knots, turn[knots]))
        miss = np.abs(line - body)
        worst = [a + 1 + miss[a + 1:b].argmax() for a, b in zip(knots[:-1], knots[1:]) if b > a + 1]
        knots = np.union1d(knots, [k for k in worst if miss[k] > 0.03]).astype(int)
    pitch, now = [], turn[0]
    for a, b in zip(knots[:-1], knots[1:]):  # rounded so that the phase never drifts
        pitch.append(round((turn[b] - now) / (b - a) / STEP * SR))
        now += pitch[-1] * (b - a) * STEP / SR
    return {"knots": knots.tolist(), "level": db[knots].round().astype(int).tolist(), "pitch": pitch,
            "turn": round(float(turn[0] % 1), 2)}


def _tone(body, strength, turn, seconds):
    """A body played once, as a turning vector."""
    knots, t = np.array(body["knots"]) * STEP, np.arange(LEAD * STEP + int(seconds * SR) + 220)
    turns = np.append(0, np.cumsum(np.diff(knots) * body["pitch"])) / SR + body["turn"] + turn
    level = 10 ** (np.interp(t, knots, body["level"]) / 20) * np.clip(np.minimum(t / 64, (len(t) - t) / 440), 0, 1)
    return (strength * level * np.exp(2j * np.pi * np.interp(t, knots, turns))).astype(np.complex64)


# Sounds ------------------------------------------------------------------------------
# W holds the sounds' power (sound x lag x band), V the layer's, with PRE frames before it and a sound's length after it.
# A hit is (onset, sound, strength in power for each part, frames).

_patches = lambda V, at, length: V[at[:, None] + np.arange(length)]  # from PRE frames before each hit (hit x lag x band)


def _render(W, hits, at, n):
    out = np.zeros((n, W.shape[2]), np.float32)
    for k, c, g, size in hits:
        out[at[k]:at[k] + size] += W[c][:size] * np.repeat(g, WIDE)
    return out


def _floor(V):
    """What nobody would hear beside the rest of the layer, per band."""
    loud = np.percentile(V, 95, axis=0)
    return np.maximum(loud * 1e-4, loud.max() * 1e-6) + TINY


def _split(V, at):
    """How strong each sound is in every hit. Each next sound is the direction that explains most of what the earlier
    ones leave (four moments of the first 70 ms, all bands)."""
    P = _patches(V, at, 24) / (np.percentile(V, 95, axis=0) + TINY)
    X = np.stack([P[:, a:b].mean(1) for a, b in ((2, 4), (4, 8), (8, 14), (14, 24))], 1) - P[:, :1]
    X = np.sqrt(np.maximum(X, 0)).reshape(len(at), -1)
    X /= np.sqrt(np.linalg.norm(X, axis=1, keepdims=True)) + TINY
    left, H = X, np.zeros((0, X.shape[1]))
    for _ in range(SOUNDS):
        size = np.linalg.norm(left, axis=1)
        alike = np.maximum(left @ left.T, 0) / (np.outer(size, size) + TINY)
        best = ((size[:, None] * alike) ** 2).sum(0).argmax()
        h = np.where(alike[best] > 0.8, size, 0) @ left
        H = np.vstack([H, h / (np.linalg.norm(h) + TINY)])
        A = np.maximum(X @ H.T, 1e-3)
        for _ in range(80):
            A *= (X @ H.T) / (A @ (H @ H.T) + TINY)
        left = np.maximum(X - A @ H, 0)
    A = A ** 2 / ((A ** 2).max(0) + TINY)
    return np.where(A > 0.002, A, 0).astype(np.float32)


def _sounds(V, at, length):
    """The sounds' power and all hits, refined together on the whole layer by multiplicative updates (beta-divergence
    0.5: quiet parts count, noise does not rule)."""
    A, P = _split(V, at), _patches(V, at, length)
    W = np.stack([np.average(P[np.argsort(-a)[:20]], axis=0) for a in A.T]).astype(np.float32)
    hits = lambda: [(int(k), int(c), np.full(PARTS, A[k, c]), length) for k, c in zip(*np.nonzero(A))]
    floor = np.percentile(V, 95, axis=0) * 1e-4 + TINY
    for i in range(20):
        M = _render(W, hits(), at, len(V)) + floor
        up, down = _patches((V + floor) * M ** -1.5, at, length), _patches(M ** -0.5, at, length)
        if i % 2:
            W *= np.sqrt(np.einsum("kc,klb->clb", A, up) / (np.einsum("kc,klb->clb", A, down) + 1e-12))
            total = np.cumsum(np.pad(W, ((0, 0), (5, 4), (0, 0)), "edge"), axis=1)  # after 90 ms sounds only fade
            W[:, 30:] = np.minimum(W[:, 30:], np.minimum.accumulate((total[:, 9:] - total[:, :-9])[:, 30:] / 6, axis=1))
        else:
            A *= np.sqrt(np.einsum("klb,clb->kc", up, W) / (np.einsum("klb,clb->kc", down, W) + 1e-12))
            peak = A.max(0) + 1e-12
            W, A = W * peak[:, None, None], A / peak
            A[A < 0.001] = 0
    return W, hits()


def _judge(V, W, hits, at):
    """Length of every hit and its strength in each part, set to what comes closest in dB, the attack counting most. What
    does not help is dropped."""
    floor, attack = _floor(V), np.where(np.arange(W.shape[1]) < ATTACK, 4, 1)[:, None]
    db = lambda p: 10 * np.log10(np.maximum(p / floor, 1))
    target, M, out = db(V), _render(W, hits, at, len(V)), []
    gains, least, shortest = 10 ** (np.arange(-9, 7.5, 1.5) / 10), 50, 10
    for k, c, g, size in hits:
        spot, rest = slice(at[k], at[k] + W.shape[1]), M[at[k]:at[k] + W.shape[1]].copy()
        rest[:size] = np.maximum(rest[:size] - W[c][:size] * np.repeat(g, WIDE), 0)
        g = np.maximum(g, g.max() / 100)
        cost = np.abs(target[spot] - db(rest + gains[:, None, None] * W[c] * np.repeat(g, WIDE)))
        cost = (attack * (cost - np.abs(target[spot] - db(rest)))).reshape(len(gains), -1, PARTS, WIDE).sum(3).cumsum(1)
        size = shortest + int(np.minimum(cost.min(0) + least, 0).sum(1)[shortest:].argmin())
        i = cost[:, size].argmin(0)
        g = np.where(cost[i, size, np.arange(PARTS)] < -least, g * gains[i], 0)
        M[spot] = rest
        if g.any():
            M[spot][:size + 1] += W[c][:size + 1] * np.repeat(g, WIDE)
            out.append((k, c, g, size + 1))
    return out


def _correct(V, W, hits, at):
    """Sounds and hits brought closer to the layer in dB: each is moved by the mean miss wherever it is what sounds."""
    floor, W = _floor(V), W.copy()
    smooth = lambda P: np.log(sum(np.roll(P, i, 0) for i in (-2, -1, 0, 1, 2)) / 5 + floor)
    want = smooth(V)
    for _ in range(8):
        M, moved, parts, new = _render(W, hits, at, len(V)), np.zeros_like(W), np.ones_like(W), []
        miss = want - smooth(M)
        for k, c, g, size in hits:
            spot = slice(at[k], at[k] + size)
            share = W[c][:size] * np.repeat(g, WIDE) / (M[spot] + floor)
            off = share * miss[spot]
            moved[c][:size] += off
            parts[c][:size] += share
            total = lambda z: z.reshape(size, PARTS, WIDE).sum((0, 2))
            new.append((k, c, g * np.exp(0.6 * total(off) / (total(share) + 3)), size))
        W, hits = W * np.exp(0.6 * moved / parts), new
    return W, hits


def _strike(V, P, W, hits, at):
    """Every hit as loud in its loudest 10 ms as the real one, in each part: V is the layer, P what plays now."""
    loud = lambda z: sum(np.roll((z * (BANDS + 700)).reshape(-1, PARTS, WIDE).sum(2), i, 0) for i in (-1, 0, 1, 2))
    real, played, own, scale = loud(V), loud(P), {}, {}
    for k, c, g, size in hits:
        own[k] = own.get(k, 0) + W[c][:PRE + ATTACK] * np.repeat(g, WIDE)
    for k, power in own.items():
        spot = slice(at[k] + PRE, at[k] + PRE + ATTACK)
        i = played[spot].argmax(0), np.arange(PARTS)
        power = loud(np.pad(power, ((0, 4), (0, 0))))[PRE:][i]
        scale[k] = np.clip(1 + (real[spot].max(0) - played[spot][i]) / (power + TINY), 0.2, 5)
    return [(k, c, g * scale[k], size) for k, c, g, size in hits]


def _describe(T, width, seed):
    """The score of one sound whose power should measure T: its curves are corrected until it does."""
    n = len(T)
    knots = np.unique(np.concatenate([np.arange(6), np.geomspace(6, n - 1, 20).round().astype(int)]))
    edges = np.append(np.ceil(np.append(0, knots[1:] + knots[:-1]) / 2).astype(int), n)
    curve = lambda z: 10 * np.maximum(np.add.reduceat(np.log10(z + 1e-12), edges[:-1]) / np.diff(edges)[:, None], -9.9).T
    centre = np.average(BANDS, weights=T[:30].mean(0) * BANDS + TINY)  # of the energy in its first 90 ms
    sound = {"name": ("perc", "clap", "hat")[np.digitize(centre, (1500, 6000))], "seed": seed, "width": width,
             "knots": knots.tolist()}
    level, least = curve(T), T.max() * 1e-6
    for _ in range(4):
        have = _power(_sound({**sound, "noise": level}).sum(0))[:n]
        level = np.clip(level + 0.8 * (curve(T + least) - curve(have + least)), -99, curve(T) + 6)
    return {**sound, "noise": (2 * (level / 2).round()).astype(int).tolist()}


# Playing -----------------------------------------------------------------------------

@lru_cache(64)
def _even(n, seed):
    """Noise as steady as noise can be, middle and side: in every band the same level from moment to moment."""
    size, hop, window = 1024, 256, np.sqrt(np.hanning(1025)[:-1])
    x, w = np.random.default_rng(seed).standard_normal((2, n + 2 * size)), _weights(np.fft.rfftfreq(size, 1 / SR))
    at = np.arange(0, n + size, hop)
    for c in x:
        for _ in range(10):
            F = np.fft.rfft(_windows(c, size)[at] * window)
            power = np.abs(F) ** 2 @ w.T / (w.sum(1) * (window ** 2).sum())
            frames = np.fft.irfft(F * ((1 / np.sqrt(power + TINY)) @ w), size) * window
            c[:] = 0
            for i, frame in zip(at, frames):
                c[i:i + size] += frame / 2
    return x[:, size:size + n]


def _sound(sound):
    """One hit at full strength (parts x channels x samples): every band is the same steady noise each time, as loud as
    its curve says."""
    n = (sound["knots"][-1] + 1) * HOP
    size, at, t = 2 ** int(np.ceil(np.log2(n))), np.array(sound["knots"]) * HOP, np.arange(n)
    noise, weights = np.fft.rfft(_even(size, sound["seed"])), _weights(np.fft.rfftfreq(size, 1 / SR))
    out = np.zeros((PARTS, 2, n), np.float32)
    for b, (db, wide) in enumerate(zip(sound["noise"], sound["width"])):
        if max(db) > -80:
            m, s = np.fft.irfft(noise * weights[b], size)[:, :n]
            rise = np.sin(np.pi / 2 * np.minimum(1, t * BANDS[b] / SR / 2)) ** 2  # over two of its periods: no click
            level = rise * 10 ** (np.interp(t, at, db) / 20) / np.sqrt(1 + wide * wide)
            out[b // WIDE] += level * np.stack([m + s * wide, m - s * wide])
    return out * np.minimum(1, (n - t) / 400).astype(np.float32)


def _strikes(d, n):
    """All hits on sounds."""
    out, sounds = np.zeros((2, n + 3 * SR), np.float32), [_sound(s) for s in d["sounds"]]
    for t, *struck in d["hits"]:
        i = round(t * SR) + SR - PRE * HOP
        for c, seconds, *db in struck:
            h = sounds[c][:, :, :int(seconds * SR) + PRE * HOP + 1100]
            strength = np.where(np.array(db) > -60, 10 ** (np.array(db) / 20), 0).astype(np.float32)
            fade = np.clip((h.shape[2] - np.arange(h.shape[2], dtype=np.float32)) / 2200, 0, 1)
            h = np.einsum("p,pcn->cn", strength, h) * fade * fade * (3 - 2 * fade)
            out[:, i:i + h.shape[1]] += h[:, :max(0, out.shape[1] - i)]
    return out[:, SR:SR + n]


def _sing(d, n):
    """All hits on bodies."""
    out = np.zeros(n + 3 * SR, np.float32)
    for t, c, *how in d["lows"]:
        tone, i = _tone(d["bodies"][c], *how).real, round(t * SR) + SR - LEAD * STEP
        out[i:i + len(tone)] += tone[:max(0, len(out) - i)]
    return out[SR:SR + n]


def _write(hits, start, used):
    """The hits as the score has them: [seconds, [sound, seconds it lasts, dB in each part], ...]; -60 dB is none."""
    out = {}
    for k, c, g, size in hits:
        db = np.maximum(-60, 10 * np.log10(g + TINY)).round().astype(int).tolist()
        out.setdefault(round(float(start[k]) / SR, 4), []).append([used.index(c), round((size - PRE) * HOP / SR, 2), *db])
    return [[t, *struck] for t, struck in out.items()]


def measure(x, beats):
    """The score of a drum layer: stereo at 44.1 kHz and its beat times. "lows" are the hits on bodies: [seconds, body,
    strength, turns its phase is ahead, seconds it lasts]; "hits" those on sounds, as `_write` has them."""
    d = {"level": round(float(np.abs(x).max()), 5), "bodies": [], "lows": [], "sounds": [], "hits": []}
    if d["level"] < 0.003:  # nothing anyone would hear
        return d
    x, beat = x / d["level"], np.median(np.diff(beats)) * SR
    length = int(beat / HOP)  # a sound lasts a beat at most
    at, start, centres = _onsets(x)
    for low, high, centre, beats_long, most in RANGES:
        bodies, hits = _bodies(_turning(x - _sing(d, x.shape[1]), low, high), start, int(beats_long * beat) // STEP, centre, most)
        d["lows"] += [[t, c + len(d["bodies"]), *how] for t, c, *how in hits]
        d["bodies"] += bodies
    d["lows"].sort()
    x = x - _sing(d, x.shape[1])
    V, side = (np.pad(_power(z, centres), ((PRE, length), (0, 0))) for z in (x, (x[:1] - x[1:]) / 2))
    W, hits = _sounds(V, at, length)
    for _ in range(2):
        W, hits = _correct(V, W, _judge(V, W, hits, at), at)
    hits = _judge(V, W, hits, at)
    used = sorted({h[1] for h in hits})
    for c in used:
        k = np.array([h[0] for h in sorted(hits, key=lambda h: -h[2].max()) if h[1] == c][:60])
        share = np.minimum(_patches(side, at[k], 12).sum((0, 1)) / (_patches(V, at[k], 12).sum((0, 1)) + TINY), 0.8)
        d["sounds"].append(_describe(W[c], np.sqrt(share / (1 - share)).round(2).tolist(), c))
        W[c] = _power(_sound(d["sounds"][-1]).sum(0))[:length]
    hits = _judge(V, W, hits, at)
    for _ in range(2):
        d["hits"] = _write(hits, start, used)
        played = _power(_strikes(d, x.shape[1]), centres)
        hits = _strike(V, np.pad(played, ((PRE, length), (0, 0))), W, hits, at)
    d["hits"] = _write(hits, start, used)
    return d


def play(d, n):
    """The layer from its score alone."""
    out = _strikes(d, n) + _sing(d, n)
    over = np.maximum(np.abs(out) - 0.9, 0)  # the layer never got louder than its level: peaks round off below it
    return (np.where(over > 0, np.sign(out) * (0.9 + 0.1 * np.tanh(over / 0.1)), out) * d["level"]).astype(np.float32)
