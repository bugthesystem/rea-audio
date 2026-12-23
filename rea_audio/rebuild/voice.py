"""The voice as a score, and back. A phrase is up to three voices at once (a singer, a double, a harmony, or the notes of a
pad) and the breath around them. A voice is a pitch curve and a level curve for each of its harmonics, so vibrato, slides
and formants are all in there; breath is noise with a level curve per band: air, s, t and k, room. Curves are straight
lines between moments, close together where the sound changes and far apart where it holds.

measure() follows the strongest pitch, lays its cycles side by side and keeps what neighbouring cycles have in common: that
is the voice. It is taken away and the next one looked for in the rest; what is left in the end is breath.

{"phrases": [{"start": seconds, "voices": [...], "breath": {...}}]}, where a voice and the breath have
  gaps     from one moment to the next, in 10 ms
  levels   a curve for each harmonic of NODES or band of BANDS, in steps of 2 dB
  side     how far each of those sits to the sides, in degrees: 0 in the middle, 45 everywhere
and a voice also
  pitch    its own gaps, and the MIDI note at each of those moments
  phases   where the first harmonics are in their cycle when the pitch curve starts one of its own, in eighths"""
import numpy as np

from .common import SR, between, db, overlap

HOP, CYCLE = 441, 256
VOICES = 3
QUIET = -60  # dBFS; what never gets louder is not a voice but what separation left behind
FLOOR, STEP = -80, 2  # dB
PITCHES = 65 * 2 ** (np.arange(193) / 48)  # four octaves up from C2, Hz
H = np.arange(1, CYCLE // 2)  # harmonics
NODES = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 19, 22, 26, 31, 38, 47, 60, 80, 110])  # those with a curve
GROUPS = np.array([1, 2, 3, 4, 6, 9, 13, 19, 28, 41, 60, 88])  # first harmonics of those that are voice or not together
TUNED = 8  # harmonics with a phase of their own
BANDS = 700 * (np.geomspace(1 + 60 / 700, 1 + 15000 / 700, 28) - 1)  # Hz
GAPS = np.unique(np.geomspace(1, 40, 24).astype(int))  # between moments, 10 ms
MORE = .5  # dB louder than what was heard: played anew, a layer no longer adds up in step with the rest of the mix
PRICE = 16  # squared dB a moment must save in every curve to be worth writing down
_windows = np.lib.stride_tricks.sliding_window_view


def _near(at, centres):
    """Weights (at, centre) of straight lines between neighbouring centres, on a log axis."""
    k = np.arange(len(centres))
    place = np.interp(np.log(np.maximum(at, 1e-3)), np.log(centres), k)[..., None]
    return np.maximum(0, 1 - np.abs(place - k)).astype(np.float32)


# Playing ------------------------------------------------------------------------------------------------------------

def _turns(pitch, n):
    """Hz, and cycles gone through, at every sample of a pitch curve given in Hz every 10 ms."""
    hz = np.interp(np.arange(n), np.arange(len(pitch)) * HOP, pitch)
    return hz, np.cumsum(hz) / SR


def _middles(turns, count):
    """When each cycle is half way, in 10 ms."""
    return np.interp(np.arange(count) + .5, turns, np.arange(len(turns)) / HOP)


def _wave(X, turns):
    """Cycles, given by their harmonics (channel, cycle, harmonic from 0), read along the turns of a voice."""
    cycles = np.fft.irfft(np.pad(X, ((0, 0), (1, 2), (0, 0))) * (CYCLE / 2), CYCLE).astype(np.float32).reshape(len(X), -1)
    row = np.clip(np.floor(turns - .5), -1, X.shape[1]).astype(int)  # silent before the first and after the last
    at, u = turns % 1 * CYCLE, np.clip(turns - .5 - row, 0, 1).astype(np.float32)
    i = at.astype(int)
    v, here, there = (at - i).astype(np.float32), (row + 1) * CYCLE + i % CYCLE, (row + 1) * CYCLE + (i + 1) % CYCLE

    def read(later):
        a = cycles.take(here + later, 1)
        return a + (cycles.take(there + later, 1) - a) * v
    a = read(0)
    return a + (read(CYCLE) - a) * u


def _lean(side):
    """What turns each harmonic one way on the left and the other way on the right."""
    return np.exp(1j * (_near(H, NODES) @ np.radians(side)) * (-1) ** H)


def _pitch(v, n):
    """Hz every 10 ms."""
    gaps, note = v["pitch"]
    return 440 * 2 ** ((np.interp(np.arange(n // HOP + 2), np.cumsum(gaps), note) - 69) / 12)


def _sing(v, n):
    moments, (hz, turns) = np.cumsum(v["gaps"]), _turns(_pitch(v, n), n)
    at = _middles(turns, int(turns[-1]) + 1)
    level = between(at, moments, np.array(v["levels"], np.float32).T * STEP) @ _near(H, NODES).T
    phase = np.tile(np.random.default_rng(1).random(len(H)), (len(at), 1))
    phase[:, :TUNED] = between(at, moments, np.unwrap(np.array(v["phases"]).T / 8, axis=0, period=1))
    heard = (level > FLOOR + 1) & (np.interp(at * HOP, np.arange(n), hz)[:, None] * H < 16000)
    X = (10 ** (level / 20) * heard * np.exp(2j * np.pi * phase)).astype(np.complex64)
    lean = _lean(v["side"]).astype(np.complex64)
    return _wave(np.pad(np.stack([X * lean, X / lean]), ((0, 0), (0, 0), (1, 1))), turns)


def _breathe(b, n):
    """White noise in overlapping windows, each with its own levels."""
    size, hop, r = 512, 128, np.random.default_rng(0)
    w, f, at = np.sqrt(np.hanning(size + 1)[:-1]).astype(np.float32), np.fft.rfftfreq(size, 1 / SR), np.arange(0, n + size, hop)
    bank = _near(f, BANDS).T * ((f > 0) & (f < 16500))
    gain = 10 ** (between(at / HOP, np.cumsum(b["gaps"]), np.array(b["levels"], np.float32).T * STEP) @ bank / 20) * bank.any(0)
    angle, out = np.radians(b["side"]) @ bank, []
    for part in (np.cos(angle), np.sin(angle)):
        white = r.normal(0, 1, n + 3 * size).astype(np.float32)
        y = np.fft.irfft(np.fft.rfft(_windows(white, size)[at] * w) * (gain * part), size).astype(np.float32) * w / 2
        out.append(overlap(y, hop)[size // 2:size // 2 + n])
    middle, side = out
    return np.stack([middle + side, middle - side])


def play(d, n):
    out = np.zeros((2, n), np.float32)
    for p in d["phrases"]:
        a = round(p["start"] * SR)
        m = min(sum(p["breath"]["gaps"]) * HOP, n - a)
        if m > SR // 50:
            out[:, a:a + m] += _breathe(p["breath"], m) + sum(_sing(v, m) for v in p["voices"])
    return out


# Listening ----------------------------------------------------------------------------------------------------------

def _power(x, n):
    """Power spectra every 10 ms, mean of the channels; white noise shows its variance in every bin."""
    w, at, out = np.hanning(n).astype(np.float32), np.arange(0, x.shape[1], HOP), 0
    for c in np.pad(x, ((0, 0), (n // 2, n))):
        f = _windows(c, n)
        out = out + np.concatenate([np.abs(np.fft.rfft(f[at[i:i + 500]] * w)) ** 2 for i in range(0, len(at), 500)])
    return out / (w ** 2).sum() / len(x)


def _levels(x):
    """dB in every band every 10 ms, through long windows low down and short ones above."""
    out = []
    for n, lo, hi in ((2048, 0, 300), (1024, 300, 1200), (512, 1200, SR)):
        w = _near(np.fft.rfftfreq(n, 1 / SR), BANDS)[:, (BANDS >= lo) & (BANDS < hi)]
        w[0] = 0
        out.append(_power(x, n) @ (w / w.sum(0)))
    return np.maximum(db(np.concatenate(out, 1)), FLOOR)


def _phrases(x):
    """(first, last sample) of every stretch in which something is heard, with 100 ms around it."""
    loud = db(np.convolve((x ** 2).mean(0), np.ones(2 * HOP) / 2 / HOP, "same")[::HOP])
    edges = np.flatnonzero(np.diff(np.r_[0, _windows(np.pad(loud, 10, constant_values=-120), 21).max(1) > QUIET, 0]))
    return [(a * HOP, min(b * HOP, x.shape[1])) for a, b in zip(edges[::2], edges[1::2]) if b - a > 9]


def _moments(rows, most):
    """The fewest rows with straight lines between them that stay close to all of them: least squared error plus PRICE for each
    moment and curve, and more than that if they were still over `most` per 10 ms."""
    n, t, rows = len(rows), np.arange(len(rows))[:, None], rows - rows.mean(0)
    own, miss, price = (rows ** 2).sum(1), np.full((len(rows), len(GAPS)), np.inf), PRICE * rows.shape[1]
    sums, moved, squares = (np.concatenate([np.zeros_like(q[:1]), np.cumsum(q, 0)]) for q in (rows, rows * t, own))
    for i, g in enumerate(GAPS[GAPS < n]):  # the error of one line over g rows, wherever it ends
        a, b, u = np.arange(n - g), np.arange(g, n), np.arange(g + 1) / g
        both = sums[b + 1] - sums[a]
        late = (moved[b + 1] - moved[a] - both * a[:, None]) / g
        miss[g:, i] = (squares[b + 1] - squares[a] + (own[a] + own[b]) * (u @ u)
                       - 2 * (rows[a] * (both - late) + rows[b] * late - rows[a] * rows[b] * (u @ (1 - u))).sum(1))
    while True:
        best, back = np.zeros(n), np.zeros(n, int)
        for b in range(1, n):
            g = GAPS[GAPS <= b]
            total = best[b - g] + miss[b, :len(g)]
            best[b], back[b] = total.min() + price, b - g[total.argmin()]
        keep = [n - 1]
        while keep[-1]:
            keep.append(back[keep[-1]])
        if len(keep) <= most * n + 5:
            return np.array(keep[::-1])
        price *= 1.4


def _plain(rows):
    """Rows for choosing moments: what is faint, or 40 dB below the loudest a curve gets, does not count."""
    return np.maximum(rows, np.maximum(np.percentile(rows, 98, axis=0) - 40, -65))


def _fit(moments, rows):
    """What to write at the moments so that the lines between them come closest to the rows, without leaving the range the
    rows have from the moment before to the one after."""
    first, share = rows[moments], between(np.arange(len(rows)), moments, np.eye(len(moments), dtype=np.float32))
    whole = share.T @ share

    def around(most):
        q = most.reduceat(rows, moments)
        return most(q, np.concatenate([q[:1], q[:-1]]))
    best = first + np.linalg.solve(whole + np.diag(.05 * np.diag(whole)), share.T @ (rows - share @ first))
    return np.clip(best, around(np.minimum), around(np.maximum))


# Finding the voices -------------------------------------------------------------------------------------------------

def _track(y):
    """The strongest pitch every 10 ms, in Hz: the path along which most sound lies on harmonics and least between them, where
    sliding costs a little and leaping more."""
    fit = 0
    for n, sharp in ((2048, 4), (6144, 16)):
        s = np.sqrt(_power(y, n)[:, :5000 * n // SR])
        r = np.arange(s.shape[1]) * SR / n / PITCHES[:, None]
        wave, weight = np.cos(2 * np.pi * r), (r > .5) * (r < 16.5) / np.sqrt(np.maximum(r, 1))
        on, off = weight * np.maximum(wave, 0) ** sharp, weight * np.maximum(-wave, 0)
        comb = (on / on.sum(1, keepdims=True) - off / off.sum(1, keepdims=True)).astype(np.float32)
        fit = fit + s @ comb.T / (np.sqrt((s ** 2).mean(1, keepdims=True)) + 1e-3)
    reach, k, best, back = 6, np.arange(len(PITCHES)), fit[0], []
    for row in fit[1:]:
        near = _windows(np.pad(best, reach, constant_values=-1e9), 2 * reach + 1) - .05 * np.abs(np.arange(-reach, reach + 1))
        i, top = near.argmax(1), best.argmax()
        back.append(np.where(near[k, i] > best[top] - 2, k + i - reach, top))
        best = np.maximum(near[k, i], best[top] - 2) + row
    path = [best.argmax()]
    for b in back[::-1]:
        path.append(b[path[-1]])
    return PITCHES[path[::-1]]


def _double(x):
    """The same sound with twice the samples."""
    n = 1 << int(np.ceil(np.log2(x.shape[1])))
    return np.fft.irfft(np.pad(np.fft.rfft(x, n), ((0, 0), (0, n // 2))) * 2, 2 * n)[:, :2 * x.shape[1]].astype(np.float32)


def _cycles(xx, turns):
    """Every cycle of a voice, stretched to one length, as its harmonics (channel, cycle, harmonic from 0)."""
    count = max(int(turns[-1]) - 1, 1)
    at = np.interp(np.arange(count * CYCLE) / CYCLE, turns, 2 * np.arange(len(turns)))
    i = np.minimum(at.astype(np.int32), xx.shape[1] - 2)
    u = (at - i).astype(np.float32)
    X = [np.fft.rfft((c[i] * (1 - u) + c[i + 1] * u).reshape(count, CYCLE)) for c in xx]
    return np.stack(X).astype(np.complex64) * 2 / CYCLE


def _settle(yy, pitch, n):
    """The pitch moved to where its first harmonics stop turning from one cycle to the next."""
    h, first = np.arange(1, 13), pitch
    for _ in range(2):
        turns = _turns(pitch, n)[1]
        X = _cycles(yy, turns)[0, :, 1:13]
        frame = np.minimum(np.round(_middles(turns, len(X))[1:]).astype(int), len(pitch) - 1)
        turn = [np.bincount(frame, q.real, len(pitch)) + 1j * np.bincount(frame, q.imag, len(pitch))
                for q in (X[1:] * np.conj(X[:-1])).T]
        turn = np.stack([np.convolve(q, np.hanning(9), "same") for q in turn], 1)
        pitch = pitch * (1 + (np.angle(turn) * np.abs(turn)).sum(1) / (2 * np.pi * (np.abs(turn) * h).sum(1) + 1e-12))
        pitch = np.clip(pitch, first * .97, first * 1.03)
    return pitch


def _shared(X, hz):
    """What each cycle has in common with those around it: their average, over as many as still foretell it well, in each group
    of harmonics; less of it, down to nothing, the less they foretell."""
    def smooth(Y, d):
        P = np.pad(Y, ((0, 0), (d, d), (0, 0)))
        return (P[:, 2 * d:] + 2 * Y + P[:, :-2 * d]) / 4

    def much(Y):
        return smooth(smooth(smooth(np.add.reduceat((np.abs(Y) ** 2).sum(0), GROUPS, axis=1)[None], 1), 2), 4)[0]
    out, Y, whole, size = np.zeros_like(X), X, much(X) + 1e-12, np.diff(np.r_[GROUPS, X.shape[2]])
    best = np.full(whole.shape, .9)
    for k in range(6):
        Y = smooth(Y, 1 << k)
        missed = much(X - Y) / whole / (1 - .5 ** (k + 1)) ** 2  # as if the cycle itself were not in the average
        good = (missed < best * 1.1) & (hz[:, None] * .007 < 2 << k)  # 7 ms to either side at least
        best = np.where(good, np.minimum(missed, best), best)
        good, much_of = (np.repeat(q, size, axis=1) for q in (good, np.clip((1 - missed) * 5, 0, 1).astype(np.float32)))
        out[:, :, 1:] = np.where(good, Y[:, :, 1:] * much_of, out[:, :, 1:])
    return out


def _to_side(m, s):
    """Degrees to the sides, from the power of the sum and of the difference of the channels."""
    return np.round(np.degrees(np.arctan(np.sqrt(s / (m + 1e-12))))).astype(int).tolist()


def _voice(x, silent, most):
    """(the strongest voice in x, its sound), or None."""
    n, frames, nodes = x.shape[1], np.arange(len(silent)), _near(H, NODES)
    y = max(x[:1] + x[1:], x[:1] - x[1:], key=lambda y: (y ** 2).sum())
    pitch, xx, nodes = _settle(_double(y), np.where(silent, PITCHES[0], _track(y)), n), _double(x), nodes / nodes.sum(0)

    def follow(pitch):
        """(harmonics of every cycle, when, turns, level of every node every 10 ms)"""
        hz, turns = _turns(pitch, n)
        X = _cycles(xx, turns)
        at = _middles(turns, X.shape[1])
        X = _shared(X, np.interp(at * HOP, np.arange(n), hz))
        rows = np.maximum(between(frames, at, db((np.abs(X[:, :, 1:-1]) ** 2).mean(0) @ nodes)), FLOOR)
        leap = np.abs(np.diff(np.log2(pitch[:len(frames)]))) > .13
        rows[np.r_[leap, False] | np.r_[False, leap]] = FLOOR  # a leap is another note, not a slide
        return X, at, turns, rows
    rows = follow(pitch)[3]
    live = np.flatnonzero(rows.max(1) > FLOOR + 8)
    if len(live) < 5:
        return None
    note = 69 + 12 * np.log2(pitch[live[np.minimum(np.searchsorted(live, frames), len(live) - 1)]] / 440)
    bends = _moments(20 * note[:, None], .3)
    v = {"pitch": [np.diff(bends, prepend=0).tolist(), (np.round(note[bends] * 20) / 20).round(2).tolist()]}
    moments = _moments(_plain(rows), most)
    v["gaps"] = np.diff(moments, prepend=0).tolist()
    X, at, turns, rows = follow(_pitch(v, n))  # once more, along the pitch as it is written
    v["levels"] = _fit(moments, rows)
    v["side"] = _to_side(*((np.abs(q[:, 1:-1]) ** 2).sum(0) @ nodes for q in (X[0] + X[1], X[0] - X[1])))
    lean = _lean(v["side"])[:TUNED]
    first = between(moments, at, X[0, :, 1:TUNED + 1] / lean + X[1, :, 1:TUNED + 1] * lean)
    v["phases"] = (np.round(np.angle(first) / np.pi * 4) % 8 * (v["levels"][:, :TUNED] > -65)).astype(int).T.tolist()
    return v, _wave(X, turns)


def _phrase(x):
    """The voices in a stretch of sound, one after the other, and the breath that is left."""
    n, want, rest, voices = x.shape[1], _levels(x), x, []
    for k in range(VOICES):
        found = _voice(rest, want.max(1) < FLOOR + 3, .16 / np.sqrt(k + 1))
        if not found or ((rest - found[1]) ** 2).sum() > .85 * (rest ** 2).sum():
            break
        voices.append(found[0])
        rest = rest - found[1]
    rows, bank = _levels(rest), _near(np.fft.rfftfreq(2048, 1 / SR), BANDS)
    moments = _moments(_plain(rows), .15)
    breath = {"gaps": np.diff(moments, prepend=0).tolist(), "levels": _fit(moments, rows),
              "side": _to_side(*(_power(q[None], 2048).sum(0)[1:] @ bank[1:] for q in (rest[0] + rest[1], rest[0] - rest[1])))}
    parts = [*voices, breath]
    exact = [q["levels"] for q in parts]
    for again in range(3):  # play it and listen: breath moves by what it lacks, voices by what the whole lacks where they are
        for q, level in zip(parts, exact):
            q["levels"] = np.round(np.maximum(level, FLOOR) / STEP).astype(int).T.tolist()
        if again == 2:
            return {"voices": voices, "breath": breath}
        tones, air = sum((_sing(v, n) for v in voices), np.zeros_like(x)), _breathe(breath, n)
        noise, off = _levels(air), np.clip(want + MORE - _levels(tones + air), -12, 12)
        exact[-1] = np.maximum(exact[-1] + _fit(moments, np.clip(rows + MORE - noise, -12, 12)), FLOOR)
        share = 1 / (1 + 10 ** ((noise - _levels(tones)) / 10))
        for i, v in enumerate(voices):
            heard = _near(_pitch(v, n)[:len(want), None] * NODES, BANDS)
            fix = _fit(np.cumsum(v["gaps"]), np.einsum("tb,tnb->tn", off * share, heard))
            exact[i] = np.where(exact[i] > FLOOR + 1, exact[i] + fix, FLOOR)


def measure(x, beats):
    return {"phrases": [{"start": round(a / SR, 4), **_phrase(x[:, a:b].astype(np.float32))} for a, b in _phrases(x)]}
