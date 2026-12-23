"""Bass, taken apart and played back. A note is a set of harmonics of one pitch. The lowest are followed one by one, level
and phase, so that the wave itself comes back and adds to the kick as it did. Those above get their level by region and
time; part of them is in step at the places in the cycle where the wave snaps, and the rest is a few voices out of tune.

The score: `events` [sound, start s, length s, midi pitch, dB, where in its cycle it starts]; `sounds`, each with
  bend            semitones away from the pitch at MOMENTS
  at              for each low harmonic the steps from knot to knot; it moves in straight lines between them
  levels, phases  its dB / FINE and its turns * TURN at the first knot, then how they change to each next one
  snaps           [strength in tenths, turns * TURN, steps from knot to knot, place in the cycle * PLACES and its changes]
  spread          how far the voices are out of tune, in cents
  rows, body      steps from row to row, and in each row dB / SOFT at the first of NODES and the changes to the next ones
and for all of them, at NODES, how `crisp` the snaps are and the stereo `width`; and `gain`, left and right. Steps are
10 ms long."""
import gzip
import json

import numpy as np

from .common import SR, between, db

HOP = 441
QUIET = 0.02  # a layer that never passes -34 dBFS is what separation left behind, not a bass
SIZE = 600  # bytes a second the zipped score may take; when it takes more it is written again, less precisely
LOW = 8  # harmonics followed one by one
MISS = 10 ** (np.array([-28, -28, -26, -24, -20, -16, -14, -12]) / 10)  # the share of each that may be missed
MASKED = 1e-3  # power beside the loudest notes that need not be precise
ALIKE = 0.05  # share of a note that may be missed when the sound of another one is used for it
ROUGH = 9  # mean square dB by which the body may be off
FINE, SOFT, TURN, PLACES = 2, 3, 32, 256
KNOTS = np.array([0, 1, 2, 4, 6, 9, 12, 16, *range(20, 205, 5)])  # where a harmonic may turn, in steps from the start
ROWS = np.array([0, 1, 2, 4, *range(6, 210, 3)])  # and where the body may
MOMENTS = np.array([1, 4, 10, 25, 60, 150])
LONGEST = 200  # steps in a note; what is held longer is tied
K = np.arange(1, 401)
NODES = np.array([9, 13, 20, 34, 60, 110, 200, 400])  # harmonics
SNAPPY = slice(LOW, 72)  # harmonics that show where the wave snaps
VOICES = 4
PITCHES = 27.5 * 2 ** (np.arange(307) / 96)  # A0 to B3, an eighth of a semitone apart
SLOW = 16  # the low harmonics are fitted at this fraction of the sample rate
CYCLE = 2048  # samples in a drawn cycle


HATS = between(np.log(K[LOW:]), np.log(NODES), np.eye(len(NODES)))  # how the harmonics above the low ones share the nodes


def _turns(f, bend, n):
    """How many cycles a note has gone through at each of its first n samples."""
    return np.cumsum(f * 2 ** (np.interp(np.arange(n) / HOP, MOMENTS, bend) / 12)) / SR


def _frames(y, size, centres):
    lo, hi = centres[0] - size, centres[-1] + size
    y = np.pad(y[max(lo, 0):hi], (max(-lo, 0), max(hi - len(y), 0)))
    return np.lib.stride_tricks.sliding_window_view(y, size)[centres - lo - size // 2]


def _cuts(y):
    """(first sample, last sample) of every sound: between silences, and wherever something new comes in."""
    bins = np.unique(np.geomspace(32, 4000, 21) * 2048 // SR).astype(int)
    P = np.abs(np.fft.rfft(_frames(y, 2048, np.arange(0, len(y), HOP)) * np.hanning(2048), axis=1)) ** 2
    P = np.add.reduceat(P, bins, axis=1)[:, :-1]
    total = P.sum(1)
    loud = np.percentile(total[total > total.max() * 1e-3], 90)
    rise = lambda level: np.maximum(np.roll(level, -2, 0) - np.roll(level, 2, 0), 0)  # dB in 40 ms
    new = np.maximum(1.5 * rise(db(np.maximum(P, loud * 1e-5))).mean(1), 0.6 * rise(db(np.maximum(total, loud * 1e-3))))
    top = np.lib.stride_tricks.sliding_window_view(np.pad(new, 6), 13).max(1)
    cuts = np.flatnonzero((new == top) & (new > 4))
    fine = np.sqrt((_frames(y, 256, np.arange(0, len(y) + HOP, HOP // 7)) ** 2).mean(1))  # every 1.4 ms
    sharp = db((_frames(np.diff(y, prepend=0), 256, np.arange(0, len(y) + HOP, HOP // 7)) ** 2).mean(1) + 1e-9)
    up, near = np.pad(sharp[4:] - sharp[:-4], (2, 30)), np.arange(-14, 15)  # 20 ms to either side
    edges = np.flatnonzero(np.diff(np.r_[0, total > loud * 1e-5, 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        c = [a, *cuts[(cuts > a + 5) & (cuts < b - 5)], b]
        c = 7 * np.concatenate([np.linspace(p, q, (q - p - 1) // LONGEST + 1, endpoint=False).astype(int) for p, q in zip(c, c[1:])] + [[b]])
        c[1:-1] = [i - 14 + (up[i + near] - np.abs(near)).argmax() for i in c[1:-1]]  # to where the highs jump up
        first, last = fine[c[0]:c[1]], fine[c[-2]:c[-1]][::-1]
        c[0] += np.argmax(first > 0.02 * first.max())
        c[-1] -= np.argmax(last > 0.01 * last.max())
        c = np.minimum(c * (HOP // 7), len(y))
        yield from ((p, q) for p, q in zip(c, c[1:]) if q - p > 4 * HOP)


def _pitch(x):
    """The pitch whose harmonics stand out most from the gaps between them."""
    n, k = 1 << 17, np.arange(1, 17)
    X = np.sqrt(np.abs(np.fft.rfft(x * np.hanning(len(x)), n)))
    on, off = ((X[np.round(PITCHES[:, None] * h * n / SR).astype(int)] * 0.85 ** k).sum(1) for h in (k, k - 0.5))
    return PITCHES[(on - off).argmax()]


def _notes(y):
    """[first sample, last sample, pitch] of every note. A cut across which neither pitch nor level moves is none."""
    notes = []
    for a, b in _cuts(y):
        f = _pitch(y[a:b])
        near = [db((y[max(i, 0):i + 1500] ** 2).mean()) for i in range(a - 3000, a + 3000, 1500) if i > -1500]
        if notes and notes[-1][1] == a and b - notes[-1][0] <= LONGEST * HOP and abs(np.log2(f / notes[-1][2])) < 0.5 / 12 and np.ptp(near) < 3:
            notes[-1][1] = b
        else:
            notes.append([a, b, f])
    return notes


def _harmonics(y, a, b, f, turns):
    """Level and phase of each harmonic every 10 ms, in windows of two periods (blind to the neighbours) inside the note."""
    size, half = 2 * round(SR / f), (a + b) // 2
    at = np.clip(np.arange(a, b, HOP), min(a + size // 4, half), max(b - size // 4, half))
    X = np.fft.rfft(_frames(y, size, at) * np.hanning(size) * 4 / size, axis=1)
    return X[:, np.minimum(2 * K, size // 2)] * np.exp(-2j * np.pi * K * turns[at - a, None])


def _bend(X, f):
    """(pitch, bend from it), fitted to how fast the phases turn."""
    turn = X[1:, :6] * np.conj(X[:-1, :6])
    sure = np.abs(turn).sum(1) + 1e-12
    off = (np.abs(turn) * np.angle(turn) / K[:6]).sum(1) / sure * SR / (2 * np.pi * HOP)
    share, smooth = between(np.arange(len(off)) + 0.5, MOMENTS, np.eye(6)), np.diff(np.eye(6), axis=0)
    bend = np.linalg.solve(share.T * sure @ share + sure.max() * (0.1 * smooth.T @ smooth + 1e-3 * np.eye(6)),
                           share.T @ (sure * 12 * np.log2((1 + off / f).clip(0.5))))
    middle = np.median(share @ bend)
    return f * 2 ** (middle / 12), np.round(bend - middle, 1)


def _partials(slow, a, b, f, turns):
    """(knots, complex gain of each low harmonic at them) whose straight lines come closest to the wave of the note."""
    i, end = np.arange(-(-a // SLOW), b // SLOW), (b - a) / HOP
    knots, n = np.r_[KNOTS[KNOTS < end - 1], end], min(LOW, int(1200 / f))
    hats, cycle = between((i * SLOW - a) / HOP, knots, np.eye(len(knots))), np.exp(2j * np.pi * turns[i * SLOW - a])
    M = (hats[:, None] * (cycle[:, None] ** K[:n])[:, :, None]).reshape(len(i), -1)
    M = np.concatenate([M.real, -M.imag], 1)
    G, d = M.T @ M, np.diff(np.eye(len(knots)), axis=0) / (np.diff(knots) * f / 100)[:, None]
    G += np.trace(G) / len(G) * np.kron(np.eye(2 * n), 0.02 * d.T @ d + 0.002 * np.eye(len(knots)))
    real, imag = np.linalg.solve(G, M.T @ slow[i]).reshape(2, n, -1)
    return knots, np.pad((real + 1j * imag).T, ((0, 0), (0, LOW - n)))


def _alike(X, turns, notes, quiet, allowed):
    """(notes whose sounds are kept, [sound, gain, phase, pitch] of every note), the longest notes first."""
    energy = sum((np.abs(z) ** 2 * np.gradient(at)[:, None]).sum(0) for at, z in X)
    weight = 1 / np.sqrt(energy + 1e-9 * energy.max())
    k, kept, found = K[:LOW], [], [None] * len(notes)
    shifts = np.exp(-2j * np.pi * np.outer(k, np.arange(256) / 256))
    for i in sorted(range(len(notes)), key=lambda i: notes[i][0] - notes[i][1]):
        (at, z), f = X[i], notes[i][2]
        w, near, best = np.gradient(at)[:, None] * weight, (at * HOP).astype(int), (allowed, len(kept), 1, 0, f)
        for n, s in enumerate(kept):
            if abs(np.log2(f / notes[s][2])) < 0.05:
                like = between(at, *X[s])
                fit = ((z * np.conj(like) * w * np.exp(2j * np.pi * k * (turns[i][near] - turns[s][near])[:, None])).sum(0) @ shifts).real
                mine, its, most = (np.abs(z) ** 2 * w).sum(), (np.abs(like) ** 2 * w).sum(), max(fit.max(), 1e-9)
                best = min(best, ((mine - most ** 2 / its) / (mine + quiet * w.sum()), n, most / its, fit.argmax() / 256, notes[s][2]))
        if best[1] == len(kept):
            kept.append(i)
        found[i] = best[1:]
    return kept, found


def _lines(at, z, w, spare):
    """(knots, rows) of the fewest straight lines that stay close to rows of numbers given at some points."""
    keep = [0, len(at) - 1]
    while True:
        hats = between(at, at[keep], np.eye(len(keep)))
        rows = np.linalg.solve(hats.T * w @ hats + 1e-6 * np.eye(len(keep)), hats.T * w @ z)
        off = (np.abs(hats @ rows - z) ** 2).sum(1) * w
        if off.sum() <= spare or len(keep) == len(at):
            return np.ceil(at[keep]).astype(int), rows
        off[keep] = 0
        keep = sorted([*keep, int(off.argmax())])


def _steps(values, size=0):
    """Whole numbers as the first one and the changes after it, the short way round where they go in circles of `size`."""
    d = np.diff(np.round(values).astype(int), prepend=0)
    return ((d + size // 2) % size - size // 2 if size else d).tolist()


def _write(at, z, quiet, allowed):
    """The low harmonics as numbers."""
    d, w = {"at": [], "levels": [], "phases": []}, np.gradient(at)
    for z, miss in zip(z.T, MISS * allowed):
        knots, z = _lines(at, z[:, None], w, miss * (np.abs(z) ** 2 @ w + quiet * w.sum()))
        level = np.maximum(db(np.abs(z[:, 0]) ** 2), -60)
        d["at"].append(np.diff(knots).tolist())
        d["levels"].append(_steps(level / FINE))
        d["phases"].append(_steps(np.angle(z[:, 0]) / (2 * np.pi) * TURN * (level > -60), TURN))
    return d


def _read(s, t):
    """The low harmonics back from the numbers: their complex gain every 10 ms."""
    out = []
    for at, level, phase in zip(s["at"], s["levels"], s["phases"]):
        level = np.cumsum(level) * FINE
        z = np.where(level > -60, 10 ** (level / 20), 0) * np.exp(2j * np.pi * np.cumsum(phase) / TURN)
        out.append(between(t, np.cumsum([0, *at]), z[:, None]))
    return np.hstack(out)


def _body(X):
    """(rows, power of the harmonics above the low ones around each node at them) from the harmonics of a note."""
    rows = ROWS[:max(np.searchsorted(ROWS, len(X)), 2)]
    share = between(np.arange(len(X)), rows, np.eye(len(rows)))
    return rows, share.T @ np.abs(X[:, LOW:]) ** 2 @ HATS / np.maximum(share.sum(0), 1e-9)[:, None] / HATS.sum(0)


def _path(score):
    """The way through a table of moments x places in the cycle that collects most, moving at most four places at a time."""
    step = np.arange(-4, 5)
    came, cost = (np.arange(PLACES) - step[:, None]) % PLACES, 0.02 * np.abs(step)[:, None] * score.max(1).mean()
    best, back = score[0], []
    for row in score[1:]:
        reach = best[came] - cost
        choice = reach.argmax(0), np.arange(PLACES)
        back.append(came[choice])
        best = reach[choice] + row
    way = [int(best.argmax())]
    for came_from in back[::-1]:
        way.append(int(came_from[way[-1]]))
    return way[::-1]


def _snaps(X):
    """The places in the cycle where the wave snaps, at most two, each followed through the note; with, by node, how much of
    the harmonics they account for."""
    k, (rows, power), t = K[SNAPPY], _body(X), np.arange(len(X))
    hats, X = HATS[:len(k)], X[:, SNAPPY]
    level = between(t, rows, np.sqrt(power)) @ hats.T + 1e-9
    weight, snaps, model = (level ** 2).sum(1), [], np.zeros_like(X)
    for _ in range(2):
        found = np.abs((X - model) * level @ np.exp(2j * np.pi * np.outer(k, np.arange(PLACES) / PLACES))) ** 2
        way = np.array(_steps(_path(found / weight[:, None]), PLACES)).cumsum()
        knots, places = _lines(t, way[:, None], weight / weight.sum(), (0.004 * PLACES) ** 2)
        wave = level * np.exp(-2j * np.pi * k * between(t, knots, np.round(places)) / PLACES)
        gain = ((X - model) * np.conj(wave)).sum() / weight.sum()
        strength, turn = round(10 * np.abs(gain)), round(np.angle(gain) / (2 * np.pi) * TURN)
        if strength < 3:
            break
        model = model + strength / 10 * np.exp(2j * np.pi * turn / TURN) * wave
        snaps.append([strength, turn, np.diff(knots).tolist(), _steps(places[:, 0])])
    return snaps, (X * np.conj(model)).real.sum(0) @ hats, (np.abs(model) ** 2).sum(0) @ hats


def _spread(X, f):
    """How far apart the voices of a note's upper harmonics are tuned, in cents: the wider, the faster their phases wander."""
    pairs = (X[5:] * np.conj(X[:-5]))[:, LOW:20]  # 50 ms apart
    same = np.abs(pairs.sum(0)) / (np.abs(pairs).sum(0) + 1e-12)
    wander = np.sqrt(-2 * np.log(np.clip(same, 0.01, 1))) / (2 * np.pi * 0.05)  # Hz
    return round(min(60, float(np.median(wander / (K[LOW:20] * f))) * 1200 / np.log(2) * 3 ** 0.5))


def _regions(body, allowed):
    """The body as numbers: rows of dB around NODES."""
    rows, z = _lines(ROWS[:len(body)], body.clip(-90, 10), np.ones(len(body)), ROUGH * allowed * body.size)
    return {"rows": np.diff(rows).tolist(), "body": [_steps(row / SOFT) for row in z]}


def _describe(notes, bends, turns, X, H, snaps, allowed):
    """Events and sounds, written `allowed` times less precisely than usual; and the body of each sound in full."""
    quiet = MASKED * np.percentile([(np.abs(z) ** 2).max() for _, z in X], 90)
    kept, found = _alike(X, turns, notes, quiet, min(ALIKE * allowed, 0.8))
    tops = [np.abs(X[i][1]).max() for i in kept]
    events = [[n, round(a / SR, 4), round((b - a) / SR, 4), round(float(69 + 12 * np.log2(f / 440)), 3),
               round(float(20 * np.log10(tops[n] * g)), 1), round(float(r), 3)] for (a, b, _), (n, g, r, f) in zip(notes, found)]
    bodies = [db(_body(H[i])[1] / top ** 2) for i, top in zip(kept, tops)]
    sounds = [{"bend": bends[i].tolist(), **_write(X[i][0], X[i][1] / top, quiet / top ** 2, allowed), "snaps": snaps[i],
               "spread": _spread(H[i], notes[i][2]), **_regions(body, allowed)} for i, top, body in zip(kept, tops, bodies)]
    return {"events": events, "sounds": sounds}, bodies


def measure(x, beats):
    """The score of a bass layer. It follows the wave, not the beats or the chords."""
    y = x.mean(0)
    notes = _notes(y) if np.abs(y).max(initial=0) > QUIET else []
    if not notes:
        return {"events": [], "sounds": [], "crisp": [], "width": [], "gain": [1, 1]}
    # each note by itself: pitch and bend, the low harmonics, all harmonics, snaps
    hz, bends = zip(*(_bend(_harmonics(y, a, b, f, _turns(f, 0 * MOMENTS, b - a)), f) for a, b, f in notes))
    notes = [(a, b, f) for (a, b, _), f in zip(notes, hz)]
    turns = [_turns(f, bend, b - a + 50 * HOP) for (a, b, f), bend in zip(notes, bends)]
    m = len(y) // SLOW
    slow = np.fft.irfft(np.fft.rfft(y[:m * SLOW])[:m // 2 + 1] * (np.arange(m // 2 + 1) < m * 0.47), m) / SLOW
    X = [_partials(slow, *note, u) for note, u in zip(notes, turns)]
    loud = np.sqrt((x ** 2).mean(1))
    gain = np.round(2 * loud / loud.sum(), 3).astype(float)
    H, side = ([_harmonics(z, *note, u) for note, u in zip(notes, turns)] for z in (y, (x[0] * gain[1] - x[1] * gain[0]) / 2))
    snaps, fit, size = zip(*map(_snaps, H))
    # what the notes have in common
    power, apart = (sum((np.abs(h[:, LOW:]) ** 2 @ HATS).sum(0) for h in z) + 1e-12 for z in (H, side))
    d = {"crisp": np.round((sum(fit) / (sum(size) + 1e-12)).clip(0, 1), 1).tolist(),
         "width": np.round(np.sqrt(apart / power), 2).tolist(), "gain": gain.tolist()}
    for allowed in 1.1 ** np.arange(36):  # as precisely as there is room for
        score, bodies = _describe(notes, bends, turns, X, H, snaps, allowed)
        d.update(score)
        if len(gzip.compress(json.dumps(d).encode())) < SIZE * len(y) / SR:
            break
    # play it, listen, and correct the body of each sound by what its notes are off on average, 6 dB at most
    heard = play(d, len(y)).mean(0)
    off = [(db(_body(h)[1]) - db(_body(_harmonics(heard, *note, u))[1])).clip(-6, 6) for h, note, u in zip(H, notes, turns)]
    for n, body in enumerate(bodies):
        mine = [o for o, e in zip(off, d["events"]) if e[0] == n]
        body = body + [np.mean([o[j] for o in mine if len(o) > j], 0) for j in range(len(body))]
        d["sounds"][n].update(_regions(body, allowed))
    return d


def _voices(t, spread, hz, crisp, snaps, r):
    """Harmonics above the lowest: in step where the wave snaps, and the rest of them a few voices that beat with each
    other, faster the higher they are."""
    k, out, left = K[LOW:], 0, 1
    for strength, turn, knots, places in snaps:
        way = between(t, np.cumsum([0, *knots]), np.cumsum(places)[:, None]) / PLACES
        out = out + strength / 10 * crisp * np.exp(2j * np.pi * (turn / TURN - k * way))
        left = left - (strength / 10 * crisp) ** 2
    for cents in np.linspace(-spread, spread, VOICES) * r.uniform(0.7, 1, VOICES):
        beat = k * hz * (2 ** (cents / 1200) - 1)
        out = out + np.sqrt(np.maximum(left, 0) / VOICES) * np.exp(2j * np.pi * (t[:, None] / 100 * beat + r.random(len(k))))
    return out


def play(d, n):
    """The first n samples of a score, left and right."""
    end = max((e[1] + e[2] for e in d["events"]), default=0)
    out = np.zeros((2, max(n, int(end * SR) + 1000)), np.float32)
    r = np.random.default_rng(0)
    for i, s in enumerate(d["sounds"]):
        # a drawn cycle for every 10 ms of the sound, left and right
        mine = [e for e in d["events"] if e[0] == i]
        hz, t = 440 * 2 ** ((mine[0][3] - 69) / 12), np.arange(int(max(e[2] for e in mine) * 100) + 3)
        level = between(t, np.cumsum([0, *s["rows"]]), np.cumsum(s["body"], 1) * SOFT) @ HATS.T
        high = 10 ** (level / 20) * _voices(t, s["spread"], hz, HATS @ d["crisp"], s["snaps"], r)
        apart = np.exp(1j * np.arctan(HATS @ d["width"]) * (-1) ** K[LOW:])
        wave = np.stack([np.hstack([np.zeros((len(t), 1)), _read(s, t), high * z]) for z in (apart, 1 / apart)])
        cycles = np.fft.irfft((wave * (np.arange(len(K) + 1) * hz < 16000)).astype(np.complex64), CYCLE) * CYCLE / 2
        for _, start, length, pitch, loudness, phase in mine:
            # read through them at the note's pitch, and fade in 3 ms at both ends
            m = np.arange(int(length * SR) + 130)
            at = (_turns(440 * 2 ** ((pitch - 69) / 12), s["bend"], len(m)) + phase) % 1 * CYCLE
            c, u, j, w = at.astype(int), (at % 1).astype(np.float32), m // HOP, (m % HOP / HOP).astype(np.float32)
            draw = lambda j: cycles[:, j, c] * (1 - u) + cycles[:, j, (c + 1) % CYCLE] * u
            fade = np.minimum(1, np.minimum(m, len(m) - m) / 130) * 10 ** (loudness / 20)
            a = round(start * SR)
            out[:, a:a + len(m)] += (draw(j) * (1 - w) + draw(j + 1) * w) * fade
    return out[:, :n] * np.array(d["gain"], np.float32)[:, None]
