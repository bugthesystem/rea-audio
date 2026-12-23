"""The melody layer as a score: notes, single tones that belong to no note, a noise bed, and strikes.

A note is a pitch and its partials. Each partial has one level and one phase per 16th, so a chord beats, sweeps and
decays as it does in the layer and not by chance. Noise is what stands in the valleys between the partials: a level per
band for every 16th. Notes and noise move slowly. All that is fast, a pluck, a stab, a hat, the click of a key, is a
strike: at its moment every band jumps up by so many dB and falls back.

measure() finds the strikes and takes them out, finds the notes in what is left with a harmonic factorisation, measures
every partial against what all the others leave over, and keeps those worth their bytes. In the end it plays the score
and makes every strike as loud as it is in the layer. play() needs the score alone. Times and lengths are in 16th steps on
the beat grid."""
import numpy as np

from .common import SR, db, overlap

RATE = SR // 2                                              # tones end at TOP, half the rate is enough for them
KEYS = np.arange(36, 109)                                   # notes looked for, MIDI
PARTIALS, TOP = 40, 9000                                    # at most, and Hz
BANDS = np.array([80, 200, 420, 850, 1700, 3400, 6000, 10000, 16000])  # of the noise, the width and the strikes, Hz
STRUCK = BANDS > 250                                        # those a strike can lift
FADE = .005                                                 # seconds a note takes to start, and to end
LONGEST = 16                                                # steps a note can last
SPREAD = .008                                               # seconds between the two sides of a wide sound
FALLS = np.array([.01, .02, .04, .08])                      # seconds a strike can take to fall to a third
MOST = 50                                                   # dB a strike can lift
TICK = 220                                                  # samples between two looks at the level of the bands
BUDGET = 1800                                               # bytes per second for the partials and the strikes
DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"


def _hz(key):
    return 440 * 2 ** ((np.asarray(key, float) - 69) / 12)


GRID = _hz(np.arange(28, 133, 1 / 3))                       # thirds of a semitone, 40 Hz - 16 kHz
AROUND = np.geomspace(50, 10000, 46)                        # centres of the bands a partial has to stand out in, Hz
VIEWS = ((1024, 441, 700 * (np.geomspace(1 + 30 / 700, 1 + 16000 / 700, 66)[1:-1] - 1)),  # window, hop, band centres:
         (8192, 2048, _hz(np.arange(23, 121))))              # 10 ms and mel bands for time, 46 ms and semitones for pitch


def _near(f, centres=BANDS):
    """Weights (centre, frequency) of a straight line between neighbouring centres, on a log axis."""
    k = np.arange(len(centres))
    return np.maximum(0, 1 - np.abs(np.interp(np.log(np.maximum(f, 20)), np.log(centres), k) - k[:, None]))


def _nearest(f, centres):
    return np.interp(np.log(f), np.log(centres), np.arange(len(centres))).round().astype(int)


def _written(level):
    """Levels (dB) as text: a digit says how many times 3 dB below full scale (a = 10, b = 11 ...), "-" is silence."""
    return "".join(DIGITS[int(round(min(v, 0) / -3))] if v > -97 else "-" for v in level)


def _read(text):
    return [-3. * int(v, 36) if v != "-" else -200. for v in text]


def _bank(centres, n):
    """Triangles between neighbouring centres (Hz) over FFT bins; the nearest bins where the FFT is coarser than that."""
    f = np.fft.rfftfreq(n, 1 / SR)
    e = np.r_[centres[0] ** 2 / centres[1], centres, centres[-1] ** 2 / centres[-2]][:, None]
    w = np.maximum(0, np.minimum((f - e[:-2]) / (e[1:-1] - e[:-2]), (e[2:] - f) / (e[2:] - e[1:-1])))
    thin = w.sum(1) < 1
    w[thin] = np.maximum(0, 1 - np.abs(f - centres[thin, None]) / f[1])
    return w.astype(np.float32)


def _spectra(x, n, hop, read):
    """read(power spectra) of Hann windows every hop samples, mean of the channels; a full-scale sine peaks at 1."""
    w, at, out = np.hanning(n).astype(np.float32), np.arange(0, x.shape[1], hop), 0
    for c in np.pad(x, ((0, 0), (n // 2, n))):
        out = out + np.concatenate([read(np.abs(np.fft.rfft(c[at[i:i + 500, None] + np.arange(n)] * w)) ** 2)
                                    for i in range(0, len(at), 500)])
    return out * (4 / n) ** 2 / len(x)


def _views(x):
    return [_spectra(x, n, hop, lambda p, bank=_bank(c, n).T: p @ bank) for n, hop, c in VIEWS]


def _steps(d):
    """Time (s) of every 16th step, and of the end."""
    beats = np.asarray(d["beats"])
    return np.interp(np.arange((len(beats) - 1) * 4 + 1) / 4, np.arange(len(beats)), beats)


# Playing ------------------------------------------------------------------------------------------------------------

def _note(steps, start, length, key, count):
    """A note of so many partials, ready to be drawn or measured, with the times (s) where its 16ths meet."""
    inner = np.arange(np.ceil(start + .351), np.floor(start + length - .351) + 1)
    edge = np.interp(np.r_[start, inner, start + length], np.arange(len(steps)), steps)
    return {"start": start, "length": length, "key": key, "hz": _hz(key), "edge": edge, "partials": np.arange(1, count + 1)}


def _windows(edge, n):
    """First sample, and the weight of every 16th of a note (16th x samples): each hands over to the next, middle to
    middle. Together they are the note's envelope."""
    first, last = int(edge[0] * RATE), min(int((edge[-1] + FADE) * RATE), n)
    t = np.arange(first, last) / RATE
    fade = np.clip(np.minimum(t - edge[0], edge[-1] + FADE - t) / FADE, 0, 1)
    middle = (edge[1:] + edge[:-1]) / 2
    return first, np.stack([np.interp(t, middle, one) * fade for one in np.eye(len(middle))]).astype(np.float32)


def _turns(hz, count, m):
    """Partials 1 to count as turning unit vectors, m samples each: every one is the last one times the first."""
    once = np.exp(2j * np.pi * hz / RATE * np.arange(m)).astype(np.complex64)
    return np.multiply.accumulate(np.broadcast_to(once, (count, m)), 0)


def _wave(note, n):
    """First sample and waveform of a note from its `sound`: a complex level per partial and 16th."""
    first, w = _windows(note["edge"], n)
    return first, ((note["sound"] @ w) * _turns(note["hz"], len(note["sound"]), w.shape[1])).real.sum(0)


def _tones(d, notes, n):
    """All notes, left and right. The side is the middle a moment later minus the middle a moment earlier."""
    m = -(-n // 4410) * 2205                                # a length the FFT likes
    out = np.zeros(m, np.float32)
    for note in notes:
        first, wave = _wave(note, m)
        out[first:first + len(wave)] += wave
    f, spectrum = np.fft.rfftfreq(m, 1 / RATE), np.fft.rfft(out) * 2
    side = 1j * np.sin(2 * np.pi * SPREAD * f) * np.sqrt(2 * np.asarray(d["width"]) @ _near(f))
    return np.stack([np.fft.irfft(spectrum * (1 + s), 2 * m)[:n] for s in (side, -side)]).astype(np.float32)


def _shares(d, t):
    """How much each 16th's noise counts at each time (time, 16th): one hands over to the next, middle to middle."""
    steps = _steps(d)
    k = np.interp(t, (steps[1:] + steps[:-1]) / 2, np.arange(len(steps) - 1)).astype(np.float32)
    return np.maximum(0, 1 - np.abs(k[:, None] - np.arange(len(steps) - 1, dtype=np.float32)))


def _moments(n):
    """The times (s) at which _filter() can change its gain."""
    return np.arange(0, n + 512, 128) / SR


def _filter(x, gain):
    """x through a gain in dB (moment, band), in overlapping windows of 12 ms."""
    size, hop, n = 512, 128, len(x)
    at, w = np.arange(len(gain)) * hop, np.sqrt(np.hanning(size + 1)[:-1]).astype(np.float32)
    gain = 10 ** (gain @ _near(np.fft.rfftfreq(size, 1 / SR)) / 20).astype(np.float32)
    x = np.pad(x, (size // 2, 2 * size))[at[:, None] + np.arange(size)] * w
    return overlap(np.fft.irfft(np.fft.rfft(x) * gain, size) * w / 2, hop)[size // 2:size // 2 + n]


def _noise(d, bed, n):
    """The bed: white noise, one for the middle and one for the side."""
    side = np.asarray(d["width"])
    level = _shares(d, _moments(n)) @ np.asarray(bed, np.float32)
    white = np.random.default_rng(1).normal(0, 1, (2, n)).astype(np.float32)
    middle, side = (_filter(x, level + db(share)) for x, share in zip(white, (1 / (1 + side), side / (1 + side))))
    return np.stack([middle + side, middle - side])


def _strike(x, strikes, sign=1):
    """The layer struck: after each strike every band is louder by its strength and falls back until the next one.
    With sign -1 the strikes are taken out again."""
    (at, strength, fall), t = strikes, _moments(x.shape[1])
    k = np.searchsorted(at, t, "right")                     # 0: before the first
    at, strength, fall = np.r_[0, at], np.r_[np.zeros((1, len(BANDS))), strength], np.r_[1, fall]
    gain = sign * np.exp((at[k] - t) / fall[k])[:, None] * strength[k]
    return np.stack([_filter(y, gain) for y in x])


def _notes(d):
    """The notes of a score, ready to be drawn."""
    steps, notes = _steps(d), []
    for start, length, key, levels, phases in d["notes"]:
        levels, phases = [_read(row) for row in levels.split(" ")], iter(phases)
        sound = np.zeros((max(map(len, levels)), len(levels)), np.complex64)
        for k, row in enumerate(levels):
            for h, level in enumerate(row):
                if level > -200:
                    sound[h, k] = 10 ** (level / 20) * np.exp(.125j * np.pi * int(next(phases), 16))
        notes.append(_note(steps, start, length, key, len(sound)) | {"sound": sound})
    return notes


def _strikes(d):
    """The strikes of a score: times (s), strengths (dB, in every band) and how long they take to fall (s)."""
    steps, digits = _steps(d), np.array([[int(v, 36) for v in text] for _, text in d["strikes"]], int)
    digits = digits.reshape(-1, 1 + len(BANDS))             # also if there are none
    return np.interp([at for at, _ in d["strikes"]], np.arange(len(steps)), steps), 3. * digits[:, 1:], FALLS[digits[:, 0]]


def _bare(d, n):
    """The layer before it is struck."""
    return _tones(d, _notes(d), n) + _noise(d, [_read(row) for row in d["bed"]], n)


def play(d, n):
    """The layer (2, n) from its score alone."""
    return _strike(_bare(d, n), _strikes(d))


# Finding the notes --------------------------------------------------------------------------------------------------

def _tuning(x):
    """How far the layer sits from A = 440 Hz, in semitones: the mean angle of its spectral peaks on the semitone circle."""
    def peaks(p):
        a, b, c = p[:, 79:1599], p[:, 80:1600], p[:, 81:1601]  # 215 Hz - 4.3 kHz
        f = (np.arange(80, 1600) + np.clip(.5 * (c - a) / (2 * b - a - c + 1e-15), -.5, .5)) * SR / 16384
        return (np.sqrt(b) * ((b > a) & (b > c)) * np.exp(24j * np.pi * np.log2(f / 440))).sum(1)
    return float(np.angle(_spectra(x, 16384, 16384, peaks).sum()) / 2 / np.pi)


def _factor(x, tuning, rounds=100, hop=1024):
    """Layer = notes x sounds + smooth noise bands (non-negative factors, Kullback-Leibler), where a sound is one set of
    partial levels that slides along the keyboard. Returns the amplitude (time, key), and seconds per row."""
    h, seen, sine = np.arange(1, 25), [], []
    for n, part in ((8192, GRID < 500), (4096, (GRID >= 500) & (GRID < 2000)), (2048, GRID >= 2000)):
        bank = _bank(GRID, n)[part].T                       # long windows only where neighbouring keys are close
        seen.append(_spectra(x, n, hop, lambda p: p @ bank))
        k = np.arange(n // 2 + 1) - (_hz(KEYS + tuning)[:, None] * h)[..., None] * n / SR
        sine.append((np.sinc(k) + .5 * np.sinc(k - 1) + .5 * np.sinc(k + 1)) ** 2 @ bank)
    seen, sine = (np.sqrt(np.concatenate(v, -1)).astype(np.float32) for v in (seen, sine))
    sine[_hz(KEYS + tuning)[:, None] * h > 15000] = 0
    unit = sine.sum(2).max()
    sine /= unit
    level = np.stack([h ** -.4, h ** -1., h ** -2.])        # bright, medium and dark to start with
    level /= level.sum(1, keepdims=True)
    bed, kinds, notes = _near(GRID), len(level), len(level) * len(KEYS)
    bed /= bed.sum(1, keepdims=True)

    def words():
        return np.concatenate([np.einsum("ih,khf->ikf", level, sine).reshape(notes, -1), bed]).astype(np.float32)
    W = words()
    H = np.maximum(seen @ W.T, 1e-6)
    small = np.percentile(seen, 99) / 2 + 1e-9
    for r in range(rounds):                                 # the last term silences what is hardly needed
        H *= (seen / (H @ W + 1e-6)) @ W.T / (W.sum(1) + (.5 * small / (H + small) if r > 20 else 0) + 1e-9)
        if r % 2 and r > 10:                                # learn each sound's partials from all its notes
            pull = (H[:, :notes].T @ (seen / (H @ W + 1e-6))).reshape(kinds, len(KEYS), -1)
            much = H[:, :notes].sum(0).reshape(kinds, -1)
            level *= np.einsum("ikf,khf->ih", pull, sine) / (np.einsum("ik,kh->ih", much, sine.sum(2)) + 1e-9)
            total = level.sum(1, keepdims=True) + 1e-12
            level /= total
            H[:, :notes] *= np.repeat(total[:, 0], len(KEYS)).astype(np.float32)
            W = words()
    return np.einsum("tik,i->tk", H[:, :notes].reshape(len(H), kinds, -1), level.max(1) / unit), hop / SR


def _curves(x):
    """Level (dB) of every band each TICK, no lower than what counts beside the loud moments."""
    p = db(_spectra(x, 512, TICK, lambda p, bank=_bank(BANDS, 512).T: p @ bank))
    return np.maximum(p, np.maximum(np.percentile(p, 99, axis=0) - 45, p.max() - 75))


def _find_strikes(x):
    """Where three bands jump by 4 dB in 15 ms, for a held note that shimmers moves only one or two. Returns the
    times (s), how far every band falls back from there (dB), and how fast (s)."""
    p = _curves(x)
    rise = p - np.min([np.pad(p, ((k, 0), (0, 0)), mode="edge")[:-k] for k in range(2, 6)], 0)
    jump = np.maximum(rise - 3, 0) @ STRUCK
    top = np.lib.stride_tricks.sliding_window_view(np.pad(jump, 3), 7).max(1)
    first = np.flatnonzero((jump == top) & (np.sort(rise * STRUCK, 1)[:, -3] > 4))
    since = np.arange(len(p)) - np.repeat(np.r_[0, first], np.diff(np.r_[0, first, len(p)]))

    def mean(v):
        return np.add.reduceat(v * (since < 30)[:, None], first) / np.minimum(np.diff(np.r_[first, len(p)]), 30)[:, None]
    tried = []
    for fall in FALLS:                                      # level = rest + strength x shape, by least squares
        shape = np.exp(-since * TICK / SR / fall)[:, None]
        both, spread = mean(shape * p) - mean(shape) * mean(p), mean(shape ** 2) - mean(shape) ** 2 + 1e-3
        strength = np.clip(both / spread, 0, MOST) * STRUCK
        tried.append((strength, (strength * (2 * both - strength * spread)).sum(1)))
    best, each = np.argmax([gain for _, gain in tried], 0), np.arange(len(first))
    return first * TICK / SR - .004, np.stack([strength for strength, _ in tried])[best, each], FALLS[best]


def _peaks(p, at):
    """Level of every band (strike, band) at the strikes, the loudest within 15 ms."""
    return p[np.minimum((at * SR / TICK).round().astype(int) + 1 + np.arange(4)[:, None], len(p) - 1)].max(0)


def _under(x, d, at):
    """The least noise (dB) each 16th needs for its strikes to lift, with 10 dB to spare."""
    under = np.full((len(_steps(d)) - 1, len(BANDS)), -200.)
    level = _peaks(_curves(x), at) - (MOST - 10) - db(6 / 512 * _bank(BANDS, 512).sum(1))
    for near, v in zip(_shares(d, at) > 0, level):
        under[near] = np.maximum(under[near], np.where(STRUCK, v, -200))
    return under


def _correct_strikes(x, d, strikes, rounds=2):
    """Play the score, and make every strike as loud as it is in the layer."""
    at, strength, fall = strikes
    y, want = _bare(d, x.shape[1]), _curves(x)
    for _ in range(rounds):
        more = _peaks(want, at) - _peaks(_curves(_strike(y, (at, strength, fall))), at)
        strength = np.clip(strength + more * STRUCK, 0, MOST)
    return at, strength, fall


def _cut(act, dt, onsets, longest):
    """Activations -> notes (dB, start, end (s), key), loud ones first: a key sounds while it is within 42 dB of the
    loudest, and is struck again where it rises 4 dB at an onset. No note is longer than `longest` seconds."""
    total = 20 * np.log10(act + 1e-6)
    gate, notes = max(total.max() - 42, -65), []

    def at(t):
        return np.clip((np.asarray(t) / dt).round().astype(int), 0, len(total) - 1)
    before, after = at(onsets - .07), at(onsets + .09)
    for key, a in zip(KEYS, total.T):
        edges = np.flatnonzero(np.diff(np.r_[False, a > gate, False].astype(int)))
        for i, j in zip(edges[::2], edges[1::2]):
            struck = list(onsets[(before >= i - 5) & (after < j) & (a[after] - np.maximum(a[before], gate) > 4)])
            starts = struck if struck and struck[0] < i * dt + .15 else [i * dt] + struck
            for s, e in zip(starts, starts[1:] + [j * dt]):
                run = a[at(s + .05):max(at(e), at(s + .05) + 1)]
                e = min(e, s + .05 + (np.flatnonzero(run > run.max() - 20)[-1] + 1) * dt)
                if j - i > 3 and e - s > .06:
                    cuts = np.linspace(s, e, int(np.ceil((e - s) / longest)) + 1)
                    notes += [(float(np.median(run[:at(.25)])), b, c, int(key)) for b, c in zip(cuts[:-1], cuts[1:])]
    return sorted(notes, reverse=True)


# Measuring them -----------------------------------------------------------------------------------------------------

def _fit(rest, notes):
    """Every note takes back its part of the rest and is measured again: least squares over its 16ths, partial by partial."""
    for note in notes:
        first, w = _windows(note["edge"], len(rest))
        z, part = _turns(note["hz"], len(note["partials"]), w.shape[1]), rest[first:first + w.shape[1]]
        if "sound" in note:
            part += ((note["sound"] @ w) * z).real.sum(0)
        square = w @ w.T
        square += np.eye(len(w), dtype=np.float32) * np.trace(square) / len(w) * .03
        sound = np.linalg.solve(square, 2 * ((z.conj() * part) @ w.T).T).T
        note["sound"] = (sound * note.get("on", 1)).astype(np.complex64)
        part -= ((note["sound"] @ w) * z).real.sum(0)


def _leftovers(rest, loud, steps, most=24):
    """The strongest peaks in what the notes leave over, 16th by 16th: tones, as long as they stay."""
    size, tones, live = 16384, [], []
    padded, k = np.pad(rest, RATE), np.arange(30, int(TOP * size / RATE))
    for s, (a, b) in enumerate(zip(steps[:-1], steps[1:])):
        w, centre = np.hanning(int(2 * (b - a) * RATE)), int((a + b) / 2 * RATE)
        at = RATE + centre - len(w) // 2
        X = np.abs(np.fft.rfft(padded[at:at + len(w)] * w, size)) * 2 / w.sum()
        low, top, high = X[k - 1], X[k], X[k + 1]
        hz = (k + np.clip(.5 * (high - low) / (2 * top - low - high + 1e-15), -.5, .5)) * RATE / size
        clear = db(top ** 2) > loud[min(int((a + b) / 2 * SR / 1024), len(loud) - 1), _nearest(hz, AROUND)] - 9
        peak = (top > low) & (top >= high) & clear
        now = []
        for f in hz[peak][np.argsort(-top[peak])[:most]]:
            same = [t for t in live if len(t[1]) < LONGEST and abs(np.log2(f / np.mean(t[1]))) < max(.033, 2 / f)]
            tone = same[0] if same else [s, []]
            tone[1].append(f)
            now.append(tone)
            tones += [] if same else [tone]
        live = now
    return [_note(steps, s, len(f), round(69 + 12 * np.log2(np.mean(f) / 440), 2), 1) for s, f in tones]


def _choose(notes, loud, hiss, steps, budget):
    """Keep the partials worth their bytes: their share of the sound around them, times how far that is above the floor,
    times how long it lasts. Worth nothing is what measuring the hiss alone would have shown, or up to 3 dB more. The
    others are marked, and the next _fit() gives their sound back."""
    floor, worth, cost = np.maximum(np.percentile(loud, 95, axis=0) - 40, loud.max() - 55), [np.zeros(0)], [np.zeros(0)]
    for note in notes:
        middle, band = (note["edge"][1:] + note["edge"][:-1]) / 2, _nearest(note["hz"] * note["partials"], AROUND)[:, None]
        around = loud[np.minimum((middle * SR / 1024).round().astype(int), len(loud) - 1), band]
        share = np.minimum(1, np.abs(note["sound"]) / 10 ** (around / 20))
        chance = hiss[np.minimum(np.searchsorted(steps, middle) - 1, len(hiss) - 1)] @ _near(note["hz"] * note["partials"])
        share *= db(np.abs(note["sound"]) ** 2) > (chance + db(8 / SR / np.maximum(np.diff(note["edge"]), .01))[:, None]).T
        cost.append(np.full(share.size, 1.4 + 5 / share.size))  # its digits, and its part of the note's place and pitch
        note["on"] = share * np.maximum(0, around - floor[band]) * np.diff(note["edge"]) / cost[-1][0]
        worth.append(note["on"].ravel())
    worth, cost = np.concatenate(worth), np.concatenate(cost)
    order = np.argsort(-worth)
    least = worth[order[np.cumsum(cost[order]) < budget][-1:]].sum()
    for note in notes:
        note["on"] = note["on"] > least


# Noise, and levels --------------------------------------------------------------------------------------------------

def _valleys(x, d):
    """Noise in each 16th (16th, band), in dB of white noise as loud. In a long window tones leave valleys between their
    partials and noise does not: the lowest third of the bins tells them apart."""
    def read(n, hop, value):
        cut = [slice(max(1, int(f * n / SR / 1.4)), int(f * n / SR * 1.4) + 2) for f in BANDS]
        return _spectra(x, n, hop, lambda p: np.stack([value(p[:, s], axis=1) for s in cut], 1)) * n / 6

    def valley(p, axis):
        return np.quantile(p, .3, axis) / -np.log(.7)       # the mean, if it is all noise
    share = np.minimum(1, read(8192, 3528, valley) / (read(8192, 3528, np.mean) + 1e-15))
    fast = read(1024, 441, np.mean)
    fast *= np.stack([np.interp(np.arange(len(fast)), np.arange(len(s)) * 8, s) for s in share.T], 1)
    into = _shares(d, np.arange(len(fast)) * .01).T
    return into @ (db(fast) + 120) / np.maximum(1, into.sum(1))[:, None] - 120


def _correct_noise(d, bed, cells, valleys):
    """Move the bed half by the error in the cells where noise is what sounds, half by the noise missing in the valleys."""
    up, much = 0, 1e-9
    for (error, on, tone, noise), (_, hop, c) in zip(cells, VIEWS):
        w = on * (noise / (tone + noise + 1e-12)) ** 2 / error.size
        into, near = _shares(d, np.arange(len(error)) * hop / SR).T, _near(c).T
        up, much = up + into @ (w * error) @ near, much + into @ w @ near
    return np.maximum(bed + .4 * up / (much + np.percentile(much, 90) * .05 + 1e-9) + .4 * np.clip(valleys, -9, 9), -99)


def _correct_notes(notes, cells):
    """Move the level of every partial and 16th by the error where that partial is what sounds: hardly up, for a tone that
    is louder than it was measured stands out as a false note."""
    for note in notes:
        middle, long, up, much = (note["edge"][1:] + note["edge"][:-1]) / 2, np.diff(note["edge"]), 0, .5
        for (error, on, tone, noise), (_, hop, c) in zip(cells, VIEWS):
            band = _nearest(note["hz"] * note["partials"], c)[:, None]
            for part in (-.25, 0, .25):
                at = np.minimum(((middle + part * long) * SR / hop).round().astype(int), len(error) - 1), band
                w = np.minimum(1, np.abs(note["sound"]) ** 2 / (tone[at] + noise[at] + 1e-12)) * on[at]
                up, much = up + w * error[at], much + w
        note["sound"] = (note["sound"] * 10 ** (np.clip(.7 * up / much, -6, 1) / 20)).astype(np.complex64)


def _level(x, d, notes, wanted, rounds=3):
    """Play it, compare in dB above what the layer itself masks, and correct the levels of notes and noise."""
    n, target = x.shape[1], _views(x)
    floor = [np.maximum(np.percentile(t, 95, axis=0) * 1e-4, t.max() * 1e-6) + 1e-12 for t in target]
    bed = wanted - 3
    for _ in range(rounds):
        tone, noise, cells = _tones(d, notes, n), _noise(d, bed, n), []
        for t, a, b, f in zip(target, _views(tone), _views(noise), floor):
            error = np.clip(db(np.maximum(t, f)) - db(np.maximum(a + b, f)), -20, 20)
            weight = (np.maximum(t, a + b) > f).astype(float)
            cells.append((error, weight, a, b))
        _correct_notes(notes, cells)
        bed = _correct_noise(d, bed, cells, wanted - _valleys(tone + noise, d))
    return bed


def measure(x, beats):
    """The score of a separated melody layer (2, n). Times and lengths are in 16th steps; levels are digits that say how
    many times 3 dB below full scale (a = 10, b = 11 ...), "-" being silence.
    notes    [start, length, key, levels, phases], a tone that belongs to no note being a note of one partial.
             levels: a digit for each partial, and a space between 16ths. phases: a digit for each partial that sounds,
             in sixteenths of a turn
    bed      for each step the noise level in each band (BANDS); width: side against middle in each band
    strikes  [time, digits]: which of FALLS, then for each band how many times 3 dB it jumps up"""
    d = {"beats": np.round(beats, 4).tolist()}
    whole, steps, strikes = x, _steps(d), _find_strikes(x)
    strikes = [v[(strikes[0] > steps[0]) & (strikes[0] < steps[-1])] for v in strikes]
    x = _strike(x, strikes, -1)
    middle, side = (_spectra(v[None], 1024, 4096, lambda p: p @ _bank(BANDS, 1024).T).sum(0)
                    for v in (x[0] + x[1], x[0] - x[1]))
    d["width"] = np.minimum(4, side / (middle + 1e-12)).astype(float).round(2).tolist()
    size, y = x.shape[1] // 2, np.zeros(int(max(x.shape[1] / SR, steps[-1]) * RATE) + RATE // 4, np.float32)
    left, right = np.fft.rfft(x[:, :2 * size])[:, :size // 2 + 1]
    y[:size] = np.fft.irfft((left + right) / 4 + 1j * (left - right) / 4, size)  # the side turned by 90 degrees: none cancel
    tuning, rest, loud, notes = _tuning(x), y.copy(), db(_spectra(x, 8192, 1024, lambda p: p @ _bank(AROUND, 8192).T)), []
    for _, a, b, key in _cut(*_factor(x, tuning), strikes[0], LONGEST * np.median(np.diff(steps))):
        a, b = np.interp([a, b], steps, np.arange(len(steps)))
        if b - a > .1:                                      # not after the last beat
            count = min(PARTIALS, int(TOP / _hz(key + 1)))
            notes.append(_note(steps, round(round(a * 20) / 20, 2), max(round(b - a, 1), .3), round(key + tuning, 2), count))
    _fit(rest, notes)
    wanted, tones = _valleys(x, d), _leftovers(rest, loud, steps)
    _fit(rest, tones)
    notes += tones
    _choose(notes, loud, wanted, steps, BUDGET * len(y) / RATE - 9 * len(strikes[0]))
    _fit(rest, notes)
    notes = [note for note in notes if note["on"].any()]
    _fit(rest, notes)
    d["bed"] = [_written(row) for row in np.maximum(_level(x, d, notes, wanted), _under(whole, d, strikes[0]))]
    d["notes"] = []
    for note in sorted(notes, key=lambda v: (v["start"], v["key"])):
        sound, level = note["sound"].T, db(np.abs(note["sound"].T) ** 2)
        on, levels = level > -97, [_written(row).rstrip("-") for row in level]
        phases = np.round(np.angle(sound[on]) * 8 / np.pi).astype(int) % 16
        d["notes"].append([note["start"], note["length"], note["key"], " ".join(levels), "".join(DIGITS[p] for p in phases)])
    at, strength, fall = _correct_strikes(whole, d, strikes)
    at, digits = np.interp(at, steps, np.arange(len(steps))), np.c_[np.searchsorted(FALLS, fall), strength / 3]
    d["strikes"] = [[round(float(a), 2), "".join(DIGITS[round(v)] for v in row)] for a, row in zip(at, digits)]
    return d
