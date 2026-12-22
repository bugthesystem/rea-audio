"""Notes from audio: drum hits and bass lines, found where they happen rather than on a grid.

Drums are explained as a sum of three sounds learned from the track itself (kick, snare or clap, hats) plus
two free ones that soak up everything else; a hit is a sharp rise in one sound's activation. The bass line is
followed as a pitch track and cut into notes at new attacks and pitch changes."""
import numpy as np

from . import analyze

SR = analyze.SR
HOP = 220  # 10 ms
FPS = SR / HOP
PARTS = ("kick", "clap", "hat")
QUIET = 0.02  # a stem that never passes -34 dBFS is what separation left behind, not an instrument


def _mel(y, n_fft=1024, bands=56):
    bank, _ = analyze.mel_bank(n_fft, bands, 30.0, 11000.0)
    mag = analyze.stft(y, n_fft, HOP)
    points = 700 * (10 ** (np.linspace(2595 * np.log10(1 + 30 / 700), 2595 * np.log10(1 + 11000 / 700), bands + 2) / 2595) - 1)
    return mag @ bank.T, points[1:-1]


def _ramp(freqs, lo, hi):
    """0 below lo, 1 above hi, straight in log frequency."""
    return np.clip(np.log2(np.maximum(freqs, 1) / lo) / np.log2(hi / lo), 0, 1)


def _activations(spec, freqs, rounds=60):
    """Non-negative factors of the drum spectrogram, each held to where its drum can live."""
    kick = 1 - _ramp(freqs, 90, 220) + 0.02
    clap = _ramp(freqs, 130, 400) * (1 - 0.6 * _ramp(freqs, 5000, 9000)) + 1e-6
    hat = _ramp(freqs, 3000, 7000) + 1e-6
    rng = np.random.default_rng(0)
    free = 0.3 * rng.uniform(0.5, 1, (2, len(freqs)))
    prior = np.stack([kick, clap, hat, *free])
    w = prior / prior.sum(axis=1, keepdims=True)
    v = spec + 1e-9
    h = np.maximum(v @ w.T, 1e-9)
    for i in range(rounds):  # multiplicative updates, Kullback-Leibler
        ratio = v / (h @ w + 1e-9)
        h *= (ratio @ w.T) / w.sum(axis=1)
        ratio = v / (h @ w + 1e-9)
        w *= (h.T @ ratio) / h.sum(axis=0)[:, None]
        w[:3] = w[:3] * prior[:3] ** (0.15 if i < rounds // 2 else 0.05)  # learn the sound, keep the drum
        scale = w.sum(axis=1, keepdims=True) + 1e-12
        w /= scale
        h *= scale[:, 0]
    return h


def peaks(curve, threshold, gap=0.05):
    """Frames where the curve peaks above the threshold, at least `gap` seconds apart, strongest first."""
    reach = max(1, int(round(gap * FPS)))
    padded = np.pad(curve, reach)
    top = np.lib.stride_tricks.sliding_window_view(padded, 2 * reach + 1).max(axis=1)
    found = np.flatnonzero((curve >= top) & (curve > threshold))
    return found[np.insert(np.diff(found) > 1, 0, True)] if len(found) else found


def split(strengths, low, high):
    """Where real hits part from another drum leaking in: the widest divide between the two groups of strengths,
    kept between `low` and `high`."""
    x = np.sort(strengths[strengths > 0.04])
    if len(x) < 8:
        return low
    cuts = np.linspace(low, high, 25)
    spread = []
    for c in cuts:
        n = np.searchsorted(x, c)
        spread.append(0 if n in (0, len(x)) else n * (len(x) - n) * (x[n:].mean() - x[:n].mean()) ** 2)
    best = np.flatnonzero(np.array(spread) >= 0.98 * max(spread)) if max(spread) else [0]
    return float(cuts[best[len(best) // 2]])


# How quiet a real hit can be, as a share of the drum's loud hits: (lowest, highest) cut-off considered.
RANGE = {"kick": (0.2, 0.55), "clap": (0.3, 0.8), "hat": (0.05, 0.12)}


# How long each drum lasts at least, in frames: a kick's click passes through the snare's range too quickly to be one.
HOLD = {"kick": 7, "clap": 8, "hat": 1}


def attack(curve, hold):
    """How far the curve jumps at each frame and stays up for `hold` frames."""
    total = np.concatenate([[0], np.cumsum(np.concatenate([np.full(2, curve[0]), curve, np.full(hold, curve[-1])]))])
    t = np.arange(len(curve)) + 2
    after = (total[t + hold] - total[t]) / hold
    sharp = np.maximum(0, np.concatenate([curve[1:], curve[-1:]]) - np.concatenate([curve[:1], curve[:-1]]))
    return np.sqrt(np.maximum(0, after - (total[t - 1] - total[t - 2])) * sharp)


# Where a drum's hit sits relative to the frame it was found in, in seconds, and the band its attack shows in.
LAG = {"kick": -0.007, "clap": 0.030, "hat": 0.028}
BAND = {"kick": (40, 4000), "clap": (900, 6000), "hat": (6000, 11000)}


def sharpen(y, times, part, reach=0.012):
    """Hit times to about a millisecond: the steepest rise of the drum's own band near where each hit was found."""
    if not len(times):
        return []
    size, step = 128, 22  # 6 ms windows every millisecond
    mag = analyze.stft(np.pad(y, size // 2), size, step)
    freqs = np.fft.rfftfreq(size, 1 / SR)
    lo, hi = BAND[part]
    level = np.log(mag[:, (freqs >= lo) & (freqs <= hi)].sum(axis=1) + 1e-3)
    rise = np.maximum(0, level[4:] - level[:-4])  # centred two steps later
    out, spread = [], int(2.5 * reach * SR / step)
    weight = np.exp(-0.5 * (np.arange(-spread, spread + 1) * step / SR / reach) ** 2)
    rise = np.pad(rise, spread + 2)
    for t in times:
        i = int(round((t + LAG[part]) * SR / step))
        near = rise[max(0, i):i + 2 * spread + 1]
        best = int(np.argmax(near * weight[:len(near)])) - spread if len(near) and near.max() > 0.3 else 0
        out.append(max(0.0, (i + best) * step / SR))
    return out


def drums(y, doubt=None):
    """{part: [(seconds, velocity 0-1)]} from a drum stem (or a mix, less cleanly). Pass a dict as `doubt` to get,
    for each part, the share of possible hits too close to the cut-off to call."""
    if np.abs(y).max(initial=0) < QUIET:
        return {p: [] for p in PARTS}
    spec, freqs = _mel(y)
    h = _activations(np.sqrt(spec / spec.max()), freqs)
    out, kicks = {}, None
    for k, part in enumerate(PARTS):
        rise = attack(h[:, k], HOLD[part])
        if part == "clap" and kicks is not None and len(kicks[0]) >= 8:
            rise = unleak(rise, *kicks)
        found = peaks(rise, 1e-6)
        strong = np.sort(rise[found])[::-1]
        scale = strong[:max(8, int(len(y) / SR))].mean() if len(strong) else 0  # about one loud hit a second
        cut = split(rise[found] / scale, *RANGE[part]) * scale if scale > 1e-4 else np.inf
        hits = [i for i in found if rise[i] > cut]
        if doubt is not None and hits:
            doubt[part] = round(float(np.mean(np.abs(rise[found][rise[found] > 0.5 * cut] / cut - 1) < 0.25)), 2)
        if part == "kick":
            kicks = np.array(hits, int), rise
        times = sharpen(y, [i / FPS for i in hits], part)
        out[part] = sorted((float(t), float(np.clip(rise[i] / scale, 0.05, 1))) for t, i in zip(times, hits))
    return out


def unleak(rise, kicks, kick_rise):
    """Take the kick's own body out of the snare's curve. Most kicks have no snare on them, so the quieter
    kicks in the snare's range show how much of a kick leaks there."""
    near = np.stack([rise[np.clip(kicks + d, 0, len(rise) - 1)] for d in range(-3, 4)]).max(axis=0)
    leak = 1.3 * np.quantile(near / (kick_rise[kicks] + 1e-9), 0.25)
    out = rise.copy()
    for i in kicks:
        a, b = max(0, i - 4), i + 5
        out[a:b] = np.maximum(0, rise[a:b] - leak * kick_rise[i])
    return out


LOW, HIGH = 24, 64
SHORTEST = 6  # frames; a 16th at 180 BPM is 8
SLIDE = 16  # a pitch still moving this soon after the start is a slide into the note, not a new one


def settle(y, start, end, near, tuning):
    """The semitone a low note rests on. Frames are too short to tell neighbours apart down there, so the whole
    note is measured at once (the window favours its middle, past an 808's glide). `near` can be a kick's rumble
    an octave or two below a short note, so the octaves above are tried too."""
    x = y[int(start * SR):int(end * SR)]
    if len(x) < 512:
        return near
    size = 32768
    mag = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)), size))

    def strength(note):
        f = 440 * 2 ** ((note + tuning - 69) / 12)
        return sum(0.6 ** (n - 1) * np.sqrt(mag[int(round(f * n * size / SR))]) for n in range(1, 9))
    return max((n for n in (near, near - 1, near + 1, near + 12, near + 24) if n < HIGH), key=strength)


def bass(y, sensitivity=0.12):
    """[(start, end, midi note, velocity)] from a bass stem: one line, one note at a time."""
    if np.abs(y).max(initial=0) < QUIET:
        return []
    n_fft = 4096
    mag = analyze.stft(np.pad(y, n_fft // 2), n_fft, HOP)  # centred, so a pitch starts when the note does
    pitches = LOW - 1 / 3 + np.arange(3 * (HIGH - LOW)) / 3  # a third below, on, and a third above each note
    salience = np.zeros((len(mag), len(pitches)))
    root = np.sqrt(mag)
    for n in range(1, 6):
        f = 440 * 2 ** ((pitches - 69) / 12) * n
        x = f / (SR / n_fft)
        i = np.minimum(x.astype(int), root.shape[1] - 2)
        salience += 0.8 ** (n - 1) * (root[:, i] * (1 - (x - i)) + root[:, i + 1] * (x - i))
    tuned = salience.reshape(len(mag), -1, 3)
    offset = int(tuned.max(axis=1).sum(axis=0).argmax())  # the track's own tuning, a third of a semitone at a time
    grid = tuned[:, :, offset]
    # A smooth path through the pitches: staying is free, moving costs a little.
    score = grid / (np.quantile(grid.max(axis=1), 0.95) + 1e-9)
    path = np.zeros(score.shape, int)
    total = score[0].copy()
    for t in range(1, len(score)):
        jump = total.max() - 0.35
        stay = total >= jump
        path[t] = np.where(stay, np.arange(len(total)), int(total.argmax()))
        total = np.where(stay, total, jump) + score[t]
    line = np.zeros(len(score), int)
    line[-1] = int(total.argmax())
    for t in range(len(score) - 1, 0, -1):
        line[t - 1] = path[t][line[t]]
    # Loudness and attacks from a short window, so fast lines stay separate notes.
    fast = analyze.stft(np.pad(y, 256), 512, HOP)
    fast = np.pad(fast, ((0, max(0, len(mag) - len(fast))), (0, 0)))[:len(mag)]
    f = np.fft.rfftfreq(512, 1 / SR)
    level = fast[:, (f > 30) & (f < 2500)].sum(axis=1)
    loud = np.quantile(level, 0.95) + 1e-9
    log = np.log1p(20 * level / loud)
    rise = np.concatenate([[0, 0], np.maximum(0, log[2:] - log[:-2])])

    def foot(t):
        """Where the climb to t began: a separated note that starts on a kick can take 50 ms to come through."""
        while t > 1 and log[t - 1] - log[t - 2] > 0.1:
            t -= 1
        return t
    attacks = {foot(t) for t in peaks(rise, sensitivity * np.log1p(20), gap=0.06)}
    sounding = level > 0.06 * loud
    notes, start = [], None

    def close(a, b):
        if b - a >= SHORTEST:
            near = LOW + int(np.bincount(line[a + (b - a) // 2:b]).argmax())
            notes.append((a / FPS, b / FPS, settle(y, a / FPS, b / FPS, near, (offset - 1) / 3),
                          float(np.clip(level[a:b].max() / loud, 0.1, 1))))
    for t in range(len(line)):
        if not sounding[t]:
            if start is not None:
                close(start, t)
            start = None
        elif start is None:
            start = foot(t)
        elif t in attacks and t - start >= SHORTEST or line[t] != line[t - 1] and t - start >= SLIDE:
            close(start, t)
            start = t
    if start is not None:
        close(start, len(line))
    return notes
