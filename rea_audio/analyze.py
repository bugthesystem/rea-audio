"""Local measurements: levels, tempo, beats, key, chords, sections and production.

Everything here is computed from the decoded signal with numpy. Values that are
interpretations rather than direct measurements are returned with a confidence
and are written with a `~` in the package.
"""

import numpy as np

from .compose import PITCHES

SR = 22050
HOP = 256
FPS = SR / HOP
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def db(x):
    return 20 * np.log10(np.maximum(x, 1e-10))


def stft(y, n_fft, hop):
    """Magnitude spectrogram, frames x bins, computed in chunks."""
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    view = np.lib.stride_tricks.sliding_window_view(y, n_fft)[::hop]
    window = np.hanning(n_fft).astype(np.float32)
    out = np.empty((len(view), n_fft // 2 + 1), dtype=np.float32)
    for start in range(0, len(view), 1024):
        out[start:start + 1024] = np.abs(np.fft.rfft(view[start:start + 1024] * window, axis=1))
    return out


def mel_bank(n_fft, n_mels=40, fmin=30.0, fmax=8000.0):
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    edges = hz(np.linspace(mel(fmin), mel(fmax), n_mels + 2))
    freqs = np.fft.rfftfreq(n_fft, 1 / SR)
    bank = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for i in range(n_mels):
        lo, mid, hi = edges[i:i + 3]
        bank[i] = np.clip(np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)), 0, None)
    return bank, edges[1:-1]


def onset_envelope(mel_log):
    flux = np.maximum(0, np.diff(mel_log, axis=0)).sum(axis=1)
    flux = np.concatenate([[0], flux])
    width = int(FPS * 0.5) | 1
    local = np.convolve(flux, np.ones(width) / width, mode="same")
    onset = np.maximum(0, flux - local)
    return onset / (onset.std() + 1e-9)


def estimate_tempo(onset):
    o = onset - onset.mean()
    n = len(o)
    ac = np.fft.irfft(np.abs(np.fft.rfft(o, 2 * n)) ** 2)[:n]
    ac /= ac[0] + 1e-9
    lags = np.arange(int(FPS * 60 / 240), min(int(FPS * 60 / 40), n // 2))
    if not len(lags):
        return None, 0.0, None
    score = ac[lags] + 0.5 * ac[np.minimum(2 * lags, n - 1)]
    bpm = 60 * FPS / lags
    weighted = score * np.exp(-0.5 * (np.log2(bpm / 120) / 0.9) ** 2)
    i = int(np.argmax(weighted))
    if 0 < i < len(lags) - 1:
        a, b, c = weighted[i - 1:i + 2]
        shift = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) else 0
    else:
        shift = 0
    lag = lags[i] + shift
    alternatives = {}
    for factor in (2, 0.5):
        j = np.argmin(np.abs(lags - lag / factor))
        alternatives[round(float(60 * FPS / lags[j]), 1)] = float(weighted[j] / (weighted[i] + 1e-9))
    alt = max(alternatives, key=alternatives.get) if alternatives else None
    return 60 * FPS / lag, float(max(ac[lags[i]], 0)), (alt, alternatives.get(alt, 0))


def halfway_ratio(onset, beats):
    """Onset halfway between beats over onset on them: near 1 when a four-on-the-floor track was
    read at half tempo (the halfway points are kicks too)."""
    if len(beats) < 8:
        return 0.0
    peak = lambda frames: np.array([onset[max(0, b - 2):b + 3].max() for b in frames])
    mids = peak(((beats[:-1] + beats[1:]) // 2).astype(int))
    return float(mids.mean() / (peak(beats).mean() + 1e-9))


def harmonic_octave(segments, beat_period, beat_strength=0.0, halfway=0.0):
    """Correct a tempo read at the wrong octave. Below 82 BPM, halfway points as strong as the beats
    mean double. Chords of ~8 beats with weak beats (no drum grid) mean half: over a strong beat,
    long chords are just dance music holding a chord for bars. Chords of ~2 beats at a slow tempo
    mean double."""
    bpm = 60 / beat_period
    if bpm < 82 and halfway > 0.75:
        return 2.0  # the halfway points hit as hard as the beats: a kick on every beat of a faster tempo
    lengths = [(seg["end"] - seg["start"]) / beat_period for seg in segments if seg["chord"]]
    if len(lengths) < 6:
        return 1.0
    typical = float(np.median(lengths))
    if typical >= 7.0 and bpm > 105 and beat_strength < 0.35:
        return 0.5
    if typical <= 2.5 and bpm < 82:
        return 2.0
    return 1.0


def track_beats(onset, bpm, tightness=100.0):
    """Dynamic-programming beat tracker (Ellis 2007)."""
    period = 60 * FPS / bpm
    smooth = np.convolve(onset, np.exp(-0.5 * (np.arange(-int(period / 4), int(period / 4) + 1) / (period / 16)) ** 2), mode="same")
    smooth = smooth / (smooth.std() + 1e-9)
    n = len(smooth)
    score = smooth.copy()
    back = np.full(n, -1)
    lo_off, hi_off = int(round(2 * period)), int(round(period / 2))
    for i in range(hi_off, n):
        prev = np.arange(max(0, i - lo_off), i - hi_off + 1)
        if not len(prev):
            continue
        cand = score[prev] - tightness * np.log((i - prev) / period) ** 2
        j = int(np.argmax(cand))
        if cand[j] > 0:
            score[i] = smooth[i] + cand[j]
            back[i] = prev[j]
    tail = slice(max(0, n - int(period)), n)
    i = tail.start + int(np.argmax(score[tail]))
    beats = []
    while i >= 0:
        beats.append(i)
        i = back[i]
    beats = np.array(beats[::-1])
    # Drop beats in leading/trailing silence only; gaps inside the track stay on the grid.
    if len(beats):
        alive = np.nonzero(smooth[beats] > 0.05 * np.median(smooth[beats]))[0]
        beats = beats[alive[0]:alive[-1] + 1] if len(alive) else beats
    return beats


def steady_beats(onset, bpm, beats, keep=0.9):
    """The tracked beats, or one constant pulse when it explains the onsets about as well. Machine-made music does
    not drift, and a single pulse is not fooled by an intro whose only sounds are off the beat."""
    if len(beats) < 16:
        return beats
    kernel = np.exp(-0.5 * (np.arange(-4, 5) / 1.5) ** 2)
    smooth = np.convolve(onset, kernel / kernel.sum(), mode="same")
    first, last = beats[0], beats[-1]
    frames = np.arange(len(smooth))
    best = (-1.0, None)
    span = last - first
    for period in 60 * FPS / (bpm * np.linspace(0.96, 1.04, 1 + int(np.clip(0.16 * span / 4, 80, 1600)))):
        count = int(span / period)
        phases = np.arange(0, period, 1.0)
        grid = first + phases[:, None] + period * np.arange(count)
        score = np.interp(grid, frames, smooth).mean(axis=1)
        k = int(score.argmax())
        if score[k] > best[0]:
            best = (float(score[k]), (first + phases[k], period))
    tracked = float(np.interp(beats, frames, smooth).mean())
    if best[1] is None or best[0] < keep * tracked:
        return beats
    start, period = best[1]
    start -= period * np.floor(start / period)
    grid = np.arange(start, len(smooth) - 1, period)
    half = period / 2
    return np.round(grid[(grid >= first - half) & (grid <= last + half)]).astype(int)


ENTRY_WEIGHT = 1.0  # against the kick accent and the chord changes, which score about 1 each


def layer_entries(mel_log, beats):
    """How much new sound comes in at each beat and stays: kicks, basses and pads enter on the first beat of a bar,
    which is the only sign of it when four kicks sound the same."""
    edges = np.append(beats, len(mel_log))
    # The peak in each beat, not the mean: a pad that fades in over a beat came in on that beat, not on the next.
    level = np.array([mel_log[a:b].max(axis=0) if b > a else mel_log[min(a, len(mel_log) - 1)] for a, b in zip(edges, edges[1:])])
    rise = np.zeros(len(level))
    for i in range(2, len(level) - 4):
        before, after = level[max(0, i - 4):i], level[i:i + 4]
        rise[i] = np.maximum(0, after.min(axis=0) - before.max(axis=0)).mean()  # louder than the last bar, for a whole bar
    peak = np.array([v == rise[max(0, i - 2):i + 3].max() for i, v in enumerate(rise)])
    return np.where(peak, rise, 0) ** 2


def refine_tempo(beat_times):
    """Tempo from a line through the beats, counted by grid position, not list index."""
    if len(beat_times) < 8:
        return None
    period = float(np.median(np.diff(beat_times)))
    # Count beat by beat: dividing the whole time by one rounded period would lose or gain beats over a track.
    idx = np.concatenate([[0], np.cumsum(np.maximum(1, np.round(np.diff(beat_times) / period)))])
    slope = np.polyfit(idx, beat_times, 1)[0]
    return 60 / slope


def without_overtones(mag):
    """Take out what each strong tone adds at 5 and 7 times its pitch: a false major third and a false seventh."""
    near = np.maximum(mag, np.maximum(np.roll(mag, 1, axis=1), np.roll(mag, -1, axis=1)))
    bins, spill = np.arange(mag.shape[1]), np.zeros_like(mag)
    for h in (5, 7):
        spill = np.maximum(spill, near[:, np.round(bins / h).astype(int)] / h)
    return np.maximum(mag - spill, 0)


def chroma_features(y):
    """Tonal chroma and bass chroma per frame (hop 1024), from spectral peaks."""
    n_fft, hop = 8192, 1024
    mag = stft(y, n_fft, hop)
    freqs = np.fft.rfftfreq(n_fft, 1 / SR)
    band = (freqs >= 60) & (freqs <= 2200)
    bass_band = (freqs >= 35) & (freqs < 200)
    peaks = (mag[:, 1:-1] > mag[:, :-2]) & (mag[:, 1:-1] >= mag[:, 2:])
    peaks = np.pad(peaks, ((0, 0), (1, 1)))
    floor = 0.02 * mag.max(axis=1, keepdims=True)
    mag = np.where(peaks & (mag > floor), np.sqrt(without_overtones(mag)), 0)
    with np.errstate(divide="ignore"):
        midi = 69 + 12 * np.log2(np.maximum(freqs, 1e-3) / 440)
    used = band | bass_band
    tuning_w = mag[:, used].sum(axis=0)
    dev = midi[used] - np.round(midi[used])
    tuning = float(np.angle(np.sum(tuning_w * np.exp(2j * np.pi * dev))) / (2 * np.pi)) if tuning_w.sum() else 0.0
    rel = midi - tuning
    pcs = np.mod(np.round(rel), 12).astype(int)
    closeness = np.clip(1 - 2 * np.abs(rel - np.round(rel)), 0, 1)
    chroma = np.zeros((len(mag), 12), dtype=np.float32)
    bass = np.zeros((len(mag), 12), dtype=np.float32)
    for pc in range(12):
        sel = band & (pcs == pc)
        chroma[:, pc] = mag[:, sel] @ closeness[sel]
        sel = bass_band & (pcs == pc)
        bass[:, pc] = mag[:, sel] @ closeness[sel]
    times = (np.arange(len(mag)) * hop + n_fft / 2) / SR
    return chroma, bass, times, tuning


def sync(features, times, edges, reduce=np.median):
    """Aggregate frame features between consecutive edge times."""
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (times >= a) & (times < b)
        out.append(reduce(features[sel], axis=0) if sel.any() else np.zeros(features.shape[1]))
    return np.array(out, dtype=np.float32)


def chord_templates():
    names, templates = [], []
    for quality, intervals in (("maj", (0, 4, 7)), ("min", (0, 3, 7))):
        for root in range(12):
            t = np.zeros(12)
            for k, i in enumerate(intervals):
                t[(root + i) % 12] = (1.0, 0.8, 0.9)[k]
            names.append((root, quality))
            templates.append(t / np.linalg.norm(t))
    return names, np.array(templates)


def decode_chords(beat_chroma, beat_bass, switch=0.12):
    names, templates = chord_templates()
    norm = beat_chroma / (np.linalg.norm(beat_chroma, axis=1, keepdims=True) + 1e-9)
    bass = beat_bass / (beat_bass.max(axis=1, keepdims=True) + 1e-9)
    roots = np.array([r for r, _ in names])
    emit = norm @ templates.T + 0.15 * bass[:, roots]
    flat = beat_chroma.sum(axis=1) < 1e-6
    emit = np.concatenate([emit, np.where(flat, 1.0, 0.25)[:, None]], axis=1)
    names = names + [None]
    n, k = emit.shape
    dp = emit[0].copy()
    back = np.zeros((n, k), dtype=int)
    for t in range(1, n):
        best = int(np.argmax(dp))
        stay = dp
        move = dp[best] - switch
        back[t] = np.where(stay >= move, np.arange(k), best)
        dp = np.maximum(stay, move) + emit[t]
    path = [int(np.argmax(dp))]
    for t in range(n - 1, 0, -1):
        path.append(back[t][path[-1]])
    path = path[::-1]
    return [names[i] for i in path], emit


def estimate_key(chroma_total, segments):
    """Key from the chroma profile and the chord timeline (time-weighted)."""
    from .compose import diatonic
    durations = {}
    for seg in segments:
        if seg["chord"]:
            chord = tuple(seg["chord"])
            durations[chord] = durations.get(chord, 0) + seg["end"] - seg["start"]
    total = max(1e-9, sum(durations.values()))
    voiced = [tuple(seg["chord"]) for seg in segments if seg["chord"]]
    ends = voiced[:1] + voiced[-1:]
    scores = []
    for mode, profile in (("major", MAJOR), ("minor", MINOR)):
        for key in range(12):
            corr = np.corrcoef(np.roll(profile, key), chroma_total)[0, 1] if chroma_total.any() else 0
            triads = diatonic(key, mode)
            fit = sum(d for c, d in durations.items() if c in triads) / total
            # A loop on one root says where home is, not whether it is major or minor.
            home = sum(d for c, d in durations.items() if c[0] == key) / total
            scores.append(((key, mode), 0.5 * corr + fit + 0.6 * home + 0.3 * sum(c[0] == key for c in ends)))
    scores.sort(key=lambda s: -s[1])
    (key, mode), best = scores[0]
    confidence = float(np.clip(0.5 + (best - scores[1][1]), 0.3, 0.95))
    return key, mode, confidence, [(PITCHES[k] + (" minor" if m == "minor" else " major"), round(float(v), 3)) for (k, m), v in scores[:3]]


def checkerboard_novelty(ssm, half=4):
    n = len(ssm)
    idx = np.arange(-half, half)
    sign = np.sign(idx + 0.5)
    kernel = np.outer(sign, sign) * np.exp(-0.5 * (np.add.outer(idx + 0.5, idx + 0.5) ** 2 + 0) / (half * half))
    padded = np.pad(ssm, half, mode="edge")
    novelty = np.array([np.sum(kernel * padded[i:i + 2 * half, i:i + 2 * half]) for i in range(n)])
    return np.maximum(novelty, 0)


def segment(bar_features, bar_energy, min_bars=4):
    n = len(bar_features)
    z = (bar_features - bar_features.mean(axis=0)) / (bar_features.std(axis=0) + 1e-6)
    unit = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)
    ssm = unit @ unit.T
    if n < 2 * min_bars:
        return [0, n], ssm
    novelty = checkerboard_novelty(ssm)
    energy_step = np.abs(np.diff(bar_energy, prepend=bar_energy[0]))
    inner = slice(min_bars, n - min_bars + 1)
    novelty = novelty / (novelty[inner].max() + 1e-9) + 0.5 * energy_step / (energy_step[inner].max() + 1e-9)
    threshold = novelty[inner].mean() + 0.5 * novelty[inner].std()
    candidates = [i for i in range(min_bars, n - min_bars + 1)
                  if novelty[i] >= threshold and novelty[i] == novelty[max(0, i - 2):i + 3].max()]
    candidates.sort(key=lambda i: -novelty[i])
    chosen = []
    for i in candidates:
        if all(abs(i - j) >= min_bars for j in chosen):
            chosen.append(i)
    return [0] + sorted(chosen) + [n], ssm


def label_sections(bounds, ssm, threshold=0.5):
    labels = []
    reps = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        best, best_sim = None, threshold
        for label, (ra, rb) in reps:
            length = min(b - a, rb - ra)
            sim = float(np.mean([ssm[a + k, ra + k] for k in range(length)]))
            if sim > best_sim:
                best, best_sim = label, sim
        if best is None:
            best = chr(ord("A") + len(reps)) if len(reps) < 26 else f"S{len(reps)}"
            reps.append((best, (a, b)))
        labels.append(best)
    return labels


def name_roles(sections):
    """Guess intro/verse/chorus/bridge/outro from repetition and energy (inferred)."""
    counts = {}
    for s in sections:
        counts[s["label"]] = counts.get(s["label"], 0) + 1
    by_label = {}
    for s in sections:
        by_label.setdefault(s["label"], []).append(s["energy"])
    repeated = [l for l, c in counts.items() if c > 1]
    chorus = max(repeated, key=lambda l: np.mean(by_label[l])) if repeated else None
    median = np.median([s["energy"] for s in sections])
    for i, s in enumerate(sections):
        if i == 0 and counts[s["label"]] == 1 and s["energy"] <= median and len(sections) > 2:
            role = "intro"
        elif i == len(sections) - 1 and counts[s["label"]] == 1 and s["energy"] <= median and len(sections) > 2:
            role = "outro"
        elif s["label"] == chorus:
            role = "chorus"
        elif counts[s["label"]] == 1 and 0 < i < len(sections) - 1 and repeated:
            role = "bridge"
        elif not repeated:
            role = "section"
        else:
            role = "verse"
        s["role"] = role


def silence_spans(y, sr, threshold_db=-50.0, min_seconds=0.5):
    frame = int(sr * 0.05)
    count = len(y) // frame
    if not count:
        return []
    rms = np.sqrt(np.mean(y[:count * frame].reshape(count, frame) ** 2, axis=1))
    silent = db(rms) < threshold_db
    spans, start = [], None
    for i, s in enumerate(np.append(silent, False)):
        if s and start is None:
            start = i
        elif not s and start is not None:
            if (i - start) * 0.05 >= min_seconds:
                spans.append({"start": round(start * 0.05, 2), "end": round(i * 0.05, 2)})
            start = None
    return spans


def level_windows(y, sr, seconds):
    size = int(sr * seconds)
    rows = []
    for start in range(0, len(y), size):
        piece = y[start:start + size]
        rms = float(np.sqrt(np.mean(piece ** 2)))
        rows.append({"start": round(start / sr, 3), "end": round((start + len(piece)) / sr, 3),
                     "rms_dbfs": round(float(db(rms)), 1) if rms > 0 else None,
                     "peak_dbfs": round(float(db(np.abs(piece).max())), 1) if piece.any() else None})
    return rows


def production(stereo, sr):
    mid = stereo.mean(axis=0)
    out = {}
    if stereo.shape[0] == 2:
        side = (stereo[0] - stereo[1]) / 2
        out["stereo_width"] = round(float(np.sqrt(np.mean(side ** 2)) / (np.sqrt(np.mean(mid ** 2)) + 1e-9)), 3)
        out["lr_correlation"] = round(float(np.corrcoef(stereo[0], stereo[1])[0, 1]) if stereo.std() else 1.0, 3)
    rms = np.sqrt(np.mean(mid ** 2))
    out["crest_db"] = round(float(db(np.abs(stereo).max()) - db(rms)), 1) if rms else None
    out["clipped_samples"] = int(np.sum(np.abs(stereo) >= 0.999))
    spec = np.zeros(4097)
    n_fft = 8192
    for start in range(0, max(1, len(mid) - n_fft), max(n_fft, len(mid) // 200)):
        piece = mid[start:start + n_fft]
        if len(piece) == n_fft:
            spec += np.abs(np.fft.rfft(piece * np.hanning(n_fft))) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    total = spec.sum() + 1e-12
    bands = {"sub <60 Hz": (0, 60), "low 60-250": (60, 250), "mid 250-2k": (250, 2000),
             "presence 2k-8k": (2000, 8000), "air >8k": (8000, sr / 2)}
    out["spectral_balance"] = {k: round(float(spec[(freqs >= a) & (freqs < b)].sum() / total), 3) for k, (a, b) in bands.items()}
    out["centroid_hz"] = round(float((spec * freqs).sum() / total), 0)
    return out


def kind_scores(beat_strength, tonal, pause_ratio, syllabic):
    """Rough content type from measured traits (inferred; the review confirms it)."""
    music = 0.45 * min(beat_strength / 0.35, 1) + 0.35 * min(tonal / 0.45, 1) + 0.2 * (1 - min(pause_ratio / 0.2, 1))
    speech = 0.5 * min(syllabic / 0.35, 1) + 0.3 * min(pause_ratio / 0.15, 1) + 0.2 * (1 - min(beat_strength / 0.35, 1))
    scores = {"music": music, "speech": speech, "ambience or effects": max(0.0, 1 - max(music, speech) - 0.2)}
    total = sum(scores.values()) or 1
    return {k: round(v / total, 2) for k, v in scores.items()}


def beat_grid(onset, frame_times, bpm, chroma, bass, chroma_times):
    """Beats, refined tempo and the beat-level chord timeline for one tempo hypothesis."""
    beats = steady_beats(onset, bpm, track_beats(onset, bpm))
    beat_times = frame_times[beats] if len(beats) else np.array([])
    refined = refine_tempo(beat_times)
    tempo = refined if refined and abs(refined - bpm) / bpm < 0.08 else bpm
    if len(beat_times) < 8:
        return dict(beats=beats, beat_times=beat_times, tempo=tempo)
    edges = np.append(beat_times, beat_times[-1] + 60 / tempo)
    beat_chroma = sync(chroma, chroma_times, edges)
    beat_chords, _ = decode_chords(beat_chroma, sync(bass, chroma_times, edges))
    segments = []
    for k, chord in enumerate(beat_chords):
        end = float(edges[k + 1])
        if segments and segments[-1]["chord"] == chord:
            segments[-1]["end"] = round(end, 3)
        else:
            segments.append({"start": round(float(edges[k]), 3), "end": round(end, 3), "chord": chord})
    return dict(beats=beats, beat_times=beat_times, tempo=tempo, edges=edges, beat_chroma=beat_chroma,
                beat_chords=beat_chords, segments=segments)


def analyze(mono, stereo, stereo_sr, meter=4):
    """mono: float32 at SR. Returns the measured and inferred music description."""
    duration = len(mono) / SR
    mag = stft(mono, 2048, HOP)
    bank, centres = mel_bank(2048)
    mel = mag ** 2 @ bank.T
    mel_log = np.log1p(1000 * mel / (mel.max() + 1e-12))
    onset = onset_envelope(mel_log)
    frame_times = (np.arange(len(mag)) * HOP + 1024) / SR
    frame_rms = np.sqrt(np.mean(np.lib.stride_tricks.sliding_window_view(
        np.pad(mono, (0, max(0, 2048 - len(mono)))), 2048)[::HOP] ** 2, axis=1))

    result = {"duration": round(duration, 3)}
    bpm, beat_strength, alt = estimate_tempo(onset)
    chroma, bass, chroma_times, tuning = chroma_features(mono)
    result["tuning_cents"] = round(tuning * 100, 1)
    grid = beat_grid(onset, frame_times, bpm, chroma, bass, chroma_times) if bpm else dict(beats=np.array([], dtype=int), beat_times=np.array([]), tempo=None)
    octave = (harmonic_octave(grid["segments"], 60 / grid["tempo"], beat_strength, halfway_ratio(onset, grid["beats"]))
              if "segments" in grid else 1.0)
    if octave != 1.0:
        grid = beat_grid(onset, frame_times, grid["tempo"] * octave, chroma, bass, chroma_times)
        alt = (round(float(grid["tempo"] / octave), 1), 1.0)
    beats, beat_times, tempo = grid["beats"], grid["beat_times"], grid["tempo"]
    result["tempo"] = {"bpm": round(float(tempo), 1) if tempo else None,
                       "beat_strength": round(beat_strength, 3),
                       "alternative_bpm": alt[0] if alt else None,
                       "alternative_ratio": round(alt[1], 2) if alt else None,
                       "octave_from_chords": octave != 1.0}

    # Content traits
    loud = frame_rms[frame_rms > 0]
    pause_ratio = float(np.mean(db(frame_rms) < (np.median(db(loud)) - 25))) if len(loud) else 1.0
    env = db(frame_rms)
    env = env - env.mean()
    spectrum = np.abs(np.fft.rfft(env * np.hanning(len(env)))) ** 2 if len(env) > 16 else np.zeros(2)
    mod_freqs = np.fft.rfftfreq(len(env), 1 / FPS) if len(env) > 16 else np.zeros(2)
    syllabic = float(spectrum[(mod_freqs >= 3) & (mod_freqs <= 7)].sum() / (spectrum[(mod_freqs >= 0.5) & (mod_freqs <= 20)].sum() + 1e-9))
    chroma_norm = chroma / (chroma.sum(axis=1, keepdims=True) + 1e-9)
    tonal = float(np.mean(np.sort(chroma_norm, axis=1)[:, -3:].sum(axis=1))) - 0.25
    result["traits"] = {"pause_ratio": round(pause_ratio, 3), "syllabic_modulation": round(syllabic, 3),
                        "tonal_focus": round(tonal, 3)}
    result["kind"] = kind_scores(beat_strength, tonal, pause_ratio, syllabic)
    result["production"] = production(stereo, stereo_sr)

    if len(beat_times) < 8:
        result["beats"], result["bars"], result["sections"], result["chords"] = [], [], [], []
        result["key"] = None
        return result

    edges, beat_chroma, beat_chords, segments = grid["edges"], grid["beat_chroma"], grid["beat_chords"], grid["segments"]
    low_onset = mel_log[:, centres < 150].sum(axis=1)
    low_onset = np.maximum(0, np.diff(low_onset, prepend=low_onset[0]))
    change = np.array([1.0] + [float(a != b) for a, b in zip(beat_chords[:-1], beat_chords[1:])])
    phase_scores = [float(np.mean(low_onset[beats[p::meter]]) / (low_onset[beats].mean() + 1e-9) + np.mean(change[p::meter]))
                    for p in range(meter)]
    entries = layer_entries(mel_log, beats)
    phase_scores = [v + ENTRY_WEIGHT * float(entries[p::meter].sum()) / (float(entries.sum()) + 1e-9)
                    for p, v in enumerate(phase_scores)]
    phase = int(np.argmax(phase_scores))
    downbeats = list(range(phase, len(beat_times), meter))
    result["beats"] = [round(float(t), 3) for t in beat_times]
    result["chords"] = segments
    result["meter"] = meter
    result["downbeat_phase"] = phase

    # Bars: each starts at a downbeat; a pickup before the first downbeat is its own bar.
    bar_starts = ([0] if phase else []) + downbeats
    bars = []
    for i, b in enumerate(bar_starts):
        end = bar_starts[i + 1] if i + 1 < len(bar_starts) else len(beat_times)
        votes = {}
        for k in range(b, end):
            votes[beat_chords[k]] = votes.get(beat_chords[k], 0) + (1.2 if k == b else 1)
        chord = max(votes, key=votes.get)
        start_t = float(beat_times[b])
        end_t = float(beat_times[end]) if end < len(beat_times) else float(edges[-1])
        bars.append({"start": round(start_t, 3), "end": round(end_t, 3), "beats": end - b, "chord": chord})
    bar_edges = [b["start"] for b in bars] + [bars[-1]["end"]]

    # Key
    total = (beat_chroma * np.diff(edges)[:, None]).sum(axis=0)
    key, mode, key_conf, ranking = estimate_key(total, segments)
    result["key"] = {"tonic": PITCHES[key], "mode": mode, "confidence": round(key_conf, 2), "ranking": ranking}

    # Sections
    mfcc = np.real(np.fft.fft(mel_log, axis=1))[:, 1:14]
    bar_chroma = sync(chroma_norm, chroma_times, np.array(bar_edges), np.mean)
    bar_timbre = sync(mfcc, frame_times, np.array(bar_edges), np.mean)
    bar_rms = sync(frame_rms[:, None], frame_times, np.array(bar_edges), np.mean)[:, 0]
    bar_energy = db(bar_rms)
    bar_density = sync(onset[:, None], frame_times, np.array(bar_edges), np.mean)[:, 0]
    features = np.concatenate([bar_chroma * 1.0, bar_timbre * 0.6, bar_energy[:, None], bar_density[:, None]], axis=1)
    bounds, ssm = segment(features, bar_energy)
    labels = label_sections(bounds, ssm)
    lo, hi = float(bar_energy.min()), float(bar_energy.max())
    spread = hi - lo
    dens_lo, dens_hi = float(bar_density.min()), float(bar_density.max())
    sections = []
    for (a, b), label in zip(zip(bounds[:-1], bounds[1:]), labels):
        level = float(np.mean(bar_energy[a:b]))
        dens = float(np.mean(bar_density[a:b]))
        e_level = (level - lo) / spread if spread > 2 else 0.5
        e_dens = (dens - dens_lo) / (dens_hi - dens_lo + 1e-9)
        energy = 0.2 + 0.75 * (0.6 * e_level + 0.4 * e_dens)
        sections.append({
            "start": bars[a]["start"], "end": bars[b - 1]["end"], "first_bar": a, "bars": b - a,
            "label": label, "energy": round(float(energy), 2), "level_dbfs": round(level, 1),
            "chords": [b_["chord"] for b_ in bars[a:b]],
        })
    name_roles(sections)
    result["bars"] = bars
    result["sections"] = sections
    return result
