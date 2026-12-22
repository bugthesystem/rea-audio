"""Replay: play a track back from what was measured, as close to the original as the measurements allow,
and score how close it came. A high score means the analysis landed; the lowest part says what to fix.

Measured per 16th step on the beat grid: kick, clap and hat hits; the bass note; the mid-range notes.
Measured per bar: level in four bands. Measured once: the long-term spectrum (a match EQ).
No audio is copied: every sound is synthesized, then shaped by those numbers."""

import json
from pathlib import Path

import numpy as np

from . import analyze, compose, media, synth

A_SR = analyze.SR
HOP = 128
DRUM_BANDS = {"kick": (35, 120), "clap": (1500, 5000), "hat": (7000, 11000)}
LEVEL_BANDS = ((20, 120), (120, 500), (500, 4000), (4000, 20000))
FPS = A_SR / HOP


def step_times(beats, steps_per_beat=4):
    """16th-note times between measured beats (the last beat's spacing is reused at the end)."""
    beats = np.asarray(beats, dtype=float)
    edges = np.append(beats, beats[-1] + (beats[-1] - beats[-2]))
    return np.concatenate([np.linspace(a, b, steps_per_beat, endpoint=False) for a, b in zip(edges[:-1], edges[1:])])


def band_onsets(y, bands=DRUM_BANDS):
    """Onset strength per band: rise of log band energy, frames at HOP."""
    mag = analyze.stft(y, 512, HOP)
    freqs = np.fft.rfftfreq(512, 1 / A_SR)
    out = {}
    for name, (lo, hi) in bands.items():
        energy = np.log1p(100 * mag[:, (freqs >= lo) & (freqs < hi)].sum(axis=1))
        out[name] = np.concatenate([[0], np.maximum(0, np.diff(energy))])
    return out


def _at(curve, times, before=0.02, after=0.05):
    """Largest value of a frame curve from `before` ahead of each time to `after` past it
    (low bands register late: the window that resolves them is long)."""
    lo, hi = int(before * FPS), int(after * FPS)
    idx = np.clip((np.asarray(times) * FPS).astype(int), 0, len(curve) - 1)
    return np.array([curve[max(0, i - lo):i + hi + 1].max() for i in idx])


def _unit(x):
    return np.clip(x / (np.quantile(x, 0.95) + 1e-9), 0, 1.5)


def _hits(strength):
    """Hit or not per step, with velocity, against the track's own scale for that band."""
    top = np.quantile(strength, 0.95) + 1e-9
    floor = np.quantile(strength, 0.5)
    vel = np.clip((strength - floor) / (top - floor), 0, 1)
    return vel > 0.15, 0.15 + 0.85 * vel


def _pitch_spectrum(y, times, n_fft=8192):
    """Magnitude spectra centered on each time (frames x bins)."""
    half = n_fft // 2
    padded = np.pad(y, (half, half))
    idx = (np.asarray(times) * A_SR).astype(int)
    window = np.hanning(n_fft).astype(np.float32)
    frames = np.stack([padded[i:i + n_fft] for i in idx]) * window
    return np.abs(np.fft.rfft(frames, axis=1)), np.fft.rfftfreq(n_fft, 1 / A_SR)


def _salience(mag, freqs, notes, harmonics=4):
    """Harmonic-sum pitch salience for MIDI notes (frames x notes)."""
    out = np.zeros((len(mag), len(notes)), dtype=np.float32)
    for j, n in enumerate(notes):
        f0 = 440 * 2 ** ((n - 69) / 12)
        for h in range(1, harmonics + 1):
            k = int(round(f0 * h * len(freqs) * 2 / A_SR))
            if k < len(freqs) - 1:
                out[:, j] += mag[:, k - 1:k + 2].max(axis=1) / h
    return out


def step_strengths(y, steps):
    """Hit strength per step for kick, clap, hat and bass onsets."""
    onsets = band_onsets(y, {**DRUM_BANDS, "bass": (120, 250)})
    strength = {part: _at(onsets[part], steps, after=0.05 if part == "kick" else 0.02) for part in onsets}
    # A kick is a low thump and a click together; a bass note has the thump without the click.
    strength["kick"] = np.sqrt(_unit(strength["kick"]) * _unit(strength["clap"]))
    return strength


def _rolling(curve, beats):
    """True when bass onsets repeat at a 16th or an 8th (a rolling bass), not only with the beat."""
    period = float(np.median(np.diff(beats))) * FPS
    c = curve[:200000] - curve[:200000].mean()
    ac = np.correlate(c, c, "full")[len(c) - 1:]
    return max(ac[int(round(f * period))] for f in (0.25, 0.5)) / (ac[0] + 1e-9) > 0.08


def _average(y, times, seconds, lead=0.005):
    """Average of the audio starting at each time: what repeats (the drum) stays, the rest cancels."""
    n, pre = int(seconds * A_SR), int(lead * A_SR)
    segs = [y[int(t * A_SR) - pre:int(t * A_SR) - pre + n] for t in times]
    segs = [x for x in segs if len(x) == n]
    return np.mean(segs, axis=0) if segs else None


def _band(x, lo, hi):
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / A_SR)
    return np.fft.irfft(np.where((f >= lo) & (f < hi), spec, 0), len(x))


def _envelope(x, frame):
    k = int(frame * A_SR)
    return np.sqrt(np.convolve(x ** 2, np.ones(k) / k, mode="same"))[::k]


def _excess(y, times, offset, seconds, lead, lo, hi, frame):
    """Band envelope of the average at the hits minus the average `offset` later (no hit there):
    the drum's own envelope, with what plays underneath (bass, other hats) subtracted."""
    on = _average(y, times, seconds, lead)
    off = _average(y, [t + offset for t in times], seconds, lead)
    if on is None or off is None:
        return None, None, None
    power = _band(y, lo, hi) ** 2  # averaged as power: hits a few ms off the grid cancel as waveforms
    level = lambda at: _envelope(np.sqrt(_average(power, at, seconds, lead)), frame)
    env = np.maximum(level(times) - level([t + offset for t in times]), 0)
    return env, on, off


def _decay(env, frame):
    """Rate per second from the envelope's peak to where it falls to a quarter of it."""
    peak = int(env.argmax())
    after = env[peak:]
    quarter = int(np.argmax(after < 0.25 * env[peak])) or len(after)
    return np.log(4) / max(quarter * frame, frame), (peak + quarter) * frame


def fit_kit(y, steps, drums):
    """Kick tune, decay and length and hat decay and brightness, from the track's own hits."""
    kit = {}
    step = float(np.median(np.diff(steps)))
    strong = [steps[i] for i, v in drums.get("kick", []) if v > 0.7]
    if len(strong) >= 8:
        env, on, off = _excess(y, strong, 2 * step, 0.45, 0.005, 25, 160, 0.01)
        body = slice(int(0.03 * A_SR), int(0.3 * A_SR))
        f = np.fft.rfftfreq(16384, 1 / A_SR)
        spectrum = lambda x: np.abs(np.fft.rfft(_band(x, 25, 160)[body] * np.hanning(body.stop - body.start), 16384))
        diff = spectrum(on) - spectrum(off)
        band = (f >= 30) & (f <= 100)
        decay, end = _decay(env, 0.01)
        kit["kick"] = {"tune": round(float(f[band][diff[band].argmax()]), 1),
                       "decay": round(float(np.clip(decay, 2, 25)), 1),
                       "length": round(float(np.clip(end + 0.1, 0.2, 0.8)), 2)}
    strong = [steps[i] for i, v in drums.get("hat", []) if v > 0.6]
    if len(strong) >= 8:
        env, on, off = _excess(y, strong, step / 2, 0.1, 0.002, 5000, A_SR / 2, 0.002)
        decay, _ = _decay(env, 0.002)
        high = _band(on - off, 5000, A_SR / 2)
        spec = np.abs(np.fft.rfft(high)) ** 2
        f = np.fft.rfftfreq(len(high), 1 / A_SR)
        centroid = float((spec * f).sum() / (spec.sum() + 1e-12))
        kit["hat"] = {"decay": round(float(np.clip(decay, 10, 150)), 1),
                      "low": round(float(np.clip(centroid * 0.75, 3000, 9000)), 0)}
    return kit


def fit_voice(y, events, tuning=0.0, n_harmonics=12, n_fft=8192):
    """An instrument's sound from its notes: the median strength of each harmonic, read 30 ms into
    every note at the note's measured pitch, and how far a note falls by 250 ms (sustain).
    `events` are (time in seconds, MIDI note)."""
    if len(events) < 8:
        return None
    half = n_fft // 2
    padded = np.pad(y, (half, half))
    window = np.hanning(n_fft)
    rows, falls = [], []
    for t, note in events:
        f0 = 440 * 2 ** ((note - 69 + tuning) / 12)
        def harmonics_at(when):
            i = int(when * A_SR)
            frame = padded[i:i + n_fft]
            if len(frame) < n_fft:
                return None
            mag = np.abs(np.fft.rfft(frame * window))
            amps = []
            for k in range(1, n_harmonics + 1):
                b = int(round(f0 * k / (A_SR / n_fft)))
                amps.append(mag[max(0, b - 1):b + 2].max() if b + 2 < len(mag) else 0.0)
            return np.array(amps)
        early, late = harmonics_at(t + 0.03), harmonics_at(t + 0.25)
        if early is None or late is None or early.max() <= 0:
            continue
        rows.append(early / early.max())
        falls.append(late.sum() / (early.sum() + 1e-9))
    if len(rows) < 8:
        return None
    harmonics = np.median(rows, axis=0)
    return {"harmonics": tuple(round(float(h), 3) for h in harmonics / harmonics.max()),
            "sustain": round(float(np.clip(np.median(falls), 0.1, 1.0)), 2), "decay": 6.0}


def find_stems(out_dir, separate=False):
    """Paths of the package's drums, bass and other stems (from `decompose --stems`); with `separate`,
    run the separation first when they are missing. Returns {} when there are none."""
    out = Path(out_dir)
    found = {p.stem: p for p in (out / "stems").glob("**/*.wav")} if (out / "stems").exists() else {}
    if not {"drums", "bass", "other"} <= set(found) and separate:
        from . import acoustics, pipeline
        acoustics.stems(pipeline.load(out)["source"]["path"], out / "stems")
        return find_stems(out_dir)
    return {k: found[k] for k in ("drums", "bass", "other") if k in found}


def measure(y, beats, stems=None):
    """Per-16th drum hits, bass notes and mid-range notes from mono audio at the analysis rate.
    With `stems` (mono arrays for drums, bass and other), each part is measured on its own stem,
    free of the others' bleed."""
    stems = stems or {}
    drums_y, bass_y, other_y = stems.get("drums", y), stems.get("bass", y), stems.get("other", y)
    steps = step_times(beats)
    steps = steps[steps < len(y) / A_SR - 0.05]
    strength = step_strengths(drums_y, steps)
    strength["bass"] = step_strengths(bass_y, steps)["bass"]
    drums = {}
    for part in DRUM_BANDS:
        hit, vel = _hits(strength[part])
        drums[part] = [(int(i), round(float(vel[i]), 3)) for i in np.flatnonzero(hit)]
    # Bass: pitch per step from the low spectrum, sounding where the low band holds energy.
    mag, freqs = _pitch_spectrum(bass_y, steps + 0.02)
    bass_notes = np.arange(28, 56)
    sal = _salience(mag, freqs, bass_notes)
    low = mag[:, (freqs >= 40) & (freqs < 250)].sum(axis=1)
    # One bass note per beat: its pitch class from the tuning-corrected bass chroma, its octave from salience.
    _, bass_chroma, times, _ = analyze.chroma_features(bass_y)
    edges = [t for t in beats if t < len(y) / A_SR] + [len(y) / A_SR]
    beat_pc = analyze.sync(bass_chroma, times, edges).argmax(axis=1)
    beat_pitch = []
    for k, pc in enumerate(beat_pc):
        rows = sal[4 * k:4 * k + 4].sum(axis=0) if 4 * k < len(sal) else sal[-1]
        candidates = [j for j, n in enumerate(bass_notes) if n % 12 == pc]
        beat_pitch.append(int(bass_notes[max(candidates, key=lambda j: rows[j])]))
    pitch = np.repeat(beat_pitch, 4)[:len(sal)]
    pitch = np.pad(pitch, (0, len(sal) - len(pitch)), mode="edge")
    sounding = low > np.quantile(low, 0.25)
    rolling = _rolling(band_onsets(bass_y, {"bass": (120, 250)})["bass"], beats)
    starts = _hits(strength["bass"])[0] if rolling else np.zeros(len(steps), bool)
    bass = []  # (step, note, level, length in steps): a note starts on a bass onset or a pitch change
    for i in range(len(steps)):
        if sounding[i] and (starts[i] or i == 0 or pitch[i] != pitch[i - 1] or not sounding[i - 1]):
            bass.append([i, int(pitch[i]), float(np.clip(low[i] / np.quantile(low, 0.95), 0.3, 1)), 1])
        elif sounding[i] and bass:
            bass[-1][3] += 1
    bass = [tuple(b) for b in bass]
    # Mids: the strongest pitch classes 150 Hz - 2 kHz where the mid band has an onset.
    mid_notes = np.arange(48, 84)
    mag, freqs = _pitch_spectrum(other_y, steps + 0.02)
    msal = _salience(mag, freqs, mid_notes, harmonics=3)
    mid_on = _at(band_onsets(other_y, {"mid": (150, 2000)})["mid"], steps)
    hit, vel = _hits(mid_on)
    mids = []
    for i in np.flatnonzero(hit):
        s = msal[i]
        top = [int(mid_notes[j]) for j in np.argsort(s)[::-1][:3] if s[j] > 0.6 * s.max()]
        mids.append((int(i), sorted(top), float(vel[i])))
    _, _, _, tuning = analyze.chroma_features(y)
    voices = {"bass": fit_voice(bass_y, [(steps[i], n) for i, n, _, _ in bass], tuning),
              "stab": fit_voice(other_y, [(steps[i], max(p)) for i, p, _ in mids if p], tuning)}
    return dict(steps=steps.round(4).tolist(), drums=drums, bass=bass, mids=mids, bass_rolling=bool(rolling),
                kit=fit_kit(drums_y, steps, drums), voices={k: v for k, v in voices.items() if v},
                tuning=round(float(tuning), 3), from_stems=sorted(stems))


def notes_from(measured, chords):
    """Turn measurements into notes (seconds, rendered at tempo 60)."""
    steps = measured["steps"]
    step_len = float(np.median(np.diff(steps)))
    notes = []
    kit = measured.get("kit", {})
    for part, hits in measured["drums"].items():
        for i, v in hits:
            notes.append(dict(part=part, note=0, start=steps[i], length=0.25, velocity=v, params=kit.get(part, {})))
    voices = measured.get("voices", {})
    for i, n, v, k in measured["bass"]:
        notes.append(dict(part="bass", note=n, start=steps[i], length=step_len * (k - 0.05), velocity=0.6 + 0.4 * v,
                          params=voices.get("bass", {})))
    for i, pitches, v in measured["mids"]:
        for n in pitches:
            notes.append(dict(part="stab", note=n, start=steps[i], length=step_len * 1.8, velocity=0.4 + 0.5 * v,
                              params=voices.get("stab", {})))
    previous = None
    for seg in chords:
        if seg["chord"]:
            voicing = compose.voice(compose.chord_tones(tuple(seg["chord"]), 0, "major", False), previous)
            previous = voicing
            for n in voicing:
                notes.append(dict(part="pad", note=n, start=seg["start"], length=seg["end"] - seg["start"], velocity=0.35))
    return notes


def groove(measured, phase=0):
    """The drum pattern as one bar: per part and 16th position, how often a hit lands there and how hard.
    From `measure` output."""
    bars = max(1, len(measured["steps"]) // 16)
    out = {}
    for part, hits in measured["drums"].items():
        table = {}
        for i, v in hits:
            pos = ((i // 4 - phase) % 4) * 4 + i % 4
            table.setdefault(pos, []).append(v)
        out[part] = {pos: (round(len(h) / bars, 3), round(float(np.mean(h)), 3)) for pos, h in sorted(table.items())}
    return out


def source_groove(out_dir):
    """A decomposed track's groove, measured once and kept in groove.json beside it."""
    from . import package, pipeline
    out = Path(out_dir)
    cached = out / "groove.json"
    if cached.exists():
        return {part: {int(k): tuple(v) for k, v in table.items()} for part, table in json.loads(cached.read_text()).items()}
    breakdown = pipeline.load(out)
    music, _ = package.effective(breakdown)
    beats = music.get("beats") or []
    if len(beats) < 32:
        return None
    mono = media.decode(breakdown["source"]["path"], A_SR, 1)[0]
    drums = find_stems(out).get("drums")
    stems = {"drums": np.pad(media.decode(drums, A_SR, 1)[0], (0, len(mono)))[:len(mono)]} if drums else None
    result = groove(measure(mono, beats, stems), music.get("downbeat_phase", 0))
    cached.write_text(json.dumps(result, indent=1))
    return result


def hat_pattern(grooves, keep=0.3):
    """The sources' hat feel as one bar: off-beat 16ths only (on the beat the kick bleeds into every
    band, so those readings are not the hat's), velocity from how often the sources hit each one.
    Off-beat positions the sources hit at least `keep` of the time play; the most-hit one at 0.7."""
    rows = {pos: float(np.mean([g.get("hat", {}).get(pos, (0.0,))[0] for g in grooves])) for pos in range(16) if pos % 4}
    top = max(rows.values()) if rows else 0
    return {pos: round(0.7 * p / top, 3) for pos, p in rows.items() if top and p >= keep}


# Shaping by measured levels ----------------------------------------------------

def _ltas(mono, n=8192):
    frames = np.lib.stride_tricks.sliding_window_view(mono, n)[::n // 2]
    return (np.abs(np.fft.rfft(frames * np.hanning(n), axis=1)) ** 2).mean(axis=0), np.fft.rfftfreq(n, 1 / synth.SR)


def match_eq(audio, reference, limit_db=18.0):
    """Shape `audio` so its long-term spectrum follows `reference`, smoothed to a third of an octave."""
    p_a, freqs = _ltas(audio.mean(axis=0))
    p_r, _ = _ltas(reference.mean(axis=0))
    gain_db = 10 * np.log10((p_r + 1e-12) / (p_a + 1e-12))
    centres = 20 * 2 ** (np.arange(0, 30) / 3)
    smooth = np.array([np.median(gain_db[(freqs >= c / 2 ** (1 / 6)) & (freqs < c * 2 ** (1 / 6))])
                       if np.any((freqs >= c / 2 ** (1 / 6)) & (freqs < c * 2 ** (1 / 6))) else 0.0 for c in centres])
    smooth = np.clip(smooth - np.median(smooth), -limit_db, limit_db)
    out = []
    for ch in audio:
        spec = np.fft.rfft(ch)
        f = np.fft.rfftfreq(len(ch), 1 / synth.SR)
        g = np.interp(np.log2(np.maximum(f, 20)), np.log2(centres), smooth)
        out.append(np.fft.irfft(spec * 10 ** (g / 20), len(ch)))
    return np.array(out, dtype=np.float32)


def _split(ch):
    spec = np.fft.rfft(ch)
    f = np.fft.rfftfreq(len(ch), 1 / synth.SR)
    return [np.fft.irfft(np.where((f >= lo) & (f < hi), spec, 0), len(ch)) for lo, hi in LEVEL_BANDS]


def match_levels(audio, reference, edges, limit_db=12.0):
    """Follow the reference's level per bar in four bands (gains interpolated between bar centres)."""
    n = audio.shape[1]
    edges = [int(e * synth.SR) for e in edges if e * synth.SR < n] + [n]
    centres = np.array([(a + b) / 2 for a, b in zip(edges[:-1], edges[1:])])
    ref_bands = [_split(ch) for ch in reference]
    out = np.zeros_like(audio)
    for c, ch in enumerate(audio):
        for k, band in enumerate(_split(ch)):
            ref = ref_bands[c][k]
            rms = lambda x: np.array([np.sqrt(np.mean(x[a:b] ** 2) + 1e-12) for a, b in zip(edges[:-1], edges[1:])])
            gain_db = np.clip(20 * np.log10(rms(ref) / rms(band)), -limit_db - 30, limit_db)
            out[c] += band * 10 ** (np.interp(np.arange(n), centres, gain_db) / 20)
    return out


# Scoring --------------------------------------------------------------------------

def hit_spectrum(y, times, offset, seconds, lo, hi):
    """Log spectrum, in third-octave bands from lo to hi, of the average at hit times minus the average
    `offset` later: the drum's own sound with what plays under it subtracted."""
    on = _average(y, times, seconds, 0.002)
    off = _average(y, [t + offset for t in times], seconds, 0.002)
    if on is None or off is None:
        return None
    power = lambda x: np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    diff = np.maximum(power(on) - power(off), 0.1 * power(on))  # as in drumlab.reference: no false holes
    f = np.fft.rfftfreq(len(on), 1 / A_SR)
    edges = lo * 2 ** (np.arange(0, np.log2(hi / lo) * 3 + 1) / 3)
    bands = np.log10(np.array([diff[(f >= a) & (f < b)].sum() for a, b in zip(edges[:-1], edges[1:])]) + 1e-12)
    return np.maximum(bands, bands.max() - 6)  # floor at -60 dB: an empty band is quiet, not -inf


def kit_score(original, replayed, measured):
    """How alike the kick and the hat sound: correlation of their hit spectra, original vs replay."""
    steps = measured["steps"]
    step = float(np.median(np.diff(steps)))
    out = {}
    for part, offset, seconds, lo, hi in (("kick", 2 * step, 0.3, 30, 8000), ("hat", step / 2, 0.08, 2000, 11000)):
        times = [steps[i] for i, v in measured["drums"].get(part, []) if v > 0.6]
        if len(times) < 8:
            continue
        a, b = hit_spectrum(original, times, offset, seconds, lo, hi), hit_spectrum(replayed, times, offset, seconds, lo, hi)
        if a is not None and b is not None and a.std() and b.std():
            out[part] = float(np.corrcoef(a, b)[0, 1])
    return out

def score(original, replayed, beats, stems=None):
    """How close the replay is, 0-100 per aspect, from mono audio at the analysis rate. With `stems`
    ({"drums": (original, replay), "bass": (original, replay)}), drums are compared drums stem to drums
    stem and bass to bass, so a part is judged on itself, not on what bleeds into its band in the mix."""
    n = min(len(original), len(replayed))
    a, b = original[:n], replayed[:n]
    stems = {k: (x[:n], y[:n]) for k, (x, y) in (stems or {}).items()}
    corr = lambda x, y: float(np.corrcoef(x, y)[0, 1]) if x.std() and y.std() else 0.0
    steps = step_times(beats)
    steps = steps[steps < n / A_SR - 0.1]
    da, db = stems.get("drums", (a, b))
    sa_, sb_ = step_strengths(da, steps), step_strengths(db, steps)
    rhythm = {k: corr(sa_[k], sb_[k]) for k in DRUM_BANDS}
    ca, _, times, _ = analyze.chroma_features(a)
    cb, _, _, _ = analyze.chroma_features(b)
    _, ba, _, _ = analyze.chroma_features(stems.get("bass", (a, b))[0])
    _, bb, _, _ = analyze.chroma_features(stems.get("bass", (a, b))[1])
    edges = [t for t in beats if t < n / A_SR]
    def cosine(x_, y_):
        sx, sy = analyze.sync(x_, times, edges), analyze.sync(y_, times, edges)
        return [float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))) for x, y in zip(sx, sy) if np.linalg.norm(x) and np.linalg.norm(y)]
    cos = cosine(ca, cb)
    bass_cos = cosine(ba, bb)
    bars = edges[::4]
    mel, _ = analyze.mel_bank(2048)
    la = np.log1p(analyze.stft(a, 2048, 512) @ mel.T)
    lb = np.log1p(analyze.stft(b, 2048, 512) @ mel.T)
    fr = [int(t * A_SR / 512) for t in bars] + [len(la)]
    ma = np.array([la[x:y].mean(axis=0) for x, y in zip(fr[:-1], fr[1:]) if y > x])
    mb = np.array([lb[x:y].mean(axis=0) for x, y in zip(fr[:-1], fr[1:]) if y > x])
    timbre = float(np.mean([corr(x - x.mean(), y - y.mean()) for x, y in zip(ma, mb)]))
    samples = [int(t * A_SR) for t in bars] + [n]
    loud = lambda x: np.array([10 * np.log10(np.mean(x[p:q] ** 2) + 1e-12) for p, q in zip(samples[:-1], samples[1:]) if q > p])
    level = corr(loud(a), loud(b))  # loudness per bar, in dB
    parts = {"kick": rhythm["kick"], "clap": rhythm["clap"], "hat": rhythm["hat"], "bass": float(np.mean(bass_cos)) if bass_cos else 0.0,
             "harmony": float(np.mean(cos)) if cos else 0.0, "timbre": timbre, "level": level}
    parts = {k: round(100 * max(0.0, v), 1) for k, v in parts.items()}
    parts["overall"] = round(float(np.mean(list(parts.values()))), 1)
    return parts


def replay(out_dir, mp3=False, stems=False, log=print):
    """Replay a decomposed track from measurements; writes replay.wav, overlay.wav, replay.json."""
    from . import package, pipeline, vary
    out = Path(out_dir)
    breakdown = pipeline.load(out)
    music, _ = package.effective(breakdown)
    beats = music.get("beats") or []
    if len(beats) < 8:
        raise media.AnalysisError("no beat grid in this breakdown, so there is nothing to replay")
    source = breakdown["source"]["path"]
    mono = media.decode(source, A_SR, 1)[0]
    paths = find_stems(out, separate=stems)
    stem_audio = {k: media.decode(p, A_SR, 1)[0][:len(mono)] for k, p in paths.items()}
    stem_audio = {k: np.pad(v, (0, len(mono) - len(v))) for k, v in stem_audio.items()}
    measured = measure(mono, beats, stem_audio)
    notes = notes_from(measured, music.get("chords", []))
    duration = breakdown["source"]["duration"]
    with synth.tuned(measured["tuning"]):
        audio = compose.render(notes, 60.0, "techno", seed=1, total_beats=duration)[:, :int(duration * synth.SR)]
    original = media.decode(source, synth.SR, 2)
    if original.shape[0] == 1:
        original = np.repeat(original, 2, axis=0)
    n = min(original.shape[1], audio.shape[1])
    original, audio = original[:, :n], audio[:, :n]
    phase = music.get("downbeat_phase", 0)
    bar_edges = [0.0] + list(beats[phase::4])
    shaped = match_levels(match_eq(audio, original), original, bar_edges)
    shaped = synth.master(shaped, drive=1.0, clip_top=0.0005)
    shaped, _ = vary.loudness_match(shaped)
    original_m, _ = vary.loudness_match(original)
    synth.write_wav(out / "replay.wav", shaped)
    synth.write_wav(out / "overlay.wav", synth.master(original_m * 0.55 + shaped * 0.55, drive=1.0))
    down = lambda x: media.decode(out / x, A_SR, 1)[0]
    replayed = down("replay.wav")
    stem_pairs = None
    if stem_audio:  # judge the replay stem against stem: separate it the same way as the original
        from . import acoustics
        acoustics.stems(out / "replay.wav", out / "replay_stems")
        mine = {p.stem: p for p in (out / "replay_stems").glob("**/*.wav")}
        stem_pairs = {k: (stem_audio[k], np.pad(media.decode(mine[k], A_SR, 1)[0], (0, len(mono)))[:len(mono)])
                      for k in ("drums", "bass") if k in stem_audio and k in mine}
    result = score(mono, replayed, beats, stem_pairs)
    if stem_pairs:
        result["scored_on"] = "stems"
    drums_pair = (stem_pairs or {}).get("drums", (mono, replayed))
    for part, value in kit_score(*drums_pair, measured).items():
        result[f"{part} sound"] = round(100 * max(0.0, value), 1)
    steps = measured["steps"]
    events = {"bass": [(steps[i], n) for i, n, _, _ in measured["bass"]],
              "stab": [(steps[i], max(p)) for i, p, _ in measured["mids"] if p]}
    for part, fitted in measured.get("voices", {}).items():
        again = fit_voice(replayed, events[part], measured["tuning"])
        if again:
            a_, b_ = np.log10(np.array(fitted["harmonics"]) + 1e-3), np.log10(np.array(again["harmonics"]) + 1e-3)
            result[f"{part} sound"] = round(100 * max(0.0, float(np.corrcoef(a_, b_)[0, 1])), 1)
    (out / "replay.json").write_text(json.dumps(dict(score=result, measured=measured), indent=1))
    files = ["replay.wav", "overlay.wav"]
    if mp3:
        import subprocess
        for name in list(files):
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(out / name), "-b:a", "256k",
                            str(out / name.replace(".wav", ".mp3"))], check=True)
            files.append(name.replace(".wav", ".mp3"))
    log("replay score " + " · ".join(f"{k} {v}" for k, v in result.items()))
    return [out / f for f in files], result
