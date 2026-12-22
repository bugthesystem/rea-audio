"""Instruments, effects and a mixer, all synthesized in code.

No samples or soundfonts are used, so everything rendered here is free of
third-party sample licences. Every voice returns a mono float32 array at SR.
"""

import contextlib
import numpy as np

SR = 44100


A4 = 440.0  # concert pitch; tuned() moves it to match a track that is not at 440


def midi_hz(note):
    return A4 * 2.0 ** ((note - 69) / 12.0)


@contextlib.contextmanager
def tuned(semitones):
    """Render everything inside at a tuning offset (e.g. -0.09 for a track 9 cents flat)."""
    global A4
    saved, A4 = A4, 440.0 * 2.0 ** (semitones / 12.0)
    try:
        yield
    finally:
        A4 = saved


def _time(seconds):
    return np.arange(int(seconds * SR), dtype=np.float32) / SR


def envelope(n, attack, decay, sustain, release, hold):
    """ADSR over n samples; `hold` is how long the note is held, in seconds."""
    t = np.arange(n, dtype=np.float32) / SR
    env = np.full(n, sustain, dtype=np.float32)
    if attack > 0:
        env = np.where(t < attack, t / attack, env)
    in_decay = (t >= attack) & (t < attack + decay)
    if decay > 0:
        env = np.where(in_decay, 1 - (1 - sustain) * (t - attack) / decay, env)
    level_at_release = env[min(int(hold * SR), n - 1)] if n else 0
    after = t >= hold
    tail = np.exp(-np.maximum(t - hold, 0) / max(release, 1e-3) * 5)
    env = np.where(after, level_at_release * tail, env)
    return env


def additive(freq, seconds, harmonics, rolloff, detune=0.0, phase_seed=0):
    """Band-limited tone: harmonic k has amplitude harmonics(k) * rolloff**k."""
    t = _time(seconds)
    out = np.zeros_like(t)
    rng = np.random.default_rng(phase_seed)
    for cents in ((0.0,) if not detune else (-detune, 0.0, detune)):
        f = freq * 2 ** (cents / 1200)
        top = int(min(40, (SR / 2 - 200) // max(f, 1)))
        phase = rng.uniform(0, 2 * np.pi)
        for k in range(1, top + 1):
            amp = harmonics(k) * rolloff ** (k - 1)
            if amp > 1e-4:
                out += amp * np.sin(2 * np.pi * f * k * t + phase * k)
    return out / max(np.abs(out).max(), 1e-9)


def saw(k):
    return 1.0 / k


def square(k):
    return 1.0 / k if k % 2 else 0.0


def sine(k):
    return 1.0 if k == 1 else 0.0


def noise(seconds, seed):
    return np.random.default_rng(seed).uniform(-1, 1, int(seconds * SR)).astype(np.float32)


def spectral_filter(signal, low=None, high=None):
    """Zero-phase brick-ish band filter with soft edges (FFT); for static filtering."""
    if not len(signal):
        return signal
    spectrum = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(len(signal), 1 / SR)
    gain = np.ones_like(freqs)
    if high:
        gain *= 1 / (1 + (freqs / high) ** 4)
    if low:
        gain *= 1 / (1 + (low / np.maximum(freqs, 1e-3)) ** 4)
    return np.fft.irfft(spectrum * gain, len(signal)).astype(np.float32)


# Drums -----------------------------------------------------------------------

# Third-octave bands, 25 Hz - 20 kHz: the shared grid for drum fingerprints and fitted drum EQ.
BANDS = 25 * 2 ** (np.arange(0, 30) / 3)


def band_eq(signal, gains):
    """Shape `signal` by a gain in dB per band of BANDS, interpolated smoothly across frequency."""
    if gains is None or len(gains) == 0:
        return signal
    spec = np.fft.rfft(signal)
    f = np.fft.rfftfreq(len(signal), 1 / SR)
    centres = BANDS[:len(gains)] * 2 ** (1 / 6)
    curve = np.interp(np.log2(np.maximum(f, 1)), np.log2(centres), np.asarray(gains, float))
    return np.fft.irfft(spec * 10 ** (curve / 20), len(signal))


def compress(signal, threshold_db=-18.0, ratio=4.0, attack=0.002, release=0.08, block=0.001, lookahead=0.003):
    """Feed-forward compressor: above `threshold_db` (relative to the signal's peak) the level rises only
    1/`ratio` as fast. The envelope is followed per millisecond block, with the given attack and release,
    and looks `lookahead` seconds ahead so the gain is already down when a transient arrives."""
    x = np.atleast_2d(signal)
    n = int(block * SR)
    level = np.abs(x).max(axis=0)
    blocks = len(level) // n + 1
    peak = np.pad(level, (0, blocks * n - len(level))).reshape(blocks, n).max(axis=1)
    top = peak.max() or 1.0
    db = 20 * np.log10(np.maximum(peak / top, 1e-6))
    a, r = np.exp(-block / attack), np.exp(-block / release)
    env, out = -120.0, np.empty(blocks)
    for i, v in enumerate(db):
        env = v + (env - v) * (a if v > env else r)
        out[i] = env
    gain_db = np.minimum(0.0, (threshold_db - out) * (1 - 1 / ratio))
    ahead = int(round(lookahead / block))
    if ahead:
        gain_db = np.minimum(gain_db, np.concatenate([gain_db[ahead:], np.zeros(ahead)]))
    gain = np.repeat(10 ** (gain_db / 20), n)[:x.shape[1]]
    y = x * gain
    return y[0] if np.ndim(signal) == 1 else y


def kick(velocity, seed, punch=1.0, length=0.45, tune=48.0, drive=1.0, decay=5.0, click=0.35,
         sweep=45.0, hold=0.06, click_tone=5000.0, click_decay=300.0, eq=None):
    """A 909-style kick: a sine that drops fast from ~200 Hz to `tune`, a held body, a filtered click.
    Most of its energy lands below 60 Hz, where a club kick lives; `drive` saturates the body.
    `sweep` is how fast the pitch falls, `hold` how long the body stays full, `click_tone` where the
    click sits; `eq` (dB per third-octave band) is the shape fitted to a reference kick."""
    t = _time(length)
    pitch = tune + 150 * punch * np.exp(-t * sweep) + 30 * np.exp(-t * 9)
    phase = 2 * np.pi * np.cumsum(pitch) / SR
    body = np.sin(phase) * np.minimum(1.0, np.exp(-(t - hold) * decay))
    if drive > 1:
        body = np.tanh(body * drive) / np.tanh(drive)
    click = spectral_filter(noise(length, seed), low=click_tone * 0.3, high=min(click_tone * 1.8, 18000)) \
        * np.exp(-t * click_decay) * click
    fade = np.clip((length - t) / 0.02, 0, 1)
    return band_eq((body + click) * fade, eq) * velocity


def snare(velocity, seed, tone=180.0, length=0.3):
    t = _time(length)
    rattle = spectral_filter(noise(length, seed), low=1500, high=9000) * np.exp(-t * 16)
    body = np.sin(2 * np.pi * tone * t) * np.exp(-t * 25) * 0.6
    return (rattle * 1.4 + body) * velocity


def clap(velocity, seed, length=0.3, low=900.0, high=6000.0, bursts=3, spacing=0.011, snap=60.0,
         tail=12.0, tail_level=0.5, predelay=0.0, eq=None):
    """Hands clapping a few milliseconds apart (`bursts`, `spacing`), each a snap of band-passed noise,
    then a room tail that arrives `predelay` seconds later; `eq` is the shape fitted to a reference clap."""
    t = _time(length)
    burst = spectral_filter(noise(length, seed), low=low, high=high)
    env = np.zeros_like(t)
    for k in range(int(bursts)):
        offset = k * spacing
        env = np.maximum(env, np.where(t >= offset, np.exp(-(t - offset) * snap), 0))
    env = np.maximum(env, np.where(t >= predelay, np.exp(-(t - predelay) * tail), 0) * tail_level)
    return band_eq(burst * env * 1.6, eq) * velocity


HAT_RATIOS = (205.3, 304.4, 369.6, 522.7, 540.0, 800.0)  # the six square oscillators of the 808 cymbal


def hat(velocity, seed, open_=False, decay=None, low=6500.0, high=14000.0, metal=1.0, hiss=0.4, eq=None):
    """Metallic hat: six detuned squares (the 808 recipe) plus noise, band-passed high.
    `decay` is the envelope rate per second; `low` and `high` the band; `metal` and `hiss` the mix of
    squares and noise; `eq` the shape fitted to a reference hat."""
    decay = decay or (8 if open_ else 55)
    length = min(0.6, max(0.06, 5.0 / decay))
    t = _time(length)
    squares = sum(np.sign(np.sin(2 * np.pi * f * 1.7 * t + k)) for k, f in enumerate(HAT_RATIOS))
    sound = spectral_filter(metal * squares / 6 + hiss * noise(length, seed), low=low, high=min(high, 20000))
    return band_eq(sound * np.exp(-t * decay) * 1.1, eq) * velocity


# Pitched voices -------------------------------------------------------------

def bass(note, seconds, velocity, seed, bright=0.55, sub=0.7):
    """Saw plus a sine sub; `sub` 0 leaves the lowest octave to the kick (techno)."""
    wave = additive(midi_hz(note), seconds + 0.08, saw, bright, phase_seed=seed)
    sine = np.sin(2 * np.pi * midi_hz(note) * _time(seconds + 0.08))
    env = envelope(len(wave), 0.004, 0.15, 0.7, 0.06, seconds)
    return (wave * 0.6 + sine * sub) * env * velocity


def sub808(note, seconds, velocity, seed):
    t = _time(seconds + 0.15)
    f = midi_hz(note)
    glide = f * (1 + 1.5 * np.exp(-t * 40))
    tone = np.tanh(2.2 * np.sin(2 * np.pi * np.cumsum(glide) / SR)) * 0.8
    env = envelope(len(t), 0.002, 0.0, 1.0, 0.12, seconds) * np.exp(-t * 0.8)
    return tone * env * velocity


def pad(note, seconds, velocity, seed, bright=0.75):
    wave = additive(midi_hz(note), seconds + 1.2, saw, bright, detune=11, phase_seed=seed)
    env = envelope(len(wave), 0.45, 0.4, 0.8, 1.0, seconds)
    return wave * env * velocity * 0.5


def keys(note, seconds, velocity, seed):
    """FM electric piano: bell-like attack that softens."""
    t = _time(seconds + 0.8)
    f = midi_hz(note)
    index = 2.2 * np.exp(-t * 6) + 0.3
    tone = np.sin(2 * np.pi * f * t + index * np.sin(2 * np.pi * f * t))
    tine = np.sin(2 * np.pi * f * 7 * t) * np.exp(-t * 30) * 0.15
    env = envelope(len(t), 0.003, 1.2, 0.35, 0.4, seconds)
    return (tone + tine) * env * velocity * 0.6


def pluck(note, seconds, velocity, seed, damping=0.996, bright=1.0):
    """Karplus-Strong, one period at a time; `bright` 0..1 darkens the initial burst like a closing filter."""
    period = max(2, int(round(SR / midi_hz(note))))
    total = int((seconds + 0.6) * SR)
    rng = np.random.default_rng(seed)
    buf = rng.uniform(-1, 1, period).astype(np.float32)
    for _ in range(int((1 - bright) * 6)):
        buf = 0.5 * (buf + np.roll(buf, 1))
    chunks = []
    produced = 0
    while produced < total:
        chunks.append(buf)
        produced += period
        buf = damping * 0.5 * (buf + np.roll(buf, -1))
    out = np.concatenate(chunks)[:total]
    return out * velocity * 0.8


def lead(note, seconds, velocity, seed, bright=0.8):
    t = _time(seconds + 0.25)
    f = midi_hz(note)
    vibrato = 1 + 0.004 * np.sin(2 * np.pi * 5.5 * t) * np.clip(t * 3 - 0.6, 0, 1)
    phase = 2 * np.pi * np.cumsum(f * vibrato) / SR
    tone = sum(square(k) * bright ** (k - 1) * np.sin(k * phase) for k in range(1, 16) if f * k < SR / 2 - 200)
    env = envelope(len(t), 0.01, 0.2, 0.75, 0.18, seconds)
    return tone * env * velocity * 0.45


VOWEL_AH = ((800, 1.0), (1150, 0.6), (2900, 0.25))  # formants of a sung "ah"


def choir(note, seconds, velocity, seed):
    """A synthesized choir: three detuned saw voices shaped by the formants of "ah", with vibrato
    and a slow swell."""
    t = _time(seconds + 1.5)
    f = midi_hz(note)
    out = np.zeros_like(t)
    rng = np.random.default_rng(seed)
    for cents in (-9, 0, 8):
        vib = 1 + 0.004 * np.sin(2 * np.pi * (5.0 + rng.uniform(-0.4, 0.4)) * t + rng.uniform(0, 6))
        phase = 2 * np.pi * np.cumsum(f * 2 ** (cents / 1200) * vib) / SR
        for k in range(1, int(min(60, 7000 // f)) + 1):
            fk = f * k
            gain = sum(a * np.exp(-0.5 * (np.log2(fk / c) / 0.25) ** 2) for c, a in VOWEL_AH) / k ** 0.3
            out += gain * np.sin(k * phase + rng.uniform(0, 6))
    env = envelope(len(t), 0.7, 0.3, 0.9, 1.2, seconds)
    return out / (np.abs(out).max() + 1e-9) * env * velocity


def bell(note, seconds, velocity, seed):
    t = _time(seconds + 1.5)
    f = midi_hz(note)
    tone = np.sin(2 * np.pi * f * t + 1.4 * np.exp(-t * 2) * np.sin(2 * np.pi * f * 3.5 * t))
    return tone * np.exp(-t * 2.2) * velocity * 0.5


def stab(note, seconds, velocity, seed, bright=0.8):
    """Short saw chord tone for dub-techno stabs; `bright` 0..1 is the filter position."""
    wave = additive(midi_hz(note), seconds + 0.6, saw, 0.45 + 0.45 * bright, detune=7, phase_seed=seed)
    env = envelope(len(wave), 0.003, 0.12, 0.25, 0.25, seconds)
    return wave * env * velocity * 0.6


def acid(note, seconds, velocity, seed, cutoff=0.5, accent=False):
    """A squelchy 303-style line: saw through a resonant low-pass whose envelope snaps shut.
    `cutoff` 0..1 maps to about 180 Hz - 5.8 kHz; accents open it further and hit harder."""
    t = _time(seconds + 0.05)
    f = midi_hz(note)
    base = 180 * 2 ** (cutoff * 5)
    fc = base * (1 + (2.5 if accent else 1.2) * np.exp(-t / (0.09 if accent else 0.14)))
    out = np.zeros_like(t)
    for k in range(1, int(min(48, (SR / 2 - 200) // f)) + 1):
        x = k * f / fc
        gain = (1 / k) / np.sqrt(1 + x ** 8) * (1 + 3.0 * np.exp(-((x - 1) / 0.18) ** 2))
        out += gain * np.sin(2 * np.pi * f * k * t)
    env = envelope(len(t), 0.002, 0.1, 0.7, 0.03, seconds)
    out = np.tanh(out * (2.5 if accent else 1.6)) * env
    return out * velocity * (1.0 if accent else 0.75)


def boom(velocity, seed, length=1.8):
    """The drop hit: a distorted sine diving from 110 Hz to 38 Hz with a long tail, plus a dark thud."""
    t = _time(length)
    sweep = 38 + 72 * np.exp(-t * 9)
    body = np.tanh(3.0 * np.sin(2 * np.pi * np.cumsum(sweep) / SR) * np.exp(-t * 1.6)) / np.tanh(3.0)
    thud = spectral_filter(noise(length, seed), high=400) * np.exp(-t * 30) * 0.6
    return (body + thud) * np.clip((length - t) / 0.05, 0, 1) * velocity


def stutter(stereo, start, end, slice_seconds):
    """Beat repeat: the first `slice_seconds` after `start` played again and again until `end`."""
    n = int(slice_seconds * SR)
    if n < 64 or start + n > stereo.shape[1]:
        return stereo
    piece = stereo[:, start:start + n].copy()
    fade = np.minimum(1, np.minimum(np.arange(n), np.arange(n)[::-1]) / 64)
    piece *= fade
    for k, at in enumerate(range(start, min(end, stereo.shape[1]) - n + 1, n)):
        stereo[:, at:at + n] = piece * (0.75 + 0.25 * (k % 2))
    return stereo


def gap(stereo, start, end):
    """Silence from `start` to `end` with 5 ms edges: the breath before a drop."""
    edge = int(0.005 * SR)
    end = min(end, stereo.shape[1])
    if end <= start:
        return stereo
    env = np.ones(end - start)
    env[:edge] = np.linspace(1, 0, min(edge, len(env)))[:len(env[:edge])]
    env[edge:] = 0
    stereo[:, start:end] *= env
    return stereo


def riser(seconds, seed):
    """Noise that brightens and swells, with a rising tone, for the bars before a drop."""
    n = int(seconds * SR)
    raw = noise(seconds, seed)
    block = 4096
    out = np.zeros(n, dtype=np.float32)
    for start in range(0, n, block):
        progress = start / max(n, 1)
        out[start:start + block] = spectral_filter(raw[start:start + block], low=300, high=600 + 9000 * progress ** 2)
    t = _time(seconds)
    sweep = np.sin(2 * np.pi * np.cumsum(200 * 2 ** (3 * t / seconds)) / SR) * 0.25
    return (out + sweep) * (t / seconds) ** 2


def crash(velocity, seed):
    t = _time(2.5)
    wash = spectral_filter(noise(2.5, seed), low=3500)
    return wash * np.exp(-t * 1.6) * 0.8 * velocity


def rising_highpass(signal, start, end, top=900.0, n=2048):
    """A build: between sample `start` and `end` a high-pass cutoff rises from 20 Hz to `top`,
    draining the low end; at `end` (the drop) the full signal returns at once."""
    a0, b0 = max(0, start - n), min(len(signal), end + n)
    seg = np.pad(signal[a0:b0].astype(np.float64), (n, n))
    hop = n // 4
    window = np.hanning(n)
    freqs = np.fft.rfftfreq(n, 1 / SR)
    out = np.zeros_like(seg)
    norm = np.zeros_like(seg)
    for f0 in range(0, len(seg) - n, hop):
        t = a0 - n + f0 + n // 2  # frame centre, in samples of `signal`
        progress = np.clip((t - start) / max(end - start, 1), 0, 1)
        cutoff = 20 * (top / 20) ** (progress ** 2) if t < end else 1.0
        gain = 1 / (1 + (cutoff / np.maximum(freqs, 1)) ** 4)
        out[f0:f0 + n] += np.fft.irfft(np.fft.rfft(seg[f0:f0 + n] * window) * gain, n) * window
        norm[f0:f0 + n] += window ** 2
    filtered = (out / np.maximum(norm, 1e-6))[n:-n]
    result = signal.copy()
    lo, hi = start - a0, min(end, len(signal)) - a0
    result[start:start + (hi - lo)] = filtered[lo:hi]
    return result


def timbre(note, seconds, velocity, seed, harmonics=(1.0,), attack=0.005, sustain=0.6, decay=6.0):
    """A voice rebuilt from measurements: harmonic k+1 at amplitude harmonics[k], an attack, then a
    fall toward `sustain` at `decay` per second, and a short release."""
    f = midi_hz(note)
    t = _time(seconds + 0.08)
    phases = np.random.default_rng(seed).uniform(0, 2 * np.pi, len(harmonics))
    out = np.zeros_like(t)
    for k, (amp, ph) in enumerate(zip(harmonics, phases)):
        if amp > 0.003 and f * (k + 1) < SR / 2 - 500:
            out += amp * np.sin(2 * np.pi * f * (k + 1) * t + ph)
    env = np.minimum(t / max(attack, 1e-4), 1.0) * (sustain + (1 - sustain) * np.exp(-np.maximum(t - attack, 0) * decay))
    env *= np.clip((seconds + 0.08 - t) / 0.06, 0, 1)
    return (out / (np.abs(out).max() + 1e-9)) * env * velocity


VOICES = {
    "kick": kick, "snare": snare, "clap": clap, "hat": hat,
    "bass": bass, "sub808": sub808, "pad": pad, "keys": keys,
    "pluck": pluck, "lead": lead, "bell": bell, "stab": stab, "acid": acid, "timbre": timbre, "choir": choir,
}
DRUMS = {"kick", "snare", "clap", "hat", "open_hat", "crash", "boom"}
VOICES["crash"] = crash
VOICES["boom"] = boom


# Effects and mix -------------------------------------------------------------

def convolve(signal, ir, block=1 << 16):
    """Overlap-add FFT convolution."""
    n_fft = 1 << int(np.ceil(np.log2(block + len(ir) - 1)))
    ir_spec = np.fft.rfft(ir, n_fft)
    out = np.zeros(len(signal) + len(ir) - 1, dtype=np.float32)
    for start in range(0, len(signal), block):
        piece = signal[start:start + block]
        wet = np.fft.irfft(np.fft.rfft(piece, n_fft) * ir_spec, n_fft)
        end = min(start + n_fft, len(out))
        out[start:end] += wet[:end - start]
    return out


def reverb_ir(seconds, seed, damping=4000.0):
    """Stereo impulse response: decaying, darkening noise with a few early reflections."""
    t = _time(seconds)
    irs = []
    for channel in range(2):
        tail = noise(seconds, seed + channel) * np.exp(-t * 6.9 / seconds)
        tail = spectral_filter(tail, low=180, high=damping)
        for delay, gain in ((0.013, 0.5), (0.029, 0.35), (0.041, 0.25)):
            i = int((delay + channel * 0.004) * SR)
            if i < len(tail):
                tail[i] += gain
        irs.append(tail * 0.25)
    return irs


def place(buffer, sound, start_sample, gain=1.0):
    if start_sample >= len(buffer) or not len(sound):
        return
    end = min(len(buffer), start_sample + len(sound))
    buffer[start_sample:end] += sound[:end - start_sample] * gain


def pan(mono, position):
    """Constant-power pan: -1 left, 0 centre, 1 right."""
    angle = (position + 1) * np.pi / 4
    return np.stack([mono * np.cos(angle), mono * np.sin(angle)])


def master(stereo, peak_db=-1.0, drive=1.15, mono_below=150.0, clip_top=0.002, width=1.0):
    """Mono low end, then a soft clip that touches only the loudest `clip_top` of samples, so
    transients keep their punch (crest stays near a club master's ~10 dB) instead of a squashed mix."""
    if mono_below and stereo.shape[0] == 2:
        mid, side = (stereo[0] + stereo[1]) / 2, (stereo[0] - stereo[1]) / 2
        side = spectral_filter(side, low=mono_below) * width
        stereo = np.stack([mid + side, mid - side])
    level = np.quantile(np.abs(stereo), 1 - clip_top) if clip_top else 0
    if level > 0:
        stereo = stereo / level
    stereo = np.tanh(stereo * drive) / np.tanh(drive)
    peak = np.abs(stereo).max()
    if peak > 0:
        stereo = stereo * (10 ** (peak_db / 20) / peak)
    return stereo.astype(np.float32)


def write_wav(path, stereo):
    import wave
    pcm = (np.clip(stereo, -1, 1) * 32767).astype("<i2").T.copy()
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(stereo.shape[0])
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes(pcm.tobytes())
