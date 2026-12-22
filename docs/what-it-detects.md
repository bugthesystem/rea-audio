# What it detects

All measurements run locally with numpy and FFmpeg; nothing is uploaded. Accuracy on synthesized tracks with known answers is in [eval/RESULTS.md](../eval/RESULTS.md). There is no hand-labelled set of commercial songs yet, so treat real-song numbers as unmeasured.

## Measured

| What | How |
|---|---|
| Source | FFmpeg probe: codec, sample rate, channels, bitrate, container tags; SHA-256 |
| Loudness | FFmpeg EBU R128: integrated LUFS, loudness range, true peak |
| Levels and silence | RMS and peak per window; silence below -50 dBFS lasting 0.5 s or more |
| Stereo | Side-to-mid ratio (width), left/right correlation |
| Spectrum | Share of energy in sub, low, mid, presence and air bands; centroid; crest factor; clipped samples |
| Tuning | Offset from A440 in cents, from spectral peaks |

## Inferred (marked `~`)

| What | How |
|---|---|
| Tempo and beats | Onset envelope from log-mel spectral flux; autocorrelation with a tempo prior; dynamic-programming beat tracker, replaced by one steady pulse when that explains the onsets about as well; tempo refined by a line through the beat grid. The half/double choice is checked against how often the chords change, and the other octave is kept as an alternative |
| Meter and downbeats | 4/4 assumed; the downbeat phase is where low-frequency onsets, chord changes and newly entering layers line up |
| Chords | Chroma from spectral peaks (with tuning correction) plus a bass chroma; per-beat template match against 24 major/minor triads; Viterbi smoothing |
| Key | Krumhansl-Kessler profiles combined with which chords are diatonic, how long the tonic chord sounds, and the first and last chords |
| Sections | Bar-level features (chroma, timbre, energy, onset density); self-similarity; checkerboard novelty plus energy steps; boundaries at least 4 bars apart |
| Labels and roles | Sections compared bar by bar; similar ones share a letter. Roles (intro, verse, chorus, bridge, outro) are guessed from repetition, position and energy |
| Content type | Pulse strength, tonal focus, pauses and syllable-rate modulation give scores for music, speech, and ambience or effects |

## Notes (`export`, `compare`)

| What | How |
|---|---|
| Drum hits | Non-negative factors of the drum stem for kick, snare or clap, and hats, learned from the track itself; each hit placed to about a millisecond on the steepest rise of its band |
| Bass notes | Harmonic salience followed as a pitch track, cut at new attacks and pitch changes |

Scores are in [eval/NOTES.md](../eval/NOTES.md).

## Optional models

Speech transcription (faster-whisper), speaker turns (pyannote), sound-event tags (AudioSet AST) and stems: drums, bass, vocals and other (demucs). See `skills/rea-audio/references/setup.md`.

## Heard

Instruments, vocals, lyrics, effects, production and provenance come from a listening review. The tool does not guess them.
