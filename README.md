# rea-audio

Break down music, speech, podcasts, sound effects, and mixed audio. Inspired by
[rea-video](https://github.com/JuneYaooo/rea-video).

## Current capabilities

The CLI creates both a human-readable `AUDIO.md` report and an optional
machine-readable `AUDIO.json` analysis containing source identity, stream and
container metadata, fixed-window RMS and peak measurements, and silence spans.

Listening-based findings are deliberately kept separate from local
measurements. A model or agent can add speech, speaker, instrument, music,
sound-effect, provenance and reconstruction findings; it must mark uncertain
observations instead of turning them into facts.

## Quick start

Install Python 3.10+ and [FFmpeg](https://ffmpeg.org/) (both `ffmpeg` and
`ffprobe` must be on your PATH), then:

```sh
python3 -m pip install .
rea-audio decompose /path/to/audio.mp3 -o out/audio
rea-audio render out/audio/plan.json -o out/remake.wav
```

`decompose` writes `AUDIO.md`, `analysis.json`, and an editable `plan.json`.
Add recordings to the plan before rendering. Relative paths are resolved from
the plan's directory. Existing output files are not overwritten.

To transcribe speech locally, install `faster-whisper` separately and run:

```sh
python3 -m pip install faster-whisper
rea-audio decompose /path/to/audio.mp3 -o out/audio --transcribe --model small
```

The first run may download model weights. Transcripts are estimates and need
review. Transcription does not identify speakers, instruments, or sound effects.

The original single-report interface remains available:

```sh
rea-audio /path/to/audio.mp3 -o AUDIO.md
rea-audio /path/to/audio.mp3 -o out/AUDIO.md --json out/AUDIO.json --window 10
rea-audio /path/to/audio.mp3 -o out/AUDIO.md --json out/AUDIO.json --review review.json
```

FFmpeg-supported audio formats are accepted. Existing reports are never
overwritten. The analysis runs locally and does not upload audio. Measurements
are taken from a 16 kHz mono downmix: channel cancellation and resampling can
affect the results, so they are not mastering or true-peak measurements. The
10-second timeline windows are fixed intervals, not detected musical or
semantic sections. Silence spans are whole low-RMS windows, not precise
silence boundaries.

## Reconstruct

Listen to the source and supply `tracks` in a review JSON, then pass it to
`decompose --review review.json`. Each track has `description`, `start` and
`duration` in seconds. The generated plan leaves every `file` empty: add a
replacement recording, its `source_offset` and optional `gain_db`. Render
mixes overlapping tracks into 48 kHz stereo float WAV, without automatic
normalization; check the resulting peak level before delivery. Files shorter
than their requested excerpt are rejected.

Without a reviewed track list, the plan contains one placeholder covering the
full source. Neither the plan nor render generates speech, music, or sound
effects. Supply material you have the rights and consent to use.

For an agent-assisted breakdown, ask an audio-capable agent to follow
[`skills/rea-audio/SKILL.md`](skills/rea-audio/SKILL.md) and review the source
audio alongside the generated report. An agent without audio access cannot
reliably fill in listening-based observations.

## Report model

The report follows a practical evidence chain:

1. **Measure** source metadata, levels and silence locally.
2. **Review** speech, music, effects and ambience with listening evidence.
3. **Separate observations from inference** and retain uncertainty.
4. **Reconstruct** with an editable timeline and material list.

The JSON sidecar is designed for agent workflows and downstream tools. The
Markdown report is the durable, human-readable result.

Example `review.json`:

```json
{
  "summary": "Two-speaker interview over quiet room tone.",
  "structure": ["00:00 Intro", "00:18 Question", "01:02 Answer"],
  "speech": [{"start": 18.0, "text": "Speaker A asks the opening question."}],
  "music": "None detected.",
  "sound_effects": [{"start": 61.2, "text": "Short room-door sound."}],
  "production": {"stereo": "Center-heavy", "processing": "Likely noise reduction"},
  "reconstruction": "Use a quiet room and two matched close microphones.",
  "uncertainties": ["Speaker identities are unknown."],
  "tracks": [
    {"description": "Replacement dialogue", "start": 18, "duration": 30},
    {"description": "Room tone", "start": 0, "duration": 90}
  ]
}
```

Track times must fit within the input duration. To regenerate a plan from an
existing analysis, run `rea-audio plan out/audio/analysis.json -o new-plan.json`.

## Development

```sh
python3 -m unittest discover -s tests
```
