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
rea-audio /path/to/audio.mp3 -o AUDIO.md
rea-audio /path/to/audio.mp3 -o out/AUDIO.md --json out/AUDIO.json --window 10
```

FFmpeg-supported audio formats are accepted. Existing reports are never
overwritten. The analysis runs locally and does not upload audio. Measurements
are taken from a 16 kHz mono downmix: channel cancellation and resampling can
affect the results, so they are not mastering or true-peak measurements. The
10-second timeline windows are fixed intervals, not detected musical or
semantic sections.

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

## Development

```sh
python3 -m unittest discover -s tests
```
