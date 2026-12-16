# rea-audio

Break down music, speech, podcasts, sound effects, and mixed audio. Inspired by
[rea-video](https://github.com/JuneYaooo/rea-video).

## Current capabilities

The CLI creates an `AUDIO.md` starting point with source metadata, a measured
level timeline, and sections for an agent or listener to fill in. It does **not**
yet transcribe speech, identify speakers or instruments, detect musical sections
or tempo, classify sounds, or infer production techniques automatically.

## Quick start

Install Python 3.10+ and [FFmpeg](https://ffmpeg.org/) (both `ffmpeg` and
`ffprobe` must be on your PATH), then:

```sh
python3 -m pip install .
rea-audio /path/to/audio.mp3 -o AUDIO.md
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

## Development

```sh
python3 -m unittest discover -s tests
```
