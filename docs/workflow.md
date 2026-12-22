# Workflow

## 1. Install

You need Python ≥ 3.10 and FFmpeg (macOS: `brew install ffmpeg`; Ubuntu: `apt install ffmpeg`).

```bash
git clone https://github.com/bugthesystem/rea-audio && cd rea-audio
bash scripts/install_skill.sh
rea-audio --help
```

Or install it as an agent plugin:

```bash
claude plugin marketplace add bugthesystem/rea-audio
claude plugin install rea-audio@rea-audio
```

## 2. Break it down

```bash
rea-audio decompose song.mp3 -o out/song
rea-audio summary out/song
```

Any file FFmpeg reads works, including video. This writes `out/song/AUDIO.md`, `audio/*.md`, `report.md`, `breakdown.json`, `waveform.png` and `spectrogram.png`. A three-minute song takes about two seconds.

## 3. Listen and correct

```bash
rea-audio review out/song
# fill out/song/review_answers.json (an agent that can hear audio, or you)
rea-audio apply-review out/song --by me
```

## 4. Make new music

```bash
rea-audio vary out/song                          # three variations
rea-audio vary out/song --style lofi --mp3       # one lofi version, plus an MP3
rea-audio playlist out/song out/other -n 10 --mix
rea-audio blend out/song out/other out/third --style techno --diverge 0.7 --mp3   # one new track from all three
```

Open the WAVs, or drop the MIDI files into a DAW and play them with your own instruments.

## 5. Open it in your DAW

```bash
rea-audio export out/song --stems
```

Import `out/song/project/song.mid` with its tempo map, then drop the stems at the start of the timeline.

## 6. Check the analysis yourself

On your track, by replaying it from the measurements and scoring the fit:

```bash
rea-audio replay out/song --mp3      # listen to overlay.mp3; replay.json has the scores
```

On synthesized tracks with known answers:

```bash
rea-audio eval --count 30 --write eval/RESULTS.md
rea-audio eval --notes --write eval/NOTES.md      # drum hits and bass notes
```
