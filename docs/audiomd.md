# The AUDIO.md package

A breakdown produces two things:

- **A report for people** (`report.md`): what the audio is, how it is built, what was heard, and how to make new versions.
- **A package for models and programs** (`AUDIO.md` + `audio/`): the same conclusions in a fixed layout, read layer by layer so an agent spends only the tokens a question needs.

AUDIO.md mirrors [VIDEO.md](https://videomd.github.io/videomd/), the format rea-video writes for video: every skill has a `SKILL.md`, every video a `VIDEO.md`, and every sound an `AUDIO.md`.

## Layers

1. **Card**: the YAML front matter of `AUDIO.md`, about 150 tokens. `audiomd` (format version), `title`, `source.sha256`, `source.duration`, `kind`, `tempo`, `key`, `form`, `loudness`, `provenance` (only once heard) and `readers`.
2. **Overview and map**: the body of `AUDIO.md`, under 1k tokens. Verdict, form, provenance evidence, open questions, and a map with one line per file: `path | ~tokens | contents · when to read`.
3. **Topic files** in `audio/`: each a few hundred tokens.
4. **Data and media**: `breakdown.json` (everything), `waveform.png`, `spectrogram.png`, `stems/`, `transcript.*`.

## Measured, inferred, heard

A key without a suffix was measured (`tempo`, `loudness`) or confirmed by a listener. A key ending in `~` is the tool's inference (`key~`, `form~`, `kind~`, `label~`, `chords~`). After `apply-review`, corrected values lose their `~`, sections a listener confirmed are marked `heard`, and `readers` lists who listened (`tool`, `agent:<name>`).

## Files

| File | Contents |
|---|---|
| `AUDIO.md` | Card, verdict, form, open questions, map |
| `audio/timeline.md` | One line per section: id, time, label~, role~, bars, energy~, level, chords~, and heard notes |
| `audio/music.md` | Tempo (with the half/double alternative), beats, meter, first downbeat, key with confidence and runners-up, tuning, chord timeline, form |
| `audio/sound.md` | EBU R128 loudness, loudness range and true peak; stereo width and correlation; crest factor; clipped samples; spectral balance; centroid; silence; level windows; heard effects and production |
| `audio/speech.md` | Transcript (with speakers if diarized) and heard speech; only when there is any |
| `audio/remake.md` | The skeleton `vary` keeps, per-label progressions, commands, rights note |
| `breakdown.json` | All data; `format: rea-audio/breakdown`, `version: 1` |
| `report.md` | For people |
| `review_tasks.json`, `review_answers.json` | After `rea-audio review` |
| `variations/` | After `rea-audio vary`: one folder per variation and `index.md` |

Topic files with no content are not written.

## Commands

```bash
rea-audio decompose ref.mp3 -o out/ref   # writes the package
rea-audio check out/ref                  # validates the card and the map
```
