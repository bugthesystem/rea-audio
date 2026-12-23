# CLI reference

| Command | What it does |
|---|---|
| `rea-audio decompose <file> [-o out/<name>] [--window 10] [--speech [--language xx]] [--diarize] [--events] [--stems] [--no-images]` | Measure and write the package. Refuses a folder that already holds a breakdown |
| `rea-audio summary <out>` | Compact summary: verdict, kind, tempo, key, sections, loudness, readers, open questions |
| `rea-audio review <out>` | Write `review_tasks.json` and, if missing, `review_answers.json` |
| `rea-audio apply-review <out> [--by name]` | Validate and merge the answers; rewrite the package; print what changed |
| `rea-audio vary <out> [-n 3] [--style S]... [--key "D minor"] [--tempo N] [--reharm] [--flip-mode] [--diverge 0-1] [--seed N] [--mp3]` | New variations in `<out>/variations/` |
| `rea-audio playlist [<out>...] [-o out/playlist] [-n 8] [--style S]... [--flow arc\|rise\|fall] [--diverge 0-1] [--mix] [--mp3] [--seed N]` | Variations from one or more packages (or from scratch), ordered by key, tempo and energy |
| `rea-audio blend <out> <out>... [-o out/blend] [--form N] [--tempo-from N] [--key K] [--style S]... [--diverge 0-1] [--seed N] [--mp3]` | One new track from several packages: form from one, tempo from one, progressions from all |
| `rea-audio learn <playlist, link, name or text file> [--limit 20]` | Turn each track into a reference package: breakdown, stems, fitted drum kit, master profile (needs yt-dlp and demucs) |
| `rea-audio generate [<out>...] [--library] [--style S] [--engine elevenlabs\|acestep] [--key K] [--tempo N] [--takes N] [--seed N] [--send]` | Plan a track for a music engine and print its cost. Nothing is sent or charged without `--send` |
| `rea-audio play [folder] [--list]` | Play every generated track, best score first |
| `rea-audio replay <out> [--mp3]` | Build the track again from numbers alone (needs demucs). Writes `replay.wav`, `turns.wav` (original and rebuild take turns every four bars) and `replay.json`: the score of each layer, and how close it sounds from 0 to 100 beside noise of the same level and colour |
| `rea-audio export <out> [-o folder] [--stems]` | Write a `project/` folder for a DAW: MIDI on the track's own tempo map, stems, Audacity labels, `notes.csv`, `project.json` |
| `rea-audio compare <out> <out>...` | Two or more tracks side by side: drive, movement, bass, width, tone, loudness |
| `rea-audio eval [--count 30] [--seed 2026] [--write eval/RESULTS.md]` | Score the analysis on synthesized tracks with known answers |
| `rea-audio eval --notes [--count 18] [--seed 900] [--write eval/NOTES.md]` | Score drum hits and bass notes on separated synthesized tracks (needs demucs) |
| `rea-audio eval --dataset <folder> [--count N] [--jobs 4]` | Score your own labelled recordings: `.bpm`, `.key` or `.beats` files named like the audio |
| `rea-audio check <out>` | Validate an AUDIO.md package |

Exit code 1 means an error, printed as `rea-audio: …`. `HF_TOKEN` in the environment is used by `--diarize`.
