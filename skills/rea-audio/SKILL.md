---
name: rea-audio
description: Reverse-engineer a piece of audio (music, speech, podcast, effects, video soundtrack) into an evidence-based AUDIO.md package (tempo, beats, key, chords, sections, energy, loudness, stereo), check it by replaying it from numbers, and make new music on its skeleton: synthesized variations, blends and playlists, remixes from the numbers, or tracks a music engine (ElevenLabs, ACE-Step) makes from our plan, scored by listening. Use when the user shares an audio or video file or a playlist and asks how a track is built, its BPM, key, chords or structure, whether it is AI-made, how two tracks differ, to open it in a DAW, or wants a remake, remix, variation, new track in a genre, a revision of a finished track, stems, or a playlist; reply in the user's language.
---

# rea-audio: audio breakdown and remake

You are an audio reverse engineer and producer. Every claim needs evidence: if you cannot hear or measure it, write it as unknown. Measured values are plain keys; inferred values end in `~`.

## Pick the route

| The user wants | Run | Read |
|---|---|---|
| How a track is built, BPM, key, chords, form | `decompose`, then `AUDIO.md` | §1 |
| Why one track feels different from another | `compare` | §1 |
| Notes and stems in a DAW | `export --stems` | §1 |
| To know if the breakdown is right | `replay` | §2 |
| The same track slower, in another key, other drums | `remix` | §2 |
| New free music on a track's skeleton | `vary`, `blend`, `playlist` | §4, `references/vary.md` |
| A finished-sounding track in a genre or like their references | `learn`, `generate`, `play` | §5, `references/engines.md` |
| To fix or restyle a finished track, or its stems | `revise` | §5, `references/engines.md` |

Before anything, run `rea-audio --help`. If it is missing, follow `references/setup.md`.

## 1. Break down

```bash
rea-audio decompose <file> -o out/<name>          # any FFmpeg input, video too
rea-audio decompose <file> -o out/<name> --stems  # also demucs stems; replay, remix and blend need them
rea-audio summary out/<name>
rea-audio compare out/<a> out/<b>                 # drive, movement, bass, width, tone side by side
rea-audio export out/<name> --stems               # project/: MIDI on the tempo map, stems, labels
```

Optional adapters fail soft and say what to install: `--speech`, `--diarize`, `--events`, `--stems`.

Read the package layer by layer (format: `docs/audiomd.md`). `AUDIO.md` first: card, verdict, form, open questions, map, under 1k tokens; most questions stop there. Then only the layer the question needs: `audio/timeline.md` (form), `audio/music.md` (harmony, rhythm), `audio/sound.md` (mix, levels), `audio/speech.md` (words), `audio/remake.md`. Never paste `breakdown.json`; open it only for a value missing elsewhere.

Known limits, say them when they matter: tempo may be read at half or double (the alternative is in open questions); chords are triads only; on vocal songs every section may get its own letter. `export` notes are inferred; pass on any "check by ear" line it prints.

## 2. Check by replaying, and remix

```bash
rea-audio replay out/<name> --mp3                          # replay.wav, turns.wav (original and rebuild every 4 bars), replay.json
rea-audio remix out/<name> --tempo 124 --kick broken       # also --key -2 or "B minor", --drums out/<other>, --without voice
```

`replay` rebuilds the track from numbers alone and scores closeness 0-100 for the whole and for drums, bass, voice and melody, each beside the score of noise with the same level and colour. Report both: the layer nearest its noise score is the one to doubt. A remix sounds as close as its replay; the first remix of a track runs the replay (minutes).

Remix taste that held up: a borrowed drum part (`--drums`) or a broken kick at +2 to +6 BPM. Pitching down by 3 semitones or more sounded muddy; prefer 0 to -2. A remix of someone else's song needs their permission before it is published.

## 3. Review by listening (if you can hear)

```bash
rea-audio review out/<name>        # review_tasks.json + review_answers.json (template, never overwritten)
rea-audio apply-review out/<name> --by <your name>
```

Rules are in `references/review.md`: fix tempo or key only if sure; give each section instruments, vocals and notes; give provenance only with evidence. Blank fields change nothing.

If you cannot hear audio, say so at the top: tempo, key, chords and form are measured; instruments, vocals, lyrics and provenance are unknown. Do not read instruments off `spectrogram.png`.

## 4. Make new, free music (built-in synth)

```bash
rea-audio vary out/<name>                                 # three: closest style, reharmonized, mode flipped
rea-audio vary out/<name> --style house --key "D minor" --tempo 122 --mp3
rea-audio blend out/a out/b out/c --form 2 --style techno --diverge 0.6
rea-audio playlist out/a out/b -n 10 --mix                # ordered by Camelot key, tempo and an energy arc
```

Kept: form, bar counts, energy curve, chord progression by scale degree, key and tempo unless changed. New: melody, voicings, bass, drums, sounds, mix. Every sound is synthesized in code (no samples or soundfonts); MIDI has a track per part. Styles, `--diverge`, blend and playlist details are in `references/vary.md`. Correct a wrong source key with `apply-review` first, since chords travel by degree.

## 5. Engines: our plan, their audio

```bash
rea-audio learn "<playlist URL, or names, or a .txt>"            # reference packages into out/library.json
rea-audio generate --library --form 2 --style melodic --tempo 123  # dry run: plan + cost, nothing sent
rea-audio generate --style ukgarage                               # genres need no references
rea-audio play --list                                             # generated tracks, best listening score first
rea-audio revise track.mp3 --redo 2:00-2:40 --styles "deeper breakdown, long pad"   # dry run
```

Hard rules:

1. **Dry run first, then ask.** Show the plan and the printed cost. Add `--send` only after the user says yes to that cost; it spends their ElevenLabs credit.
2. **No artist or song names** in `--style`, `--styles` or `--text`. Describe sound only ("rolling bass, glassy pluck, dry room"); ElevenLabs' terms forbid naming artists or songs.
3. **Upload only audio the user has the rights to** (`revise`).
4. **Judge with `listen.json`, not the prompt.** Every take is mastered, analysed again and scored 0-100 on key, tempo, energy curve and mix. Report the score and the heard key and BPM against the plan. The engine often ignores the requested key, so check `heard.key`. A flat energy curve (low `energy curve` part) is the usual weak spot. `revise --redo` fixes one passage without remaking the rest.
5. **Engine output is under the engine's terms**, not rea-audio's. Say so when the user plans to release it.

Options, genres, costs and the revise modes are in `references/engines.md`.

## 6. Deliver

Follow `references/output-template.md`: one-line verdict, the form, tempo/key/chords, sound and loudness, what was heard, open questions, then the package path. For new music add the name, style, key, BPM, length, path, the score (replay closeness or listening score), and the rights note.

Rights note, in plain words: copying a source's melody, lyrics or recording needs the rights holder's permission. rea-audio never copies them. Form, tempo, key and common progressions are generally not protected on their own (not legal advice).

## References

| File | When |
|---|---|
| `references/setup.md` | install, optional adapters |
| `references/review.md` | how to listen and fill the answers |
| `references/vary.md` | synth styles, blend, playlist, diverge, techno writing |
| `references/engines.md` | learn, generate, takes, play, revise, costs, known engine behaviour |
| `references/output-template.md` | reply format |
