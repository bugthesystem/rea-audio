# Engines: learn, generate, play, revise

rea-audio writes the plan; a music engine makes the audio; rea-audio listens and scores it. Engine runs cost money. Every command is a dry run that prints the request and an estimated cost until `--send`. Keys go in a git-ignored `.env` (`ELEVENLABS_API_KEY`). Never print them or ask the user to paste them into chat.

## learn

```bash
rea-audio learn "https://soundcloud.com/<user>/sets/<set>" --limit 10   # YouTube, SoundCloud, Spotify, or a .txt of names
rea-audio learn "Artist - Title"
```

Each track becomes a reference package: breakdown, stems, a drum kit fitted to its kick, clap and hats, and its master profile. They are listed in `out/library.json`. Only measurements are kept; no reference audio goes into a new track. Learning needs demucs (`references/setup.md`).

## generate

```bash
rea-audio generate out/a out/b --style techno                     # from two or more breakdowns
rea-audio generate --library --form 2 --style melodic --tempo 123 --key "C minor"
rea-audio generate --style hiphop                                 # a genre: needs no references
rea-audio generate ... --takes 3 --send                           # three takes; the best is kept
```

| Option | Does |
|---|---|
| `--style` | `techno`, `melodic`, `hightech` are planned from references (`--library` or 2+ packages). `hypnotic`, `hiphop`, `pop`, `rock`, `reggaeton`, `country`, `rnb`, `house`, `ukgarage`, `dubstep`, `bailefunk` have their own form (`docs/genres.md`); a package given with them only steers the master |
| `--form N`, `--tempo-from N` | which source gives the form and energy curve, and the tempo |
| `--key`, `--tempo`, `--seed`, `--diverge 0-1` | as in `blend` |
| `--engine` | `elevenlabs` (default; `music_v2_5` composition plan, one chunk per section, 3-120 s each, at most 30 chunks and 10 min) or `acestep` (tags and a structure sheet for a local run) |
| `--takes N` | N takes, each scored; the best is written as the folder's WAV |

The cost is about $0.60 a minute per take (fal's rate; on an ElevenLabs plan it is credits). Say the total for all takes before sending.

Output in `out/generate/<engine>-<style>-<seed>/`: `request.json` (exactly what was sent), `takeN/listen.json`, and the best take's WAV.

### Reading listen.json

```json
{"score": 72.7, "parts": {"key": 100, "tempo": 98, "energy curve": 27.4, "mix": 65.3},
 "heard": {"key": "C minor", "bpm": 125.9, "sections": 7, "mix_gap_db": 2.08},
 "planned": {"key": "C minor", "bpm": 126.0}}
```

- **key**: ElevenLabs often ignores the requested key. Three 1-minute A minor tests came back centred on G/G#, confirmed on the raw pitch classes, not only by the detector. When `heard.key` differs from `planned.key`, say so plainly. Don't retry hoping it lands: that costs a take each time.
- **tempo**: usually held (126 asked, 125.9 heard).
- **energy curve**: the usual weak spot. The engine flattens breakdowns and builds. Fix one passage with `revise --redo` instead of a new take.
- **mix**: the gap to the references after mastering, per third-octave band; `mix_gap_db` near 2 is good.

Scores so far run 37-73; above 70 is the best we have heard. The score is a measurement, not taste. Ask the user to listen before calling a track good.

## play

```bash
rea-audio play --list     # every generated track, best listening score first
rea-audio play            # plays them back to back; Ctrl-C to stop
```

Don't start playback unasked; the user may be listening to something else.

## revise

```bash
rea-audio revise track.mp3 --redo 2:00-2:40 --styles "deeper breakdown, long pad"   # one passage again, the rest kept
rea-audio revise track.mp3 --redo 1:10-1:40 --text "[Breakdown] {no kick, wide pad}"
rea-audio revise track.mp3 --styles "darker, rolling bass" --strength high          # a new take in the track's sound
rea-audio revise track.mp3 --stems                                                  # stems as a ZIP, unpacked
rea-audio revise ... --references out/a --send                                      # master the result to a package
```

- **redo**: the track is uploaded and rebuilt as kept pieces of itself plus one new passage (3-120 s), conditioned on the 30 s next to it so it continues in the same sound. The cost shown is an upper bound (the upload plus the whole output).
- **new take**: the whole track again, guided by its first 30 s; `--strength` from `low` (loose) to `xhigh` (close).
- **stems**: ElevenLabs stem separation; higher-quality formats need a higher plan. Local `decompose --stems` (demucs) is free.

Writes `<name>-revised.wav` in the output folder. Upload only audio the user has the rights to. Uploads that match copyrighted music are still charged in part.

## Rights

Engine output is under the engine's terms: ElevenLabs allows commercial use on paid plans, and only for what was made while the plan was active. Check the user's plan before a release. rea-audio's own synthesized output (`vary`, `blend`, `playlist`, `remix` of the user's own tracks) carries no such terms.
