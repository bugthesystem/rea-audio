<div align="center">

<a href="https://bugthesystem.github.io/rea-audio/"><img src="docs/img/banner.svg" width="100%" alt="rea-audio. Take any track apart. Build a new one from what you find."></a>

# rea-audio

Reverse-engineer any audio, then make new music on its skeleton.

Tempo, beats, key, chords, sections, drums and mix, measured locally and written as an **AUDIO.md** package that agents read layer by layer. Then new tracks planned from what it measured: synthesized in code, or handed to a music engine as a full composition plan and mastered back to your references.

[Website](https://bugthesystem.github.io/rea-audio/) · [Listen: Late Signal](https://soundcloud.com/bugthesystem/sets/late-signal) · [Docs](docs/workflow.md) · Apache 2.0

</div>

The disc is a real reading of 32 bars of Undertow: sections, beats, loudness, drums, bass, other instruments and spectrum, from the outside in. On the [website](https://bugthesystem.github.io/rea-audio/) it plays, and you can solo each stem.

## Hear it

[**Late Signal**](https://soundcloud.com/bugthesystem/sets/late-signal) is three tracks made this way.

| [<img src="docs/img/01-salt-and-starlight.jpg" width="260" alt="Cover of Salt and Starlight">](https://soundcloud.com/bugthesystem/sets/late-signal) | [<img src="docs/img/02-distance-is-a-colour.jpg" width="260" alt="Cover of Distance Is a Colour">](https://soundcloud.com/bugthesystem/sets/late-signal) | [<img src="docs/img/04-undertow.jpg" width="260" alt="Cover of Undertow">](https://soundcloud.com/bugthesystem/sets/late-signal) |
|:---:|:---:|:---:|
| Salt and Starlight | Distance Is a Colour | Undertow |

rea-audio analysed five techno tracks, planned each new track from them (form and energy curve, chord progressions, tempo, the drum sound and the mix), ElevenLabs Music made the audio from that plan, and rea-audio mastered it to the references' tonal balance and loudness, then listened back and scored how well the plan was kept.

## What you can do

| | Command | What you get |
|---|---|---|
| **Take it apart** | `rea-audio decompose song.mp3 --stems` | Tempo, beats, key, chords, sections, drums, bass and mix, in an `AUDIO.md` your agent reads layer by layer |
| **Check the reading** | `rea-audio replay out/song` | The track rebuilt from numbers alone, scored 0-100 per layer against noise |
| **Remix it** | `rea-audio remix out/song --drums out/other` | New tempo, key, kick or drums, played again from the numbers |
| **Open it in a DAW** | `rea-audio export out/song --stems` | MIDI on the track's own tempo map, stems and labels |
| **Make new music** | `rea-audio blend out/a out/b --style techno` | A new track on their skeleton, every sound synthesized in code, free to use |
| **Hire a music engine** | `rea-audio generate --library --style melodic` | A full composition plan for ElevenLabs, mastered back to your references and scored by ear |
| **Fix one passage** | `rea-audio revise track.mp3 --redo 2:00-2:40` | One passage made again in the track's own sound, the rest kept |

Anything that costs money is a dry run with a price until you add `--send`.

## Quick start

rea-audio is built for AI agents. In Claude Code, Codex or any agent that can run commands, say:

```text
Install https://github.com/bugthesystem/rea-audio, then break down this track: /path/to/song.mp3
```

The agent installs the CLI, reads the skill and runs the workflow. You need FFmpeg and Python 3.10+.

You can also install it as an agent plugin:

```bash
# Claude Code
claude plugin marketplace add bugthesystem/rea-audio
claude plugin install rea-audio@rea-audio

# Codex
codex plugin marketplace add bugthesystem/rea-audio
codex plugin add rea-audio@rea-audio
```

Or run it yourself:

```bash
git clone https://github.com/bugthesystem/rea-audio && cd rea-audio
bash scripts/install_skill.sh
rea-audio decompose song.mp3 -o out/song
rea-audio vary out/song
```

Every breakdown gives you two outputs:

- **`report.md`**, for you: what the audio is, how it is built, what was heard, and how to make new versions.
- **`AUDIO.md`**, for your AI: a card of about 150 tokens, then an overview and a map, then one file per topic. The AI reads only what a question needs. Measured values and the tool's inferences (marked `~`) are kept apart. See [docs/audiomd.md](docs/audiomd.md).

## What it finds

| | How | Marked |
|---|---|---|
| Loudness, true peak, loudness range | FFmpeg EBU R128 | measured |
| Stereo width, spectral balance, crest, clipping, silence | numpy on the decoded signal | measured |
| Tempo and beats | Onset envelope, autocorrelation, dynamic-programming beat tracker; half/double time checked against the chord rhythm, the beat strength and the hits between beats | `~` |
| Key and chords | Peak chroma with tuning correction, triad templates, Viterbi smoothing; key from profiles plus the chord timeline | `~` |
| Sections, labels, roles, energy | Bar-level self-similarity and novelty; repeats share a letter | `~` |
| Content type | Pulse, tonal focus, pauses, syllable-rate modulation | `~` |
| Words, speakers, events, stems | Optional: faster-whisper, pyannote, AudioSet, demucs (drums, bass, vocals, other) | adapter |
| Instruments, vocals, production, provenance | A listening review by an agent or a person (`review` / `apply-review`) | heard |

A three-minute song takes a few seconds to analyse. Nothing is uploaded.

## Open it in your DAW

```bash
rea-audio export out/song --stems
```

You get a `project/` folder: `song.mid` with drums, bass and chords on their own tracks, the stems, and section, chord and beat labels for Audacity. The MIDI file carries the track's own tempo map and section markers, so the notes sit on the recording even when it drifts. `notes.csv` and `project.json` hold the same for your own code. When too many hits are close calls, it tells you which part to check by ear.

## Compare two tracks

```bash
rea-audio compare out/reference out/mine
```

A table of what makes them feel different: bars without a kick, how much the pattern moves from bar to bar, bass, width, tone and loudness.

## Use it from Python

```python
import rea_audio
song = rea_audio.decompose("song.mp3")
song["music"]["tempo"]["bpm"], song["music"]["key"], song["music"]["sections"]
```

## Make new music

```bash
rea-audio vary out/song                               # three: closest style · reharmonized · major/minor flipped
rea-audio vary out/song --style house --key "D minor" --mp3
rea-audio playlist out/song out/other -n 10 --mix     # ordered by Camelot key, tempo and an energy arc, plus mix.wav
rea-audio playlist -n 8 -o out/scratch                # no source: plans from scratch
rea-audio blend out/a out/b out/c --form 3 --tempo-from 2   # one new song: form from one, tempo from another, chords and hat groove from all
```

A variation keeps the **skeleton**: form, bar counts, energy curve, chord progression by scale degree, and the key and tempo unless you change them. Techno and melodic techno write their own progressions in that key. It writes the **melody, voicings, bass, drums, sounds and mix** from scratch, in one of seven styles: lofi, house, techno, melodic techno, synthwave, ambient or trap. Each comes as a WAV (and an MP3 if you ask), a MIDI file with one track per part for your own instruments, and a `VARIATION.md` that says what was kept and what changed. Loudness is matched to -14 LUFS. Add `--diverge 0…1` to move further from the source: at 0.5 the form is reshaped, at 1 the mode flips too, so the result keeps only the source's energy shape and feel.

Arrangements develop rather than loop: phrases end in fills, patterns change every 16 bars, filters open across sections, risers and filter builds lead into drops, quiet sections become breakdowns. Techno is written as the genre is: chords held for bars from a small palette, parallel stabs, an acid line, one hook that returns and drifts.

**Free to use.** Every sound is synthesized in code: no samples, loops or soundfonts, so there are no sample licences to clear. No melody is taken from the source. rea-audio claims no rights in what it makes. The form and chord progression come from the source; those are generally not protected on their own, but this is not legal advice. Don't release a remake that copies someone's melody, lyrics or recording without their permission.

## Make it with a music engine

```bash
rea-audio learn "Colyn - Lightyears"                  # or a YouTube / SoundCloud / Spotify playlist, or a text file of names
rea-audio generate --library --form 2 --style melodic --tempo 123           # dry run: the plan and its cost, nothing sent
rea-audio generate --library --form 2 --style melodic --tempo 123 --takes 2 --send
rea-audio play                                        # every generated track back to back, best first
```

Not only techno: `hiphop`, `pop`, `rock`, `reggaeton`, `country`, `rnb`, `house`, `ukgarage`, `dubstep` and `bailefunk` each have their own form, tempo, progressions and sound, and need no references. `hypnotic` is techno whose kick never leaves: no breakdowns, one note, small changes every bar. See [the genres](docs/genres.md).

```bash
rea-audio generate --style ukgarage                   # dry run, no library needed
```

`learn` turns each track into a reference package: its breakdown, separated stems, a drum kit fitted to its kick, clap and hats, and its master profile. Only measurements are kept; no audio from a reference goes into a new track.

`generate` builds the same plan as `blend` and writes it as the engine's input: for [ElevenLabs Music](https://elevenlabs.io/music) a `music_v2_5` composition plan with one chunk per section (intro, build, drop, groove, breakdown or outro, read from the energy curve), the chords spelled in the key, the tempo and the style; for [ACE-Step](https://github.com/ace-step/ACE-Step) tags and a structure sheet. Styles describe sound only, never artists or songs. It is a dry run that prints the plan and an estimated cost until you add `--send`. What comes back is mastered to the references, analysed again and scored 0-100 on key, tempo, energy curve and mix; with `--takes` the best take is kept. `ELEVENLABS_API_KEY` goes in a git-ignored `.env`.

What we measured: the engine keeps tempo (126 asked, 126 heard), length, section roles and mood, and its mix lands within 1-3 dB of the references in each third of an octave after mastering. It does not keep the key: asked for A minor three different ways, it came back in G or G# major each time, confirmed on the raw notes, not only by the key detector. A sketch the engine follows as audio (ACE-Step) is the next step for that.

Music an engine makes is under that engine's terms, not rea-audio's: ElevenLabs allows commercial use on paid plans.

## Drums and master, fitted to the references

The built-in synth's kick, clap and hats are fitted to each reference: the reference drum stem gives each hit's fingerprint (energy per third-octave band over the first 320 ms, averaged over hundreds of hits), and an evolution strategy tunes the synth until its fingerprint matches (on Sierra Veins: kick 13.3 → 5.4 dB, clap 14.2 → 6.9 dB, hats 26.6 → 6.8 dB). A drum bus EQ and clipper are fitted to the reference's crest factor. Masters are fitted the same way, to the references' average spectrum and loudness.

## Check it by ear

```bash
rea-audio replay out/song --mp3     # needs demucs: pip install 'rea-audio[stems]'
```

`replay` builds the track again from numbers alone, with no audio copied. Demucs separates the drums, the bass and the voice; the melody is the rest of the track. Each layer is then written down as a score: its sounds, every hit and note, and how their levels move. A small synth plays that score back. You get:

- `replay.wav`: the rebuild
- `turns.wav`: the original and the rebuild taking turns every four bars
- `replay.json`: the scores, and how close they sound

Closeness runs from 0 (no better than silence) to 100 (identical); a 128 kb/s MP3 gets about 97. Dense music makes even noise score well, so every result comes with one for noise that has the original's level and colour in every bar. Undertow scores 89.5, its noise 69.4. On 32-bar excerpts of eight club tracks the rebuild scores 86.6 to 92.1 and noise 17.7 to 80.2; four of the eight were kept for checking. Zipped, the numbers of Undertow take 155 kB a minute, about a sixth of a 128 kb/s MP3; more than half of that is the melody, mostly single tones with a level and a phase per 16th. Weak spots: a soft hiss between the notes, and sudden stops that fade out.

## Revise it with ElevenLabs

```bash
rea-audio revise track.mp3 --redo 2:00-2:40 --styles "bigger drop, brighter lead"   # redo one passage, keep the rest
rea-audio revise track.mp3 --styles "darker, rolling bass" --strength high           # a new take in the track's sound
rea-audio revise track.mp3 --stems                                                  # split it into stems
```

With your own `ELEVENLABS_API_KEY`, a finished track is uploaded and revised: one passage made again in its sound, a new take guided by it, or stems. Every request is printed with an estimated cost first; nothing is sent without `--send`. Upload only audio you have the rights to.

## Remix it from its numbers

```bash
rea-audio remix out/song --tempo 124 --drums out/other        # its music over another track's drums: Undertow scores 91.4
rea-audio remix out/song --tempo 130 --kick broken             # a little faster, on a broken beat
rea-audio remix out/song --key "B minor" --without voice --mp3
```

A replay is only numbers, so a remix changes them and plays them again: nothing is stretched or cut up. `--kick` takes `four`, `broken`, `half` or your own 16ths, such as `x...x..x..x.x...`; the kick plays where the track had one, so breaks stay breaks. `--drums` borrows the full phrases of the other track and rests where yours rests. The first remix of a track runs `replay`, which takes some minutes. It sounds as close as the replay does, so expect the same weak spots. A remix of someone else's song needs their permission before you publish it.

## Accuracy

Scored by `rea-audio eval` on 30 tracks that rea-audio synthesizes from random plans, so the answers are exact. Each track is also scored as a 128 kb/s MP3 and with noise added. Full table: [eval/RESULTS.md](eval/RESULTS.md).

This measures the analysis on music with known answers. It is not yet a measure on commercial recordings: real songs with vocals are harder, especially section labels. A hand-labelled set is the next step.

Notes are scored separately, by `rea-audio eval --notes`: 18 synthesized tracks, separated with demucs. A note counts as found when it starts within 50 ms of a real one. Full table, by style: [eval/NOTES.md](eval/NOTES.md).

| Kick | Snare or clap | Hats | Bass, start | Bass, start and pitch |
|---:|---:|---:|---:|---:|
| 95.3 | 88.7 | 82.5 | 82.5 | 78.8 |

Those are F1 scores out of 100. Bass pitch in techno is the weak spot: 58.4 here, but 21.3 on a second set of tracks (`--seed 20000`, 75.0 over all styles).

Have labelled recordings? Put a `.bpm`, `.key` or `.beats` file with the same name beside each one and run `rea-audio eval --dataset folder`.

## How it works

1. **Measure:** decode with FFmpeg, then loudness, levels, silence, stereo and spectrum.
2. **Infer:** onsets → tempo and beats → chord timeline → key → bars → sections, labels and energy.
3. **Listen:** `review` writes per-section tasks with play commands; `apply-review` merges what was heard, and corrections win over the tool.
4. **Verify:** `replay` builds the track again from the measurements and scores how close it sounds.
5. **Remix:** `remix` changes the replay's numbers (tempo, key, kick, another track's drums) and plays them again.
6. **Make:** `vary`, `playlist` and `blend` turn the skeleton into new arrangements, render them with the built-in synth, and match loudness.
7. **Hand over:** `generate` writes the same plan for a music engine, then masters and scores what comes back; `revise` redoes one passage of a finished track.

## Docs

- [Workflow](docs/workflow.md): from install to a playlist
- [What it detects](docs/what-it-detects.md)
- [CLI](docs/cli.md)
- [AUDIO.md package](docs/audiomd.md)
- [How rea-audio relates to rea-video](docs/rea-video-analysis.md)

## Development

```bash
pip install -e .
python -m unittest discover -s tests
rea-audio eval --count 30 --write eval/RESULTS.md   # after any change to the analysis
rea-audio eval --notes --write eval/NOTES.md        # after any change to the note detection (needs demucs)
```

## License

Apache 2.0, see [LICENSE](LICENSE). Music that rea-audio synthesizes carries no sample licences; music an engine makes carries that engine's terms. Use `learn` and `decompose` on audio you are allowed to analyse.

## Credits

Shaped after [rea-video](https://github.com/JuneYaooo/rea-video) by JuneYaooo, which breaks down video shot by shot and writes VIDEO.md. Both follow [REA (Reverse Engineer Anything)](https://github.com/morluto/rea): work back from what you see or hear to how it was made, back every claim with evidence, and verify by measuring.
