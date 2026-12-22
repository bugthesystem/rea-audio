# Variations and playlists

## vary

```bash
rea-audio vary out/<name> [-n 3] [--style S ...] [--key "D minor"] [--tempo 96] [--reharm] [--flip-mode] [--seed 1] [--mp3]
```

Without options it makes `-n` variations: 1) the style that fits the source tempo best, same key and chords; 2) the next style, with some chords swapped for neighbours a third away; 3) another style with major and minor swapped; 4+) other styles in a nearby key. With `--style`, one variation per style (one style and `-n 3` gives three seeds).

Styles:

| Style | Tempo range | Sound |
|---|---|---|
| `lofi` | 68–90 | electric piano with sevenths, swung boom-bap drums, soft bass, bell melody, vinyl crackle |
| `house` | 118–126 | four-on-the-floor, offbeat bass, side-chained pad, plucked arpeggio |
| `techno` | 130–138 | rumbling four-on-the-floor, rolling sixteenth bass, dark side-chained pad, plucked arpeggio; melody only at peaks |
| `melodic` | 118–126 | melodic techno: four-on-the-floor, rolling bass, wide seventh-chord pads, lead and arpeggio |
| `synthwave` | 92–118 | eighth-note bass, big backbeat, wide pad, square lead |
| `ambient` | 56–84 | long pads, sparse bells, little or no drums, large space |
| `trap` | 130–150 | half-time snare, rolling hats, gliding 808, dark pad and bell |

The source tempo is kept if it fits the style, else doubled or halved, else clamped. Each variation folder has the WAV (and MP3 with `--mp3`), a MIDI file with one track per part, `VARIATION.md` (what was kept and changed, rights note) and `variation.json`. `variations/index.md` lists them all. Same seed, same music.

## playlist

```bash
rea-audio playlist out/a out/b ... [-o out/playlist] [-n 8] [--style S]... [--flow arc|rise|fall] [--mix] [--mp3] [--seed 1]
```

Uses each source's skeleton in turn (none: plans from scratch), rotates styles, moves keys only to neighbours on the Camelot wheel, then orders tracks with a calm start, a peak past the middle and an easier end (`--flow arc`), keeping key and tempo changes small. `--flow fall` plays the most intense styles first (e.g. heavy techno into melodic), `--flow rise` the reverse; key and tempo then steer only inside each style group. `--style` limits the styles used. In minor keys the default picks techno over house. Writes `tracks/`, `playlist.m3u`, `PLAYLIST.md` and with `--mix` a continuous `mix.wav` with 6-second crossfades. All tracks are at -14 LUFS.

## blend

```bash
rea-audio blend out/a out/b out/c [-o out/blend] [--form N] [--tempo-from N] [--key "A minor"] [--style S]... [--seed 1] [--mp3]
```

One new track from several references. The form and energy curve come from one source (`--form`, default the one with the most repeated sections); the tempo from one (`--tempo-from`, default the form source); every distinct section gets a progression drawn from all sources, carried by scale degree into the target key (`--key`, default the form source's). Progressions that sit on a single chord are skipped when moving ones exist. `VARIATION.md` ends with a Blend section saying which source gave what. Correct each source's key with `apply-review` first if it is wrong, since progressions are carried by degree.

## diverge

`--diverge 0…1` on `vary`, `blend` and `playlist` sets how far the new music moves from its source. 0 keeps the form, bar counts, chords, key and tempo. From 0.3 the key moves to a Camelot neighbour, chords are swapped for neighbours a third away more often, and the tempo drifts by up to a few percent. From 0.5 the middle of the form is reshaped: sections swap places, some are dropped, resized or doubled (never more than twice in a row of the same material), and the first and last sections stay. From 0.85 major and minor flip. `VARIATION.md` lists every change, and the same seed gives the same result.

## How arrangements develop

Every render develops rather than loops: 8-bar phrases end in a fill or a kick drop; every 16 bars the hat pattern, stab rhythm, bass lift and arpeggio shape change (up, down, up-down, a three-note figure that runs against the beat, or a random walk); the filter on stabs, arpeggios and acid opens across each section; a section noticeably louder than the one before gets a 4-bar riser, a kick-free last bar and a crash on the drop; in techno and melodic, sections clearly quieter than the track's usual level become breakdowns (no kick or bass, long pads); in the first section layers enter one at a time. Techno adds a 303-style acid line whose pattern mutates every 8 bars. With `--diverge` at 0.5 or more, quiet sections are never dropped, and if none is left in the middle, an 8-bar breakdown is added. The eval renders its test tracks without development (`arrange(..., develop=False)`) and with a fixed set of five styles, so its answer key stays exact and its numbers stay comparable.

## Techno harmony

`techno` writes harmony the way the genre does: one chord per 4 bars (2 in loud sections), snapped to a small palette near home (minor: i, ♭VI, ♭VII, iv, ♭III; major: I, IV, V, vi), every section starting on the home chord. Stabs are a triad with the octave on top, moved in parallel and kept low (a minor 7th would hold the relative major and an add-9 leans to the minor fifth, and both blur the key). Acid notes are snapped to the scale. A blend in B minor reads back from its own analysis as B minor at 0.95.

## Hook, builds and groove (techno)

Each techno track gets one hook: four to six notes on a bar of 16ths, mostly off the beat, from the tonic and a few intervals near it (the minor second gives a phrygian bite). It returns as written at each section, drifts by one small change every 8 bars (a note moved a 16th, one interval changed, the last note an octave up or down) and in breakdowns plays slow and long. Before a drop a high-pass filter rises over the riser bars and drains the low end, and the full mix returns on the drop. The clap is on 2 and 4 with a light shuffle; the mix is narrowed (width 0.5) and kept fairly dry, as club techno is.

## Groove from the sources

`blend` measures each source's drum pattern once (`groove.json` beside its package: for each 16th of the bar, how often kick, clap and hat land there and how hard) and plays the sources' off-beat hat pattern in place of the style's. Only the hats transfer: on the beat the kick bleeds into every band, so kick and clap readings there are not clean enough to copy, and measured micro-timing turned out to be detector latency, not feel, so none is applied. The blend's VARIATION.md lists the hat positions used.

## Impact (techno)

Techno hits through contrast, so a drop is earned: the last two bars of a build roll the clap in 8ths, then 16ths, then 32nds, rising; the beat before the drop is silent; the drop lands with a crash and a boom (a distorted sine diving from 110 to 38 Hz). Long peak sections strip to kick and bass for two bars every 16 and come back with a crash, and some phrases end in a stutter of their last beat. In the climax section the hook jumps an octave in its second half.

## Moving harmony and colour (techno)

Held vamps sound like loops, so techno sections now move. Each section label owns a progression in the
language of melodic techno (the root flipping major/minor, a major V, the ♭VI–♭VII–♭III–i run); louder
sections change chord every two bars, quiet ones every four, and a returning section turns its last
chord differently each visit. Breakdowns go cinematic (i–♭VI–♭III–♭VII) sung by a synthesized "ah"
choir; a bell sings the hook slowly over the intro; in the second half of long peaks the hook is
re-phrased every three 16ths against the beat; in the climax a lead answers the hook upside down.
Melodic techno gets the impact, choir and bell intro too.

## Each track its own sound

Techno and melodic tracks draw a sound signature from their seed: kick tuning, decay, drive and click,
hat brightness and length, bass tone, the hook's voice, how bright the mix is, how much room and rumble,
and which parts lead. After every breakdown the track returns changed (kick retuned, hats and bass
recoloured). `blend --tempo` sets the BPM. Three blends with different seeds, keys and form sources
measured 55–84% alike (timbre, pitch-class profile, spectral texture); the four reference tracks measure
44–86% against each other, and three blends sharing one seed measured 93–99%.

## Drums and master fitted to the references

`blend` reads each source's `drumkit.json` (written by the drum lab, `rea_audio/drumlab.py`: the kick, clap
and hat measured from the source's drums stem as band energy over time, and our synthesized drums fitted to
them, plus a drum-bus EQ and clipper fitted to the stem's balance and crest factor). A new track mixes the
sources' kits in seed-drawn proportions, so every track has its own drums, all close to real ones.
The master is fitted the same way (`rea_audio/master.py`): an EQ toward the sources' average long-term
spectrum (at most ±6 dB a band) and gain into a soft clipper until the sources' average loudness.
Measured on three blends against the four references: average spectral gap 1.5–3.3 dB a band (was 7.3),
loudness −10.4 LUFS (references −7.5 to −12.0; was −14).

## Engines: our plan, their audio

`rea-audio generate SOURCES --engine elevenlabs|acestep` builds the same plan as `blend` (form and energy,
progressions, key, tempo) and turns it into a music engine's input: for ElevenLabs a `music_v2_5`
composition plan (one chunk per section, 3–120 s each, at most 30 chunks and 10 minutes; styles from the
style and each section's role, which is read from the energy curve: intro, build, drop, groove, breakdown,
outro; chords spelled in the key), for ACE-Step tags and a structure sheet. Styles describe sound only,
never artists or songs. It is a dry run that prints the plan and an estimated cost until `--send`; with
`--send` (needs `ELEVENLABS_API_KEY`) the audio comes back and is mastered to the references.
