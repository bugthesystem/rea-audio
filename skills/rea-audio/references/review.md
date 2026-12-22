# Listening review

`rea-audio review out/<name>` writes:

- `review_tasks.json`: `instructions`, then tasks. `priority: high` tasks (tempo octave, key, content type) come first. Section tasks carry the tool's label, role, energy and chords, and a `listen` command that plays just that section.
- `review_answers.json`: the template. It is never overwritten once it exists.

## Filling the answers

| Field | What to write |
|---|---|
| `summary` | One or two sentences a listener would agree with |
| `kind` | `music`, `speech`, `podcast`, `speech over music`, `sound effects`, `ambience`, `mixed` |
| `tempo` | Only if the tool is wrong (usually half or double); tap along for 8 bars |
| `key` | Only if sure: `"A minor"`, `"C# major"` (sharps) |
| `genre`, `mood` | Short words |
| `sections[]` | Per id: `label` (same letter = same material), `role` (intro, verse, pre-chorus, chorus, drop, bridge, breakdown, outro), `instruments`, `vocals`, `notes` |
| `speech[]` | `start`, `speaker`, `text` |
| `sound_effects[]` | `start`, `what` |
| `production` | `vocals`, `mix`, `space`, `processing` |
| `provenance` | `verdict` (`human-performed`, `ai-generated`, `sample-based`, `synthesized`, `mixed`, `unknown`) and `evidence` (what you heard or saw: artifacts, credits, timing, mix) |
| `reconstruction` | How you would rebuild it: instruments, sounds, arrangement, mix targets |
| `uncertainties` | What you could not settle |

Blank fields change nothing. Then run `rea-audio apply-review out/<name> --by <name>`: it validates, merges, rewrites the package, and prints what changed. Tempo and key corrections also change what `vary` uses.

## Without hearing

If you cannot listen, do not fill instruments, vocals, lyrics or provenance. Say so to the user, and suggest `--speech` for words or a listening-capable agent for the rest.

## Tool limits worth knowing

- Tempo can be read at half or double speed; the alternative is in the card's open questions.
- Chords are major and minor triads; sevenths read as their triad; songs with little harmony read as one chord.
- Section labels come from repetition of harmony and timbre. On real songs with vocals the tool often gives every section its own letter; correct the labels from listening.
