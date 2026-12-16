# Analysis of rea-video

This document records the architectural patterns reused in rea-audio after
reviewing the public [rea-video](https://github.com/JuneYaooo/rea-video)
repository.

## Reused patterns

- **Agent-first CLI:** a command creates a breakdown package; an agent or model
  fills only domains it can reliably observe.
- **Local-first measurements:** decoding and feature extraction run locally.
  External models are optional and failures do not invalidate local artifacts.
- **Human and machine outputs:** Markdown/HTML is for readers; JSON and structured
  files are for agents and downstream tools.
- **Evidence and uncertainty:** every interpretation is separate from a
  deterministic measurement and low-confidence findings stay marked as uncertain.
- **Review workflow:** machine results can produce review tasks, agent answers
  can be merged, and the final report is regenerated.
- **Plugin surfaces:** the workflow is exposed as a repository skill and can be
  packaged for agent-specific marketplaces.
- **Reconstruction:** identification is not the end state; the report should
  describe repeatable inputs and tools for rebuilding the audio.

## Rea-audio command layers

1. `probe` verifies that the input has an audio stream and records source metadata.
2. `measure` decodes to mono 16 kHz PCM locally for repeatable level windows.
3. `report` writes `AUDIO.md` and optional `AUDIO.json`.
4. A listening-capable agent or model reviews the source against the measured
   timeline and adds structured observations.
5. A future merge/review command should regenerate both reports without replacing
   the original evidence.

## Scope

This initial implementation deliberately does not claim transcription,
speaker identification, instrument detection, music structure, tempo, source
separation or provenance. Those require listening-capable models or dedicated
offline libraries and should be reported with explicit confidence and evidence.
