---
name: rea-audio
description: Break down music, speech, podcasts, sound effects, and mixed audio into an evidence-based AUDIO.md report.
---

# Audio breakdown

1. Run `rea-audio decompose <input> -o <new-directory>` to create the
   measured report, analysis JSON and editable reconstruction plan. Use
   `--transcribe` for optional local speech recognition.
2. Read `AUDIO.json` for measured metadata, timeline windows and silence spans.
   Read `AUDIO.md` for the report structure. Do not infer speech or instruments
   from level measurements.
3. If you can play or listen to the source, review it section by section.
   If you can only analyze a segment, state the unreviewed range.
4. For every category, preserve timestamped evidence:
   - **Speech:** transcript, speaker turns, language, prosody, transcription uncertainty.
   - **Music:** section, tempo range, time signature, key or mode if supported,
     instrument/voice roles, arrangement, dynamics and mixing observations.
   - **Podcasts/dialogue:** speakers, turn-taking, pauses, room tone, editing.
   - **Sound effects:** audible event, timestamp, source plausibility and role.
   - **Ambience:** room, outdoor, crowd, weather, mechanical and spatial cues.
   - **Production:** performance, recording quality, editing, processing,
     stereo field, compression/limiting, artificial or synthesized cues.
   - **Provenance:** only claim AI, sampled, live, stock or specific tool
     origins when the evidence supports it.
5. Use separate fields for confirmed observations, probable inferences and
   unknowns. Never hallucinate missing transcripts, timestamps or tools.
6. Finish with reconstruction inputs: reference stems, voice or speaker needs,
   instrument/midi or score needs, SFX/ambience references, mix targets and
   material that must be supplied by the user.
7. Put timed `tracks` with `description`, `start` and `duration` in a review
   JSON and pass it to `decompose --review`. Add authorized replacement audio
   paths to the resulting `plan.json`, then run `rea-audio render <plan.json>
   -o <remake.wav>`. If materials are missing, report them; do not claim a
   reconstruction was rendered. Rendering mixes supplied files only.
