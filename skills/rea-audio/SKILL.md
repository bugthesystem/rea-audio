---
name: rea-audio
description: Break down music, speech, podcasts, sound effects, and mixed audio into an evidence-based AUDIO.md report.
---

# Audio breakdown

1. Run `rea-audio <input> -o <output>` to create the measured starting point.
   The command requires FFmpeg and ffprobe. It does not interpret audio.
2. If you have access to audio playback or a suitable audio model, listen to
   the source and annotate relevant sections of the report. Otherwise, state
   that listening-based analysis is unavailable; do not infer it from levels.
3. Describe the audible structure and timestamps. For speech, include a
   transcript and speaker turns only where discernible. For music, describe
   instrumentation, rhythm, arrangement and production where audible. For
   sound effects, describe events, ambience and timing. Omit irrelevant
   sections or mark them not applicable.
4. Distinguish observation from inference. Mark uncertain identifications,
   unintelligible speech and unknown production methods explicitly. Do not
   assert that audio is AI-generated, identify people, or claim a particular
   tool was used without reliable evidence. Do not fabricate timestamps.
5. Add practical reconstruction notes based on the audible evidence and
   identify missing information. Keep the original measured timeline intact.
