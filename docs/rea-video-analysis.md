# What rea-audio takes from rea-video

rea-audio is shaped after [rea-video](https://github.com/JuneYaooo/rea-video), so the two read as a pair.

| rea-video | rea-audio |
|---|---|
| `decompose` → `VIDEO.md` + `video/*.md` + `breakdown.json` + report | `decompose` → `AUDIO.md` + `audio/*.md` + `breakdown.json` + `report.md` |
| Card, overview, map, one file per topic; `~` marks inferred keys | Same layering and the same `~` convention ([audiomd.md](audiomd.md)) |
| `review` / `apply-review` merge an agent's visual review | `review` / `apply-review` merge a listening review |
| `summary`, `eval` with `eval/RESULTS.md` | `summary`, `eval` with `eval/RESULTS.md` |
| Remake plan per shot (capsule-cinema, ChatCut, code) | `vary` and `playlist`: new music on the skeleton, synthesized in code |
| Skill + references, `AGENTS.md`, `scripts/install_skill.sh`, Claude Code / Codex / agents plugin manifests | The same set |

Where they differ: rea-video's remakes call paid video models after a dry run, while rea-audio's default engine is local and free and its output carries no sample licences. Hosted music models could be added later as optional engines, with a dry run and a cost confirmation first, and each track would record the engine's licence terms.
