# rea-audio: notes for agents

- First use: run `bash scripts/install_skill.sh` (installs the CLI and links the skill into the agent folders you have; needs FFmpeg and Python ≥ 3.10), then `rea-audio --help`.
- When a user wants a track broken down, asks what tempo, key, chords or form it has, wants new versions or a playlist, **read `skills/rea-audio/SKILL.md` first** and follow it.
- Layout:
  - `skills/rea-audio/`: the skill for agents (workflow and references only, no developer docs)
  - `rea_audio/`: the CLI. `analyze.py` measures, `package.py` writes AUDIO.md, `review.py` merges listening, `compose.py` + `synth.py` + `midi.py` make music, `vary.py` makes variations and playlists, `acoustics.py` holds optional model adapters, `evaluate.py` scores the analysis
  - `docs/`: for people; `docs/audiomd.md` is the package format
  - `eval/RESULTS.md`: the current scores; rebuild with `rea-audio eval --count 30 --write eval/RESULTS.md`
- Development:
  - `pip install -e ".[dev]"`, then `python -m unittest discover -s tests`
  - After changing `analyze.py`, rerun the eval and update `eval/RESULTS.md` in the same change. Never claim a number the eval did not produce.
  - Output must stay free to use: synthesize sounds in code; do not add samples, loops or soundfonts with licences, and do not copy melodies from sources.
- Never commit keys or tokens (HF_TOKEN and the like come from the environment).
