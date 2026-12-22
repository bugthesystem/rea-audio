# Setup

Needs FFmpeg (`ffmpeg` and `ffprobe` on PATH) and Python ≥ 3.10.

```bash
git clone https://github.com/bugthesystem/rea-audio && cd rea-audio
bash scripts/install_skill.sh     # installs the CLI, links this skill into ~/.claude, ~/.codex, ~/.agents, ~/.gemini
rea-audio --help
```

The core needs only numpy. Optional adapters add models; install only what the user needs:

| Flag | Install | Notes |
|---|---|---|
| `--speech` | `pip install 'rea-audio[speech]'` | faster-whisper; downloads a model on first use; `--language en` to skip detection |
| `--diarize` | `pip install 'rea-audio[diarization]'` | pyannote; needs a Hugging Face token in `HF_TOKEN` and the model's terms accepted |
| `--events` | `pip install 'rea-audio[events]'` | AudioSet tags (MIT AST model), several hundred MB |
| `--stems` | `pip install 'rea-audio[stems]'` (PyTorch + demucs, about 2-3 GB) | demucs drums, bass, vocals and other into `stems/`; `replay` and `blend` then measure each part on its own stem. About 30 s a track on an Apple GPU |

If an adapter fails, the breakdown still completes and `AUDIO.md` lists why under open questions.
