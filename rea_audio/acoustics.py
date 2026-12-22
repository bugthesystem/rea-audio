"""Optional adapters: models that need extra installs. Each fails soft with an install hint."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from .media import AnalysisError


class OptionalAnalysisError(AnalysisError):
    pass


def run_checked(command):
    try:
        return subprocess.run(command, capture_output=True, check=True, encoding="utf-8", errors="replace",
                              env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    except FileNotFoundError as exc:
        raise OptionalAnalysisError("Required executable was not found") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "analysis failed").strip()
        raise OptionalAnalysisError(detail) from exc


def render_images(path, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    waveform = out_dir / "waveform.png"
    spectrogram = out_dir / "spectrogram.png"
    run_checked(["ffmpeg", "-nostdin", "-y", "-i", str(path), "-lavfi", "showwavespic=s=1600x300:split_channels=1:colors=0x5b8def|0xe07a5f", "-frames:v", "1", str(waveform)])
    run_checked(["ffmpeg", "-nostdin", "-y", "-i", str(path), "-lavfi", "showspectrumpic=s=1600x600:legend=1:color=rainbow", "-frames:v", "1", str(spectrogram)])
    return {"waveform": str(waveform), "spectrogram": str(spectrogram)}


def transcribe(path, model="small", language=None, device="auto", output_dir=None):
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise OptionalAnalysisError(f"Install speech support: {sys.executable} -m pip install faster-whisper") from exc
    try:
        if device == "auto":
            try:
                model_instance = WhisperModel(model, device="cuda", compute_type="float16")
            except Exception:
                model_instance = WhisperModel(model, device="cpu", compute_type="int8")
        elif device == "cpu":
            model_instance = WhisperModel(model, device="cpu", compute_type="int8")
        else:
            model_instance = WhisperModel(model, device=device)
        segments, info = model_instance.transcribe(str(path), language=language, vad_filter=True)
        rows = []
        for segment in segments:
            words = []
            for word in getattr(segment, "words", None) or []:
                words.append({"start": round(word.start, 3), "end": round(word.end, 3), "text": word.word.strip(), "probability": round(float(word.probability), 3)})
            rows.append({
                "start": round(segment.start, 3),
                "end": round(segment.end, 3),
                "text": segment.text.strip(),
                "avg_logprob": round(float(segment.avg_logprob), 4),
                "words": words,
            })
        result = {
            "language": info.language,
            "language_probability": round(float(info.language_probability), 3),
            "duration": round(float(info.duration), 3),
            "model": model,
            "segments": rows,
        }
        if output_dir:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "transcript.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            (out / "transcript.txt").write_text("\n".join(f"{row['start']:7.3f}-{row['end']:7.3f}  {row['text']}" for row in rows) + "\n", encoding="utf-8")
        return result
    except OptionalAnalysisError:
        raise
    except Exception as exc:
        raise OptionalAnalysisError(f"Speech transcription failed: {exc}") from exc


def event_tags(path, window=10.0, model="MIT/ast-finetuned-audioset-10-10-0.4593"):
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise OptionalAnalysisError(f"Install event support: {sys.executable} -m pip install transformers torch") from exc
    try:
        classifier = pipeline("audio-classification", model=model)
        output = classifier(str(path), top_k=5, chunk_length_s=window, stride_length_s=window / 2)
        if isinstance(output, list) and output and isinstance(output[0], list):
            rows = []
            for chunk in output:
                rows.extend(chunk)
            return {"model": model, "labels": rows[:100]}
        return {"model": model, "labels": output[:100]}
    except Exception as exc:
        raise OptionalAnalysisError(f"Sound event analysis failed: {exc}") from exc


def diarize(path, hf_token=None):
    try:
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise OptionalAnalysisError(f"Install diarization support: {sys.executable} -m pip install pyannote.audio") from exc
    try:
        pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=hf_token)
        annotation = pipeline(str(path))
        turns = []
        for turn, _, speaker in annotation.itertracks(yield_label=True):
            turns.append({"start": round(float(turn.start), 3), "end": round(float(turn.end), 3), "speaker": speaker})
        return {"model": "pyannote/speaker-diarization-3.1", "turns": turns}
    except Exception as exc:
        raise OptionalAnalysisError(f"Speaker diarization failed: {exc}") from exc


def stems(path, out_dir, model="htdemucs"):
    """Separate drums, bass, vocals and other with demucs (on the Apple GPU when there is one)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = []
    try:
        import torch
        if torch.backends.mps.is_available():
            device = ["-d", "mps"]
    except ImportError:
        pass
    # Demucs reads an MP3 with the encoder's padding still on, which makes every stem about 25 ms late.
    # Give it the audio as rea-audio decodes it, so stems and measurements share one clock.
    try:
        with tempfile.TemporaryDirectory() as tmp:
            aligned = Path(tmp) / f"{Path(path).stem}.wav"
            run_checked(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0", "-vn", "-ac", "2",
                         "-ar", "44100", "-c:a", "pcm_f32le", str(aligned)])
            run_checked([sys.executable, "-m", "demucs", "-n", model, *device, "-o", str(out_dir), str(aligned)])
    except OptionalAnalysisError as exc:
        if "No module named demucs" in str(exc):
            raise OptionalAnalysisError(f"Install stem support: {sys.executable} -m pip install demucs") from exc
        raise
    wavs = sorted(out_dir.rglob("*.wav"))
    return {"model": model, "stem_files": [str(path) for path in wavs]}
