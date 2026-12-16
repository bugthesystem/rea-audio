import json
import subprocess
import sys
from pathlib import Path


class OptionalAnalysisError(RuntimeError):
    pass


def run_checked(command):
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True)
    except FileNotFoundError as exc:
        raise OptionalAnalysisError("Required executable was not found") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "analysis failed").strip()
        raise OptionalAnalysisError(detail) from exc


def loudness(path):
    result = run_checked([
        "ffmpeg", "-nostdin", "-hide_banner", "-i", str(path),
        "-filter_complex", "ebur128=peak=true", "-f", "null", "-",
    ])
    text = result.stderr
    data = {}
    summary = text.rsplit("Summary:", 1)[-1]
    patterns = {
        "integrated_lufs": r"Integrated loudness:\s*I:\s*(-?\d+(?:\.\d+)?)\s*LUFS",
        "loudness_range_lu": r"Loudness range:\s*LRA:\s*(-?\d+(?:\.\d+)?)\s*LU",
        "true_peak_dbfs": r"True peak:\s*Peak:\s*(-?\d+(?:\.\d+)?)\s*dBTP",
    }
    import re
    for key, pattern in patterns.items():
        match = re.search(pattern, summary)
        if match:
            data[key] = float(match.group(1))
    if not data:
        match = re.search(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", text)
        if match:
            data["integrated_lufs"] = float(match.group(1))
    return data


def render_images(path, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    waveform = out_dir / "waveform.png"
    spectrogram = out_dir / "spectrogram.png"
    run_checked(["ffmpeg", "-nostdin", "-y", "-i", str(path), "-lavfi", "showwavespic=s=1600x300:colors=cyan", "-frames:v", "1", str(waveform)])
    run_checked(["ffmpeg", "-nostdin", "-y", "-i", str(path), "-lavfi", "showspectrumpic=s=1600x600:legend=1:color=rainbow", "-frames:v", "1", str(spectrogram)])
    return {"waveform": str(waveform), "spectrogram": str(spectrogram)}


def transcribe(path, model="small", language=None, device="auto", output_dir=None):
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise OptionalAnalysisError("Install speech support: pip install 'rea-audio[speech]'") from exc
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


def music(path):
    try:
        import librosa
        import numpy as np
    except ImportError as exc:
        raise OptionalAnalysisError("Install music support: pip install 'rea-audio[music]'") from exc
    try:
        y, sr = librosa.load(str(path), sr=22050, mono=True)
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
        onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time", backtrack=True)
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
        key_profile = chroma.mean(axis=1)
        keys = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
        key_index = int(np.argmax(key_profile))
        beat_times = librosa.frames_to_time(beats, sr=sr)
        return {
            "tempo_bpm": round(float(np.asarray(tempo).reshape(-1)[0]), 1),
            "key_hint": keys[key_index],
            "key_strength": round(float(key_profile[key_index] / max(float(key_profile.sum()), 1e-9)), 3),
            "beat_count": len(beat_times),
            "beats": [round(float(value), 3) for value in beat_times[:1000]],
            "onsets": [round(float(value), 3) for value in onsets[:2000]],
            "duration": round(float(librosa.get_duration(y=y, sr=sr)), 3),
        }
    except Exception as exc:
        raise OptionalAnalysisError(f"Music analysis failed: {exc}") from exc


def structure(path):
    try:
        import allin1
    except ImportError as exc:
        raise OptionalAnalysisError("Install structure support: pip install 'rea-audio[structure]'") from exc
    try:
        result = allin1.analyze(str(path))
        return {
            "bpm": float(result.bpm),
            "beats": [round(float(value), 3) for value in result.beats],
            "downbeats": [round(float(value), 3) for value in result.downbeats],
            "segments": [{"start": round(float(segment.start), 3), "end": round(float(segment.end), 3), "label": segment.label} for segment in result.segments],
        }
    except Exception as exc:
        raise OptionalAnalysisError(f"Music structure analysis failed: {exc}") from exc


def event_tags(path, window=10.0, model="MIT/ast-finetuned-audioset-10-10-0.4593"):
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise OptionalAnalysisError("Install event support: pip install 'rea-audio[events]'") from exc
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
        raise OptionalAnalysisError("Install diarization support: pip install 'rea-audio[diarization]'") from exc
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
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        result = run_checked([sys.executable, "-m", "demucs", "--two-stems", "vocal", "-n", model, "-o", str(out_dir), str(path)])
    except OptionalAnalysisError as exc:
        if "No module named demucs" in str(exc):
            raise OptionalAnalysisError("Install stem support: pip install 'rea-audio[stems]'") from exc
        raise
    wavs = sorted(out_dir.rglob("*.wav"))
    return {"model": model, "stem_files": [str(path) for path in wavs]}
