"""Probe and decode audio with FFmpeg."""

import hashlib
import json
import subprocess

import numpy as np


class AnalysisError(Exception):
    pass


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe(path):
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=codec_name,sample_rate,channels,channel_layout,duration,bit_rate",
                "-show_entries", "format=format_name,duration,bit_rate,tags",
                "-of", "json", "-i", str(path),
            ],
            capture_output=True, text=True, check=True,
        )
    except FileNotFoundError as exc:
        raise AnalysisError("ffprobe not found; install FFmpeg and add it to PATH") from exc
    except subprocess.CalledProcessError as exc:
        raise AnalysisError(f"ffprobe failed: {exc.stderr.strip()}") from exc
    try:
        data = json.loads(result.stdout)
        streams = data["streams"]
    except (ValueError, KeyError) as exc:
        raise AnalysisError("ffprobe returned invalid metadata") from exc
    if not streams:
        raise AnalysisError("the input contains no audio stream")
    return streams[0], data.get("format", {})


def decode(path, sr, channels=1):
    """Decode the first audio stream to float32, shape (channels, samples)."""
    try:
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0", "-vn",
             "-ac", str(channels), "-rematrix_maxval", "1",  # folding to mono must not add 3 dB
             "-ar", str(sr), "-f", "f32le", "pipe:1"],
            capture_output=True, check=True,
        )
    except FileNotFoundError as exc:
        raise AnalysisError("ffmpeg not found; install FFmpeg and add it to PATH") from exc
    except subprocess.CalledProcessError as exc:
        raise AnalysisError(f"ffmpeg failed: {exc.stderr.decode('utf-8', 'replace').strip()}") from exc
    samples = np.frombuffer(result.stdout, dtype="<f4")
    if not samples.size:
        raise AnalysisError("the audio stream contains no decoded samples")
    return samples.reshape(-1, channels).T.astype(np.float32)


def loudness(path):
    """EBU R128 integrated loudness, loudness range and true peak via FFmpeg."""
    import re
    try:
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-i", str(path), "-map", "0:a:0",
             "-af", "ebur128=peak=true", "-f", "null", "-"],
            capture_output=True, text=True, check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {}
    summary = result.stderr.rsplit("Summary:", 1)[-1]
    out = {}
    for key, pattern in {
        "integrated_lufs": r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS",
        "loudness_range_lu": r"LRA:\s*(-?\d+(?:\.\d+)?)\s*LU",
        "true_peak_dbtp": r"Peak:\s*(-?\d+(?:\.\d+)?)\s*dB(?:FS|TP)",
    }.items():
        match = re.search(pattern, summary)
        if match:
            out[key] = float(match.group(1))
    return out
