"""Revise a finished track with ElevenLabs Music: redo one passage and keep the rest, make a new take in the
track's own sound, or split it into stems. Uses your own ELEVENLABS_API_KEY; every request is shown first
and nothing is sent without `send=True`. Upload only audio you have the rights to: ElevenLabs screens
uploads for copyright and still charges for refused ones."""
import io
import json
import os
import urllib.request
import uuid
import zipfile
from pathlib import Path

from . import engines, media
from .media import AnalysisError

API = "https://api.elevenlabs.io/v1/music"
REFERENCE_MS = 30000  # how much of the track guides a new take


def seconds(text):
    """'95', '1:35' or '1:35.5' as seconds."""
    minutes, _, rest = str(text).rpartition(":")
    return float(minutes or 0) * 60 + float(rest)


def length_ms(audio):
    stream, fmt = media.probe(audio)
    return int(float(stream.get("duration") or fmt.get("duration")) * 1000)


def redo_plan(song_id, total_ms, start_ms, end_ms, styles, text=""):
    """The track as it is up to start, a new passage in its sound, then the track again from end."""
    if not 0 <= start_ms < end_ms <= total_ms:
        raise AnalysisError(f"the passage must lie inside the track (0 to {total_ms / 1000:.0f} s)")
    if not 3000 <= end_ms - start_ms <= 120000:
        raise AnalysisError("ElevenLabs redoes 3 to 120 seconds at a time")
    keep = lambda a, b: {"song_id": song_id, "range": {"start_ms": a, "end_ms": b}}

    def kept(a, b):  # the engine takes at most 120 s a chunk
        n = -(-(b - a) // 120000)
        return [keep(a + (b - a) * i // n, a + (b - a) * (i + 1) // n) for i in range(n)]
    near = (max(0, start_ms - REFERENCE_MS), start_ms) if start_ms else (end_ms, min(total_ms, end_ms + REFERENCE_MS))
    chunks = kept(0, start_ms) if start_ms >= 3000 else []
    chunks.append({"text": text or "[Section]", "duration_ms": end_ms - start_ms, "positive_styles": styles,
                   "negative_styles": engines.VOICES, "conditioning_ref": keep(*near), "condition_strength": "high"})
    if total_ms - end_ms >= 3000:
        chunks += kept(end_ms, total_ms)
    return {"model_id": "music_v2_5", "composition_plan": {"chunks": chunks}}


def take_plan(song_id, total_ms, styles, strength="medium", start_ms=0):
    """A new take as long as the track, guided by 30 s of it, with styles of your own on top."""
    parts = -(-total_ms // 120000)
    chunks = [{"text": "[Section]", "duration_ms": total_ms // parts, "positive_styles": styles if i == 0 else [],
               "negative_styles": engines.VOICES} for i in range(parts)]
    chunks[0]["conditioning_ref"] = {"song_id": song_id, "range": {"start_ms": start_ms,
                                                                   "end_ms": min(total_ms, start_ms + REFERENCE_MS)}}
    chunks[0]["condition_strength"] = strength
    return {"model_id": "music_v2_5", "composition_plan": {"chunks": chunks}}


def cost(minutes_uploaded, minutes_made):
    """Uploads are billed like a generation of the same length."""
    usd = (minutes_uploaded + minutes_made) * engines.PRICE_PER_MINUTE
    return {"minutes": round(minutes_uploaded + minutes_made, 2), "usd_estimate": round(usd, 2)}


def _key():
    key = os.environ.get("ELEVENLABS_API_KEY")
    if not key:
        raise AnalysisError("set ELEVENLABS_API_KEY (in the environment or a .env file) to use ElevenLabs")
    return key


def _multipart(path, audio, fields):
    boundary = uuid.uuid4().hex
    body = io.BytesIO()
    for name, value in fields.items():
        body.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    body.write(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{Path(audio).name}"\r\n'
               f"Content-Type: application/octet-stream\r\n\r\n".encode())
    body.write(Path(audio).read_bytes())
    body.write(f"\r\n--{boundary}--\r\n".encode())
    request = urllib.request.Request(f"{API}/{path}", data=body.getvalue(), method="POST",
                                     headers={"xi-api-key": _key(), "Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(request, timeout=900) as response:
        return response.read(), dict(response.headers)


def upload(audio):
    """Upload a track for ElevenLabs to build on; returns its song id."""
    data, _ = _multipart("upload", audio, {"extract_composition_plan": "music_v2_5"})
    answer = json.loads(data)
    return answer["song_id"], answer.get("composition_plan")


def stems(audio, out_dir, output_format="mp3_44100_128"):
    """The track split into stems by ElevenLabs, unpacked into out_dir."""
    data, _ = _multipart(f"stem-separation?output_format={output_format}", audio, {})
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        archive.extractall(out)
    return sorted(p for p in out.rglob("*") if p.is_file())


def send(body, out_path):
    return engines.send_elevenlabs(body, out_path, api_key=_key())
