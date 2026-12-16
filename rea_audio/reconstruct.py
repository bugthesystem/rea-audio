"""Editable reconstruction plans and rendering from user-supplied audio."""

import json
import math
import os
import subprocess
import tempfile
from pathlib import Path


class PlanError(ValueError):
    pass


def number(value, name, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PlanError(f"{name} must be a number")
    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise PlanError(f"{name} must be between {minimum} and {maximum}")
    return float(value)


def make_plan(analysis):
    if not isinstance(analysis, dict):
        raise PlanError("analysis must be a JSON object")
    duration = number(analysis.get("duration"), "duration", 0.001, 86400)
    review = analysis.get("review") or {}
    if not isinstance(review, dict):
        raise PlanError("review must be an object")
    tracks = review.get("tracks")
    if tracks is None:
        tracks = [{"description": "Provide a replacement recording or build tracks from a listening review.",
                   "start": 0, "duration": duration}]
    if not isinstance(tracks, list) or not tracks:
        raise PlanError("review.tracks must be a non-empty list")
    clips = []
    for i, track in enumerate(tracks, 1):
        if not isinstance(track, dict):
            raise PlanError(f"review.tracks[{i - 1}] must be an object")
        start = number(track.get("start"), f"track {i} start", 0, duration)
        length = number(track.get("duration"), f"track {i} duration", 0.001, duration)
        if start + length > duration + 0.001:
            raise PlanError(f"track {i} exceeds the analysis duration")
        description = track.get("description", "")
        if not isinstance(description, str):
            raise PlanError(f"track {i} description must be text")
        clips.append({"description": description, "file": "", "start": start,
                      "duration": length, "source_offset": 0, "gain_db": 0})
    return {"version": 1, "source_sha256": analysis.get("sha256"),
            "duration": duration, "tracks": clips}


def read_json(path):
    try:
        with Path(path).open(encoding="utf-8") as file:
            return json.load(file)
    except (OSError, ValueError) as exc:
        raise PlanError(f"cannot read {path}: {exc}") from exc


def write_plan(analysis_path, output):
    plan = make_plan(read_json(analysis_path))
    with Path(output).open("x", encoding="utf-8") as file:
        json.dump(plan, file, ensure_ascii=False, indent=2)
        file.write("\n")


def source_duration(source):
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
             "stream=duration:format=duration", "-of", "json", "-i", str(source)],
            capture_output=True, text=True, check=True,
        )
    except FileNotFoundError as exc:
        raise PlanError("ffprobe not found; install FFmpeg") from exc
    except subprocess.CalledProcessError as exc:
        raise PlanError(f"ffprobe failed for {source}: {exc.stderr.strip()}") from exc
    try:
        data = json.loads(result.stdout)
        streams = data["streams"]
        if not streams:
            raise PlanError(f"no audio stream in {source}")
        candidates = (streams[0].get("duration"), data.get("format", {}).get("duration"))
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise PlanError(f"cannot determine audio duration for {source}") from exc
    for candidate in candidates:
        try:
            value = float(candidate)
        except (ValueError, TypeError):
            continue
        if math.isfinite(value) and value > 0:
            return value
    raise PlanError(f"cannot determine audio duration for {source}")


def render(plan_path, output):
    plan_path = Path(plan_path)
    output = Path(output)
    plan = read_json(plan_path)
    if not isinstance(plan, dict) or plan.get("version") != 1:
        raise PlanError("expected a version 1 reconstruction plan")
    duration = number(plan.get("duration"), "duration", 0.001, 86400)
    tracks = plan.get("tracks")
    if not isinstance(tracks, list) or not tracks or len(tracks) > 128:
        raise PlanError("plan must contain 1 to 128 tracks")
    if output.suffix.lower() != ".wav":
        raise PlanError("output must be a .wav file")
    if output.exists():
        raise PlanError(f"output already exists: {output}")

    args = ["ffmpeg", "-nostdin", "-v", "error"]
    filters = []
    for i, track in enumerate(tracks):
        if not isinstance(track, dict):
            raise PlanError(f"track {i + 1} must be an object")
        name = track.get("file")
        if not isinstance(name, str) or not name.strip():
            raise PlanError(f"track {i + 1} needs an audio file")
        source = Path(name).expanduser()
        if not source.is_absolute():
            source = plan_path.parent / source
        if not source.is_file():
            raise PlanError(f"track {i + 1} file not found: {source}")
        if source.resolve() == output.resolve():
            raise PlanError("output cannot overwrite a track")
        start = number(track.get("start"), f"track {i + 1} start", 0, duration)
        length = number(track.get("duration"), f"track {i + 1} duration", 0.001, duration)
        offset = number(track.get("source_offset", 0), f"track {i + 1} source_offset", 0, 86400)
        gain = number(track.get("gain_db", 0), f"track {i + 1} gain_db", -60, 12)
        if start + length > duration + 0.001:
            raise PlanError(f"track {i + 1} exceeds the plan duration")
        if offset + length > source_duration(source) + 0.02:
            raise PlanError(f"track {i + 1} extends beyond its source audio")
        args.extend(["-i", str(source)])
        delay_samples = round(start * 48000)
        filters.append(
            f"[{i}:a:0]atrim=start={offset}:duration={length},asetpts=PTS-STARTPTS,"
            f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"volume={gain}dB,adelay={delay_samples}S:all=1[t{i}]"
        )
    inputs = "".join(f"[t{i}]" for i in range(len(tracks)))
    filters.append(f"{inputs}amix=inputs={len(tracks)}:duration=longest:normalize=0,"
                   f"apad,atrim=duration={duration}[mix]")
    args.extend(["-filter_complex", ";".join(filters), "-map", "[mix]",
                 "-c:a", "pcm_f32le", "-f", "wav"])
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(prefix=".rea-audio-", suffix=".wav",
                                         dir=output.parent, delete=False) as file:
            temp = Path(file.name)
        result = subprocess.run([*args, "-y", str(temp)], capture_output=True, text=True)
        if result.returncode:
            raise PlanError(f"ffmpeg failed: {result.stderr.strip()}")
        os.link(temp, output)
    except FileNotFoundError as exc:
        raise PlanError("ffmpeg not found; install FFmpeg") from exc
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
