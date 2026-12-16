import argparse
import array
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

SAMPLE_RATE = 16000
WINDOW_SECONDS = 10


class AnalysisError(Exception):
    pass


def dbfs(value):
    return "-inf" if value == 0 else f"{20 * math.log10(value / 32768):.1f}"


def timestamp(seconds):
    minutes, seconds = divmod(seconds, 60)
    return f"{int(minutes):02d}:{seconds:06.3f}"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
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


def measure(path, window_seconds=WINDOW_SECONDS):
    windows = []
    total_samples = 0
    total_squares = 0
    total_peak = 0
    if not math.isfinite(window_seconds) or not 1 <= window_seconds <= 3600:
        raise AnalysisError("--window must be between 1 and 3600 seconds")
    read_size = int(round(SAMPLE_RATE * window_seconds)) * 2
    with tempfile.TemporaryFile() as errors:
        try:
            process = subprocess.Popen(
                [
                    "ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
                    "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
                    "-f", "s16le", "pipe:1",
                ],
                stdout=subprocess.PIPE, stderr=errors,
            )
        except FileNotFoundError as exc:
            raise AnalysisError("ffmpeg not found; install FFmpeg and add it to PATH") from exc

        assert process.stdout is not None
        with process.stdout:
            while True:
                data = process.stdout.read(read_size)
                if not data:
                    break
                if len(data) % 2:
                    process.kill()
                    process.wait()
                    raise AnalysisError("ffmpeg returned incomplete PCM samples")
                samples = array.array("h")
                samples.frombytes(data)
                if sys.byteorder != "little":
                    samples.byteswap()
                count = len(samples)
                squares = sum(sample * sample for sample in samples)
                peak = max(abs(sample) for sample in samples)
                start = total_samples / SAMPLE_RATE
                total_samples += count
                total_squares += squares
                total_peak = max(total_peak, peak)
                windows.append((start, total_samples / SAMPLE_RATE, math.sqrt(squares / count), peak))
        return_code = process.wait()
        if return_code:
            errors.seek(0)
            detail = errors.read().decode("utf-8", errors="replace").strip()
            raise AnalysisError(f"ffmpeg failed: {detail}")

    if not total_samples:
        raise AnalysisError("the audio stream contains no decoded samples")
    return windows, total_samples / SAMPLE_RATE, math.sqrt(total_squares / total_samples), total_peak


def silence_spans(windows, threshold_db=-50.0):
    spans = []
    start = None
    for window_start, window_end, rms, _ in windows:
        rms_db = -999.0 if rms == 0 else 20 * math.log10(rms / 32768)
        silent = rms_db < threshold_db
        if silent and start is None:
            start = window_start
        if not silent and start is not None:
            spans.append((start, window_start))
            start = None
    if start is not None:
        spans.append((start, windows[-1][1]))
    return spans


def render_review(review):
    if not isinstance(review, dict) or not review:
        return ["Listening review: not provided."]
    lines = []
    labels = [
        ("summary", "Summary"),
        ("structure", "Structure"),
        ("speech", "Speech"),
        ("music", "Music"),
        ("sound_effects", "Sound effects"),
        ("production", "Production"),
        ("reconstruction", "Reconstruction"),
        ("uncertainties", "Uncertainties"),
    ]
    for key, label in labels:
        value = review.get(key)
        if value in (None, "", [], {}):
            continue
        lines.append(f"### {label}")
        if isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    item = dict(item)
                    start = item.pop("start", None)
                    text = item.pop("text", item.pop("description", json.dumps(item, ensure_ascii=False)))
                    try:
                        prefix = f"{timestamp(float(start))}: " if start is not None else ""
                    except (TypeError, ValueError):
                        prefix = ""
                    lines.append(f"- {prefix}{text}")
                else:
                    lines.append(f"- {item}")
        elif isinstance(value, dict):
            for name, detail in value.items():
                lines.append(f"- **{name}:** {detail}")
        else:
            lines.append(str(value))
    return lines


def report(path, stream, container, measurements, window_seconds, review=None):
    windows, duration, rms, peak = measurements
    name = path.name.replace("\n", " ").replace("\r", " ").replace("|", "\\|")
    silent = silence_spans(windows)
    file_format = container.get("format_name", "unknown")
    tags = container.get("tags", {}) or {}
    lines = [
        "# Audio breakdown", "",
        f"**Source:** {name}  ",
        f"**SHA-256:** `{sha256(path)}`  ",
        f"**Duration:** {timestamp(duration)}  ",
        f"**Container/format:** {file_format}  ",
        f"**Codec:** {stream.get('codec_name', 'unknown')}  ",
        f"**Original sample rate:** {stream.get('sample_rate', 'unknown')} Hz  ",
        f"**Original channels:** {stream.get('channels', 'unknown')}  ",
        f"**Channel layout:** {stream.get('channel_layout', 'unknown')}  ",
        f"**Original bitrate:** {stream.get('bit_rate') or container.get('bit_rate') or 'unknown'}  ",
        f"**Downmix RMS:** {dbfs(rms)} dBFS  ",
        f"**Downmix sample peak:** {dbfs(peak)} dBFS", "",
    ]
    if tags:
        lines.append("**Container tags:**")
        for key, value in sorted(tags.items()):
            clean = str(value).replace("\n", " ")
            lines.append(f"- {key}: {clean}")
        lines.append("")
    lines = [
        *lines,
        "Measurements use a 16 kHz mono downmix. They are not true-peak or loudness measurements.",
        f"Fixed {window_seconds}-second windows are not detected semantic or musical sections.", "",
        "## Detected silence spans", "",
    ]
    if silent:
        lines.append("| Start | End |")
        lines.append("| --- | --- |")
        for start, end in silent:
            lines.append(f"| {timestamp(start)} | {timestamp(end)} |")
    else:
        lines.append("No silence spans below -50 dBFS were detected.")
    lines.extend([
        "", "## Level timeline", "",
        "| Start | End | RMS (dBFS) | Sample peak (dBFS) |",
        "| --- | --- | ---: | ---: |",
    ])
    for start, end, window_rms, window_peak in windows:
        lines.append(f"| {timestamp(start)} | {timestamp(end)} | {dbfs(window_rms)} | {dbfs(window_peak)} |")
    lines.extend([
        "", "## Listening review", "",
        *render_review(review),
    ])
    return "\n".join(lines)


def analysis_json(path, stream, container, measurements, window_seconds, review=None):
    windows, duration, rms, peak = measurements
    return {
        "source": str(path),
        "sha256": sha256(path),
        "duration": round(duration, 6),
        "stream": stream,
        "container": container,
        "window_seconds": window_seconds,
        "summary": {
            "downmix_rms_dbfs": None if rms == 0 else round(20 * math.log10(rms / 32768), 1),
            "downmix_peak_dbfs": None if peak == 0 else round(20 * math.log10(peak / 32768), 1),
        },
        "silence_spans": [
            {"start": round(start, 3), "end": round(end, 3)}
            for start, end in silence_spans(windows)
        ],
        "review": review,
        "windows": [
            {
                "start": round(start, 3),
                "end": round(end, 3),
                "rms_dbfs": None if window_rms == 0 else round(20 * math.log10(window_rms / 32768), 1),
                "peak_dbfs": None if window_peak == 0 else round(20 * math.log10(window_peak / 32768), 1),
            }
            for start, end, window_rms, window_peak in windows
        ],
    }


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] in ("decompose", "plan", "render"):
        from .workflow import main as workflow_main
        return workflow_main(argv)
    parser = argparse.ArgumentParser(description="Create a complete local audio breakdown starting point.")
    parser.epilog = "Commands: decompose, plan, render. Run 'rea-audio COMMAND --help' for details."
    parser.add_argument("audio", type=Path, help="input audio file")
    parser.add_argument("-o", "--output", type=Path, default=Path("AUDIO.md"), help="output Markdown file")
    parser.add_argument("--window", type=float, default=WINDOW_SECONDS, help="fixed measurement window in seconds")
    parser.add_argument("--json", dest="json_output", type=Path, help="write machine-readable analysis JSON")
    parser.add_argument("--review", type=Path, help="merge a structured listening review JSON file")
    args = parser.parse_args(argv)
    try:
        if not args.audio.is_file():
            raise AnalysisError(f"input not found: {args.audio}")
        review = None
        if args.review:
            try:
                review = json.loads(args.review.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise AnalysisError(f"could not read review: {exc}") from exc
            if not isinstance(review, dict):
                raise AnalysisError("review JSON must contain an object")
        stream, container = probe(args.audio)
        measurements = measure(args.audio, args.window)
        text = report(args.audio, stream, container, measurements, args.window, review)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            output.write(text)
        if args.json_output:
            args.json_output.parent.mkdir(parents=True, exist_ok=True)
            data = analysis_json(args.audio, stream, container, measurements, args.window, review)
            with args.json_output.open("x", encoding="utf-8") as output:
                json.dump(data, output, ensure_ascii=False, indent=2)
                output.write("\n")
    except (AnalysisError, OSError) as exc:
        print(f"rea-audio: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
