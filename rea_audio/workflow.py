"""Analysis packages and editable reconstruction commands."""

import argparse
import json
import sys
from pathlib import Path

from . import acoustics, cli, reconstruct


def decompose(args):
    source = args.audio.expanduser().resolve()
    if not source.is_file():
        raise cli.AnalysisError(f"input not found: {source}")
    if args.output.exists():
        raise cli.AnalysisError(f"output already exists: {args.output}")
    review = reconstruct.read_json(args.review) if args.review else None
    if review is not None and not isinstance(review, dict):
        raise cli.AnalysisError("review must be a JSON object")
    stream, container = cli.probe(source)
    measurements = cli.measure(source, args.window)
    analysis = cli.analysis_json(source, stream, container, measurements, args.window, review)
    transcript = None
    if args.transcribe:
        transcript = acoustics.transcribe(source, model=args.model, language=args.language,
                                          device=args.device)
        analysis["transcript"] = transcript
    report = cli.report(source, stream, container, measurements, args.window, review)
    if transcript is not None:
        report += "\n\n## Transcript (automatic; verify by listening)\n\n"
        report += "\n".join(
            f"- {cli.timestamp(row['start'])}–{cli.timestamp(row['end'])}: {row['text']}"
            for row in transcript["segments"]
        ) or "No speech segments detected."
    plan = reconstruct.make_plan(analysis)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "AUDIO.md").write_text(report + "\n", encoding="utf-8")
    (args.output / "analysis.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if transcript is not None:
        (args.output / "transcript.json").write_text(
            json.dumps(transcript, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(f"Wrote {args.output}")


def main(argv):
    parser = argparse.ArgumentParser(prog="rea-audio")
    commands = parser.add_subparsers(dest="command", required=True)
    decompose_parser = commands.add_parser("decompose", help="create an analysis and reconstruction package")
    decompose_parser.add_argument("audio", type=Path)
    decompose_parser.add_argument("-o", "--output", required=True, type=Path, help="new output directory")
    decompose_parser.add_argument("--window", type=float, default=cli.WINDOW_SECONDS)
    decompose_parser.add_argument("--review", type=Path, help="listening review JSON")
    decompose_parser.add_argument("--transcribe", action="store_true", help="run local faster-whisper")
    decompose_parser.add_argument("--model", default="small", help="faster-whisper model name or local path")
    decompose_parser.add_argument("--language", help="speech language code")
    decompose_parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    plan_parser = commands.add_parser("plan", help="create a reconstruction plan from analysis JSON")
    plan_parser.add_argument("analysis", type=Path)
    plan_parser.add_argument("-o", "--output", required=True, type=Path)
    render_parser = commands.add_parser("render", help="render a plan using supplied recordings")
    render_parser.add_argument("plan", type=Path)
    render_parser.add_argument("-o", "--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "decompose":
            decompose(args)
        elif args.command == "plan":
            reconstruct.write_plan(args.analysis, args.output)
            print(f"Wrote {args.output}")
        else:
            reconstruct.render(args.plan, args.output)
            print(f"Wrote {args.output}")
    except (cli.AnalysisError, acoustics.OptionalAnalysisError, reconstruct.PlanError, OSError) as exc:
        print(f"rea-audio: {exc}", file=sys.stderr)
        return 1
    return 0
