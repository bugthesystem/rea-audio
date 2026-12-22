"""Listening review: tasks for a listener, an answer template, and merging answers."""

import json
import shlex
from pathlib import Path

from . import media, package, pipeline
from .compose import PITCHES

KINDS = ["music", "speech", "podcast", "speech over music", "sound effects", "ambience", "mixed"]
PROVENANCE = ["human-performed", "ai-generated", "sample-based", "synthesized", "mixed", "unknown"]

INSTRUCTIONS = (
    "Listen to the source (or each clip command) section by section. Fill review_answers.json only with what you "
    "heard; leave a field empty rather than guess. Correct tempo or key only if you are sure (tap along; sing the "
    "home note). For each section give instruments, vocals and notes. Put the transcript in speech, timed effects in "
    "sound_effects, and say how you would rebuild it in reconstruction. Provenance is one of "
    + ", ".join(PROVENANCE) + "; give evidence (artifacts, phrasing, timing, mix) or leave it unknown. "
    "Then run `rea-audio apply-review <out> --by <name>`."
)


def tasks(breakdown, out_dir):
    music, _ = package.effective(breakdown)
    source = breakdown["source"]["path"]
    items = []
    tempo = music.get("tempo") or {}
    key = music.get("key")
    kind = breakdown.get("kind") or {}
    if kind and max(kind.values()) < 0.6:
        items.append({"check": "kind", "priority": "high", "why": f"measurements are split: {kind}"})
    if tempo.get("alternative_bpm") and ((tempo.get("alternative_ratio") or 0) > 0.75 or tempo.get("octave_from_chords")):
        items.append({"check": "tempo", "priority": "high",
                      "why": f"{tempo['bpm']} or {tempo['alternative_bpm']} BPM; tap along to decide"})
    if key and key["confidence"] < 0.7:
        items.append({"check": "key", "priority": "high", "why": f"candidates: {[r[0] for r in key['ranking']]}"})
    for s in music.get("sections", []):
        clip = f"ffmpeg -v error -ss {s['start']} -t {s['end'] - s['start']:.2f} -i {shlex.quote(source)} -f wav - | ffplay -autoexit -nodisp -"
        items.append({"check": "section", "id": s["id"], "start": s["start"], "end": s["end"], "priority": "normal",
                      "tool": {"label": s["label"], "role": s.get("role"), "energy": s["energy"],
                               "chords": [package.chord_text(c) for c in s["chords"][:8]]},
                      "listen": clip})
    return {"instructions": INSTRUCTIONS, "source": source, "images": ["waveform.png", "spectrogram.png"], "tasks": items}


def template(breakdown):
    music, _ = package.effective(breakdown)
    return {
        "summary": "", "kind": None, "tempo": None, "key": None, "genre": "", "mood": "",
        "sections": [{"id": s["id"], "start": s["start"], "end": s["end"], "label": "", "role": "",
                      "instruments": [], "vocals": "", "notes": ""} for s in music.get("sections", [])],
        "speech": [], "sound_effects": [],
        "production": {"vocals": "", "mix": "", "space": "", "processing": ""},
        "provenance": {"verdict": "unknown", "evidence": []},
        "reconstruction": "", "uncertainties": [],
    }


def prepare(out_dir):
    out = Path(out_dir)
    breakdown = pipeline.load(out)
    (out / "review_tasks.json").write_text(json.dumps(tasks(breakdown, out), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    answers = out / "review_answers.json"
    if not answers.exists():
        answers.write_text(json.dumps(template(breakdown), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pipeline.save(out, breakdown)
    return out / "review_tasks.json", answers


def _clean(value):
    """Drop empty strings, lists and dicts so blanks in the template change nothing."""
    if isinstance(value, dict):
        cleaned = {k: _clean(v) for k, v in value.items()}
        return {k: v for k, v in cleaned.items() if v not in (None, "", [], {})}
    if isinstance(value, list):
        return [c for c in (_clean(v) for v in value) if c not in (None, "", [], {})]
    return value


def validate(answers):
    problems = []
    if answers.get("kind") and answers["kind"] not in KINDS:
        problems.append(f"kind must be one of {KINDS}")
    if answers.get("tempo") is not None:
        try:
            if not 20 <= float(answers["tempo"]) <= 300:
                problems.append("tempo must be between 20 and 300 BPM")
        except (TypeError, ValueError):
            problems.append("tempo must be a number")
    if answers.get("key"):
        tonic, _, mode = str(answers["key"]).partition(" ")
        if tonic not in PITCHES or mode not in ("major", "minor"):
            problems.append('key must look like "A minor" or "C# major" (sharps, not flats)')
    verdict = (answers.get("provenance") or {}).get("verdict")
    if verdict and verdict not in PROVENANCE:
        problems.append(f"provenance.verdict must be one of {PROVENANCE}")
    return problems


def apply(out_dir, by):
    out = Path(out_dir)
    breakdown = pipeline.load(out)
    path = out / "review_answers.json"
    if not path.exists():
        raise media.AnalysisError("review_answers.json not found; run `rea-audio review` first")
    try:
        answers = _clean(json.loads(path.read_text(encoding="utf-8")))
    except json.JSONDecodeError as exc:
        raise media.AnalysisError(f"review_answers.json is not valid JSON: {exc}") from exc
    answers["sections"] = [s for s in answers.get("sections", []) if s.keys() - {"id", "start", "end"}]
    if answers.get("provenance") == {"verdict": "unknown"}:
        del answers["provenance"]
    answers = _clean(answers)
    if not answers:
        raise media.AnalysisError("review_answers.json is still blank; fill in what you heard first")
    problems = validate(answers)
    if problems:
        raise media.AnalysisError("; ".join(problems))
    before, _ = package.effective(breakdown)
    breakdown["review"] = answers
    reader = f"agent:{by}" if by else "agent"
    breakdown["readers"] = ["tool"] + sorted({r for r in breakdown.get("readers", []) if r != "tool"} | {reader})
    after, overrides = package.effective(breakdown)
    changes = []
    if "tempo" in overrides:
        changes.append(f"tempo {(before.get('tempo') or {}).get('bpm')} → {overrides['tempo']}")
    if "key" in overrides:
        k = before.get("key") or {}
        changes.append(f"key {k.get('tonic')} {k.get('mode')} → {overrides['key']['tonic']} {overrides['key']['mode']}")
    for b_, a_ in zip(before.get("sections", []), after.get("sections", [])):
        for field in ("label", "role"):
            if b_.get(field) != a_.get(field):
                changes.append(f"{a_['id']} {field} {b_.get(field)} → {a_.get(field)}")
    if answers.get("kind"):
        changes.append(f"kind → {answers['kind']}")
    pipeline.save(out, breakdown)
    return changes
