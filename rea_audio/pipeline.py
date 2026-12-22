"""decompose: measure an audio file and write its package."""

import json
from pathlib import Path

from . import acoustics, analyze, media, package

ADAPTERS = ("speech", "diarize", "events", "stems")


def load(out_dir):
    path = Path(out_dir) / "breakdown.json"
    if not path.exists():
        raise media.AnalysisError(f"{path} not found; run `rea-audio decompose` first")
    return json.loads(path.read_text(encoding="utf-8"))


def save(out_dir, breakdown):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "breakdown.json").write_text(json.dumps(breakdown, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return package.write(out, breakdown)


def decompose(source, out_dir, window=10.0, adapters=(), images=True, language=None, hf_token=None, log=print):
    source = Path(source)
    if not source.is_file():
        raise media.AnalysisError(f"input not found: {source}")
    out = Path(out_dir)
    if (out / "breakdown.json").exists():
        raise media.AnalysisError(f"{out} already holds a breakdown; choose another -o or remove it")
    stream, container = media.probe(source)
    log("decoding")
    mono = media.decode(source, analyze.SR)[0]
    channels = min(2, int(stream.get("channels") or 1))
    stereo = media.decode(source, 44100, channels)
    log("analysing tempo, key, chords and form")
    result = analyze.analyze(mono, stereo, 44100)
    for i, section in enumerate(result.get("sections", []), 1):
        section["id"] = f"S{i}"
    measured = {
        "loudness": media.loudness(source),
        "levels": analyze.level_windows(mono, analyze.SR, window),
        "silence": analyze.silence_spans(mono, analyze.SR),
        "production": result.pop("production"),
    }
    music_keys = ("tempo", "beats", "meter", "downbeat_phase", "bars", "chords", "key", "sections", "tuning_cents")
    breakdown = {
        "format": "rea-audio/breakdown", "version": 1,
        "source": {"path": str(source.resolve()), "name": source.name, "sha256": media.sha256(source),
                   "duration": result["duration"], "stream": stream, "container": container},
        "kind": result.pop("kind"), "traits": result.pop("traits"),
        "measured": measured,
        "music": {k: result[k] for k in music_keys if k in result},
        "adapters": {}, "review": None, "readers": ["tool"],
    }
    out.mkdir(parents=True, exist_ok=True)
    if images:
        try:
            acoustics.render_images(source, out)
        except acoustics.OptionalAnalysisError as exc:
            log(f"images skipped: {exc}")
    for name in adapters:
        log(f"running {name}")
        try:
            if name == "speech":
                breakdown["adapters"]["speech"] = acoustics.transcribe(source, language=language, output_dir=out)
            elif name == "diarize":
                breakdown["adapters"]["diarize"] = acoustics.diarize(source, hf_token=hf_token)
            elif name == "events":
                breakdown["adapters"]["events"] = acoustics.event_tags(source)
            elif name == "stems":
                result_stems = acoustics.stems(source, out / "stems")
                result_stems["stem_files"] = [str(Path(p).relative_to(out)) for p in result_stems["stem_files"]]
                breakdown["adapters"]["stems"] = result_stems
        except acoustics.OptionalAnalysisError as exc:
            breakdown["adapters"][name] = {"error": str(exc)}
            log(f"{name} skipped: {exc}")
    save(out, breakdown)
    return breakdown


def summary(breakdown):
    music, overrides = package.effective(breakdown)
    lines = [package.verdict(breakdown)]
    kind = breakdown.get("kind") or {}
    lines.append("Kind~: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(kind.items(), key=lambda i: -i[1])))
    tempo = music.get("tempo") or {}
    if tempo.get("bpm"):
        lines.append(f"Tempo: {overrides.get('tempo', tempo['bpm'])} BPM (alt {tempo.get('alternative_bpm')})")
    key = music.get("key")
    if key:
        lines.append(f"Key~: {key['tonic']} {key['mode']} ({key['confidence']})" + (f" → corrected to {overrides['key']['tonic']} {overrides['key']['mode']}" if "key" in overrides else ""))
    for s in music.get("sections", []):
        lines.append(f"  {s['id']} {package.ts(s['start'])} {s['label']} {s.get('role')} {s['bars']} bars e={s['energy']:.2f} "
                     + " ".join(package.chord_text(c) for c in s["chords"][:8]) + (" …" if len(s["chords"]) > 8 else ""))
    loud = (breakdown.get("measured") or {}).get("loudness") or {}
    if loud:
        lines.append("Loudness: " + ", ".join(f"{k} {v}" for k, v in loud.items()))
    lines.append("Readers: " + ", ".join(breakdown.get("readers", [])))
    for q in package.open_questions(breakdown):
        lines.append(f"? {q}")
    return "\n".join(lines)
