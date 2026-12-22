"""Write the AUDIO.md package from breakdown.json.

Layers, cheapest first: the AUDIO.md card (front matter), the AUDIO.md body
(verdict, form, remake summary, open questions, map), then audio/*.md topic
files. Keys ending in `~` are inferred; keys without it are measured or were
confirmed by a listener.
"""

import json
from pathlib import Path

from .compose import chord_name

FORMAT_VERSION = "0.1"


def ts(seconds):
    if seconds is None:
        return "?"
    minutes, rest = divmod(float(seconds), 60)
    return f"{int(minutes):02d}:{rest:04.1f}"


def chord_text(chord):
    return chord_name(*chord) if chord else "N"


def effective(b):
    """Analysis values with listener corrections applied; returns (music, notes on overrides)."""
    music = dict(b.get("music") or {})
    review = b.get("review") or {}
    overrides = {}
    if review.get("tempo"):
        overrides["tempo"] = float(review["tempo"])
    if review.get("key"):
        tonic, _, mode = str(review["key"]).partition(" ")
        overrides["key"] = {"tonic": tonic, "mode": mode or "major"}
    sections = [dict(s) for s in music.get("sections", [])]
    for answer in review.get("sections") or []:
        for s in sections:
            if answer.get("id") == s.get("id"):
                for field in ("label", "role", "instruments", "vocals", "notes"):
                    if answer.get(field):
                        s[field] = answer[field]
                s["heard"] = True
    music["sections"] = sections
    return music, overrides


def card(b):
    music, overrides = effective(b)
    review = b.get("review") or {}
    kind = b.get("kind") or {}
    top = max(kind, key=kind.get) if kind else "unknown"
    tempo = overrides.get("tempo") or (music.get("tempo") or {}).get("bpm")
    key = music.get("key")
    lines = ["---", f"audiomd: {FORMAT_VERSION}", f"title: {json.dumps(b['source']['name'], ensure_ascii=False)}",
             "source:", f"  sha256: {b['source']['sha256']}", f"  duration: {b['source']['duration']}"]
    if review.get("kind"):
        lines.append(f"kind: {review['kind']}")
    else:
        lines.append(f"kind~: {top} ({kind.get(top, 0):.2f})")
    if tempo:
        lines.append(f"tempo: {tempo:.1f}")
    if "key" in overrides:
        lines.append(f"key: {overrides['key']['tonic']} {overrides['key']['mode']}")
    elif key:
        lines.append(f"key~: {key['tonic']} {key['mode']} ({key['confidence']:.2f})")
    form = " ".join(f"{s.get('role', '?')}:{s['label']}" for s in music.get("sections", []))
    if form:
        lines.append(f"form~: {json.dumps(form)}")
    loud = (b.get("measured") or {}).get("loudness") or {}
    if "integrated_lufs" in loud:
        lines.append(f"loudness: {loud['integrated_lufs']} LUFS")
    if review.get("provenance", {}).get("verdict") not in (None, "", "unknown"):
        lines.append(f"provenance: {review['provenance']['verdict']}")
    lines.append(f"readers: [{', '.join(b.get('readers', ['tool']))}]")
    lines.append("---")
    return lines


def verdict(b):
    music, overrides = effective(b)
    review = b.get("review") or {}
    if review.get("summary"):
        return review["summary"]
    kind = b.get("kind") or {}
    top = max(kind, key=kind.get) if kind else "audio"
    parts = [f"Probably {top} ({b['source']['duration']:.0f} s)"]
    tempo = overrides.get("tempo") or (music.get("tempo") or {}).get("bpm")
    if tempo and top == "music":
        parts.append(f"at about {tempo:.0f} BPM")
    key = overrides.get("key") or music.get("key")
    if key and top == "music":
        parts.append(f"in {key['tonic']} {key['mode']}")
    sections = music.get("sections", [])
    if sections and top == "music":
        parts.append(f"with {len(sections)} sections ({len({s['label'] for s in sections})} distinct)")
    text = ", ".join(parts) + "."
    if not review:
        text += " Nobody has listened yet: the content type, form roles and key are inferred."
    return text


def open_questions(b):
    music, overrides = effective(b)
    out = []
    tempo = music.get("tempo") or {}
    if "tempo" not in overrides and tempo.get("alternative_bpm") and (tempo.get("alternative_ratio") or 0) > 0.75:
        out.append(f"Tempo could be {tempo['alternative_bpm']} instead of {tempo.get('bpm')} (half or double time).")
    key = music.get("key")
    if "key" not in overrides and key and key["confidence"] < 0.7:
        alt = key["ranking"][1][0] if len(key["ranking"]) > 1 else "another key"
        out.append(f"Key {key['tonic']} {key['mode']} is uncertain ({key['confidence']:.2f}); {alt} is close.")
    kind = b.get("kind") or {}
    if kind and max(kind.values()) < 0.6 and not (b.get("review") or {}).get("kind"):
        out.append("Content type is unclear from measurements; listen to confirm music, speech or mixed.")
    if not b.get("review"):
        out.append("No listening review yet: instruments, vocals, lyrics, effects and provenance are not described.")
    out.extend((b.get("review") or {}).get("uncertainties") or [])
    for name, adapter in (b.get("adapters") or {}).items():
        if adapter.get("error"):
            out.append(f"{name} adapter did not run: {adapter['error']}")
    return out


def timeline_md(b):
    music, _ = effective(b)
    lines = ["# Timeline", "",
             "One line per section. `~` marks inferred keys; `heard` marks sections a listener confirmed.", ""]
    for s in music.get("sections", []):
        chords = " ".join(chord_text(c) for c in s["chords"])
        flags = ["heard"] if s.get("heard") else []
        extra = ""
        if s.get("instruments"):
            extra += f" · instruments: {', '.join(s['instruments'])}"
        if s.get("vocals"):
            extra += f" · vocals: {s['vocals']}"
        if s.get("notes"):
            extra += f" · {s['notes']}"
        lines.append(f"{s['id']} {ts(s['start'])}–{ts(s['end'])} · label~ {s['label']} · role~ {s.get('role', '?')} · "
                     f"bars {s['bars']} · energy~ {s['energy']:.2f} · level {s['level_dbfs']} dBFS · chords~ {chords}"
                     f"{extra}{' · ' + ' '.join(flags) if flags else ''}")
    if not music.get("sections"):
        lines.append("No beat grid was found, so there are no musical sections. See `audio/sound.md` for levels and silence.")
    return "\n".join(lines) + "\n"


def music_md(b):
    music, overrides = effective(b)
    tempo = music.get("tempo") or {}
    key = music.get("key")
    lines = ["# Music", ""]
    if tempo.get("bpm"):
        lines.append(f"- tempo: {overrides.get('tempo', tempo['bpm'])} BPM (beat strength {tempo['beat_strength']}; "
                     f"alternative {tempo.get('alternative_bpm')}){' · corrected by listener' if 'tempo' in overrides else ''}")
        if tempo.get("octave_from_chords"):
            lines.append("- tempo octave~: chosen from how often the chords change; check by tapping along")
    if music.get("beats"):
        lines.append(f"- beats: {len(music['beats'])} tracked · meter~ {music.get('meter', 4)}/4 · first downbeat~ "
                     f"{ts(music['beats'][music.get('downbeat_phase', 0)])}")
    if key:
        if "key" in overrides:
            k = overrides["key"]
            lines.append(f"- key: {k['tonic']} {k['mode']} · corrected by listener")
        else:
            others = ", ".join(r[0] for r in key["ranking"][1:])
            lines.append(f"- key~: {key['tonic']} {key['mode']} (confidence {key['confidence']}; next: {others})")
    if music.get("tuning_cents") is not None:
        lines.append(f"- tuning: {music['tuning_cents']:+.1f} cents from A440")
    if music.get("chords"):
        lines += ["", "## Chord timeline~", "",
                  "Major and minor triads only; sevenths and extensions read as their triad.", ""]
        row = []
        for seg in music["chords"]:
            row.append(f"{ts(seg['start'])} {chord_text(seg['chord'])}")
        for i in range(0, len(row), 8):
            lines.append(" · ".join(row[i:i + 8]))
    if music.get("sections"):
        lines += ["", "## Form~", ""]
        for s in music["sections"]:
            lines.append(f"- {s['id']} {s['label']} ({s.get('role')}) {ts(s['start'])}, {s['bars']} bars, energy {s['energy']:.2f}")
    review = b.get("review") or {}
    for field in ("genre", "mood"):
        if review.get(field):
            lines.append(f"- {field}: {review[field]}")
    return "\n".join(lines) + "\n"


def sound_md(b):
    m = b.get("measured") or {}
    lines = ["# Sound", "", "Measured locally. Levels use a 22.05 kHz mono downmix; loudness and true peak use FFmpeg's EBU R128 meter on the original.", ""]
    loud = m.get("loudness") or {}
    if loud:
        lines.append("- loudness: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in loud.items()))
    prod = m.get("production") or {}
    for k, v in prod.items():
        if k == "spectral_balance":
            lines.append("- spectral balance: " + ", ".join(f"{band} {share:.0%}" for band, share in v.items()))
        else:
            lines.append(f"- {k.replace('_', ' ')}: {v}")
    stream = (b.get("source") or {}).get("stream") or {}
    lines.append(f"- source stream: {stream.get('codec_name', '?')}, {stream.get('sample_rate', '?')} Hz, "
                 f"{stream.get('channels', '?')} ch, {stream.get('bit_rate') or '?'} b/s")
    traits = b.get("traits") or {}
    if traits:
        lines.append("- traits~: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in traits.items()))
    silence = m.get("silence") or []
    lines += ["", "## Silence below -50 dBFS (≥ 0.5 s)", ""]
    lines += [f"- {ts(s['start'])}–{ts(s['end'])}" for s in silence] or ["None."]
    lines += ["", "## Level windows", "", "| Start | RMS dBFS | Peak dBFS |", "|---|---:|---:|"]
    for w in m.get("levels") or []:
        lines.append(f"| {ts(w['start'])} | {w['rms_dbfs']} | {w['peak_dbfs']} |")
    review = b.get("review") or {}
    if review.get("sound_effects"):
        lines += ["", "## Effects (heard)", ""]
        lines += [f"- {ts(e.get('start'))} {e.get('what') or e.get('text', '')}" for e in review["sound_effects"]]
    if review.get("production"):
        lines += ["", "## Production (heard)", ""]
        lines += [f"- {k}: {v}" for k, v in review["production"].items() if v]
    return "\n".join(lines) + "\n"


def speech_md(b):
    adapters = b.get("adapters") or {}
    review = b.get("review") or {}
    transcript = (adapters.get("speech") or {}).get("segments")
    turns = (adapters.get("diarize") or {}).get("turns")
    if not transcript and not review.get("speech"):
        return None
    lines = ["# Speech", ""]
    if transcript:
        lang = adapters["speech"].get("language")
        lines += [f"Transcribed by faster-whisper ({adapters['speech'].get('model')}), language {lang}.", ""]
        for seg in transcript:
            speaker = ""
            if turns:
                mid = (seg["start"] + seg["end"]) / 2
                speaker = next((t["speaker"] + ": " for t in turns if t["start"] <= mid <= t["end"]), "")
            lines.append(f"- {ts(seg['start'])} {speaker}{seg['text']}")
    if review.get("speech"):
        lines += ["", "## Heard", ""]
        for s in review["speech"]:
            who = f"{s['speaker']}: " if s.get("speaker") else ""
            lines.append(f"- {ts(s.get('start'))} {who}{s.get('text', '')}")
    return "\n".join(lines) + "\n"


def remake_md(b):
    music, overrides = effective(b)
    review = b.get("review") or {}
    lines = ["# Remake", "",
             "`rea-audio vary` writes new music on this skeleton: it keeps the form, bar counts, energy curve, "
             "chord progression, key and tempo it is told to keep, and writes every note and sound itself. "
             "Nothing from the source audio is copied, and no samples are used.", ""]
    sections = music.get("sections", [])
    if sections:
        lines.append("Skeleton~: " + " → ".join(f"{s['label']}×{s['bars']}" for s in sections))
        progressions = {}
        for s in sections:
            progressions.setdefault(s["label"], " ".join(chord_text(c) for c in s["chords"][:8]))
        lines += [f"- {label}: {prog}" for label, prog in progressions.items()]
        lines += ["", "```bash",
                  "rea-audio vary <out>                  # three variations: close, reharmonized, mode-flipped",
                  "rea-audio vary <out> --style house    # one variation in a chosen style",
                  "rea-audio playlist <out> -n 8 --mix   # a playlist of variations ordered by key, tempo and energy",
                  "```"]
    else:
        lines.append("No musical skeleton was found, so `vary` falls back to a default form.")
    if review.get("reconstruction"):
        lines += ["", "## Heard: how to rebuild it", "", review["reconstruction"]]
    lines += ["", "Rights: a remake that copies the original melody, lyrics or recordings needs the rights holder's "
              "permission. Form, tempo, key and common chord progressions are generally not protected on their own, "
              "but this is not legal advice."]
    return "\n".join(lines) + "\n"


def tokens(text):
    return max(1, len(text) // 4)


def write(out_dir, b):
    out = Path(out_dir)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    topics = {
        "audio/timeline.md": (timeline_md(b), "one line per section: time, label, role, bars, energy, chords · to answer about the form"),
        "audio/music.md": (music_md(b), "tempo, beats, key, chord timeline, form · for harmony and rhythm questions"),
        "audio/sound.md": (sound_md(b), "loudness, stereo, spectrum, silence, level windows, heard effects · for mix and level questions"),
        "audio/speech.md": (speech_md(b), "transcript and speakers · for what is said"),
        "audio/remake.md": (remake_md(b), "the skeleton `vary` keeps and how to make new versions · before making variations"),
    }
    (out / "report.md").write_text(report_md(b), encoding="utf-8")
    entries = []
    for path, (text, what) in topics.items():
        target = out / path
        if text is None:
            if target.exists():
                target.unlink()
            continue
        target.write_text(text, encoding="utf-8")
        entries.append((path, tokens(text), what))
    for path, what in (("breakdown.json", "all data; large · read only for a value the topic files lack"),
                       ("report.md", "the report for people · not for agents"),
                       ("waveform.png", "waveform image · to see dynamics at a glance"),
                       ("spectrogram.png", "spectrogram image · to see bands and changes"),
                       ("review_tasks.json", "what a listener should check · during review")):
        if (out / path).exists():
            size = (out / path).stat().st_size
            entries.append((path, size // 4 if path.endswith((".json", ".md")) else None, what))
    for item in sorted((out / "stems").glob("**/*.wav")) if (out / "stems").exists() else []:
        entries.append((str(item.relative_to(out)), None, "separated stem · listen to check a part"))

    body = ["", f"# {b['source']['name']}", "", "## Verdict", "", verdict(b), ""]
    music, _ = effective(b)
    if music.get("sections"):
        body += ["## Form~", ""]
        body += [f"- {s['label']} {s.get('role')} {ts(s['start'])} · {s['bars']} bars · energy {s['energy']:.2f}"
                 for s in music["sections"]]
        body.append("")
    review = b.get("review") or {}
    if review.get("provenance", {}).get("evidence"):
        body += ["## Provenance (heard)", ""] + [f"- {e}" for e in review["provenance"]["evidence"]] + [""]
    questions = open_questions(b)
    body += ["## Open questions", ""] + ([f"- {q}" for q in questions] or ["None."]) + [""]
    body += ["## Map", "", "path | ~tokens | contents · when to read", "---|---|---"]
    body += [f"{p} | {t if t is not None else '-'} | {w}" for p, t, w in entries]
    text = "\n".join(card(b) + body) + "\n"
    (out / "AUDIO.md").write_text(text, encoding="utf-8")
    return out / "AUDIO.md"


def report_md(b):
    music, overrides = effective(b)
    sections = [
        f"# Audio breakdown: {b['source']['name']}", "",
        verdict(b), "",
        "## What was measured", "",
        "Everything in this section was computed locally from the file.", "",
        music_md(b).split("\n", 2)[2],
        sound_md(b).split("\n", 2)[2],
        "## Timeline", "",
        timeline_md(b).split("\n", 4)[4],
    ]
    speech = speech_md(b)
    if speech:
        sections += [speech.replace("# Speech", "## Speech", 1)]
    review = b.get("review") or {}
    if review:
        sections += ["## Listening review", "", f"Reviewed by {', '.join(r for r in b.get('readers', []) if r != 'tool') or 'a listener'}.", ""]
        for field in ("summary", "genre", "mood", "reconstruction"):
            if review.get(field):
                sections.append(f"- **{field}**: {review[field]}")
        prov = review.get("provenance") or {}
        if prov.get("verdict"):
            sections.append(f"- **provenance**: {prov['verdict']}" + (f" ({'; '.join(prov.get('evidence', []))})" if prov.get("evidence") else ""))
        sections.append("")
    sections += ["## Open questions", ""] + [f"- {q}" for q in open_questions(b)] + [""]
    sections += [remake_md(b).replace("# Remake", "## Make new versions", 1)]
    return "\n".join(sections)


def check(out_dir):
    """Validate a package: card fields, map entries exist. Returns a list of problems."""
    out = Path(out_dir)
    problems = []
    main = out / "AUDIO.md"
    if not main.exists():
        return ["AUDIO.md is missing"]
    text = main.read_text(encoding="utf-8")
    if not text.startswith("---\n") or "\n---\n" not in text[4:]:
        problems.append("AUDIO.md has no front matter card")
    head = text.split("\n---\n", 1)[0]
    for field in ("audiomd:", "title:", "sha256:", "duration:", "readers:"):
        if field not in head:
            problems.append(f"card is missing {field.rstrip(':')}")
    if "## Map" not in text:
        problems.append("AUDIO.md has no map")
    else:
        for line in text.split("## Map", 1)[1].splitlines():
            if "|" in line and not line.startswith(("path |", "---")):
                path = line.split("|", 1)[0].strip()
                if path and not (out / path).exists():
                    problems.append(f"map lists {path}, which does not exist")
    return problems
