"""Score the analysis on tracks whose answers are known.

The eval set is synthesized by rea-audio itself from random plans (key, mode,
tempo, form, chords, style), so the ground truth is exact and the set can be
rebuilt anywhere. Each track is scored clean, as a 128 kb/s MP3 and with noise.
This measures self-consistency on synthetic music, not accuracy on commercial
recordings; RESULTS.md says so.
"""

import subprocess
import re
import tempfile
import time
from pathlib import Path

import numpy as np

from . import analyze, compose, media, synth

# Fixed so the set never changes when styles are added; the numbers stay comparable across versions.
EVAL_STYLES = ("lofi", "house", "synthwave", "ambient", "trap")


def truth_timeline(plan, tempo):
    bar = 4 * 60 / tempo
    chords, bounds, t = [], [0.0], 0.0
    for section in plan["sections"]:
        for chord in section["chords"]:
            chords.append((t, t + bar, chord))
            t += bar
        bounds.append(t)
    return chords, bounds


def key_score(truth, found):
    """MIREX weighting: exact 1, fifth 0.5, relative 0.3, parallel 0.2."""
    (tk, tm), (fk, fm) = truth, found
    if (tk, tm) == (fk, fm):
        return 1.0
    if tm == fm and (fk - tk) % 12 in (5, 7):
        return 0.5
    if relative(truth, found):
        return 0.3
    if tm != fm and fk == tk:
        return 0.2
    return 0.0


def relative(truth, found):
    (tk, tm), (fk, fm) = truth, found
    return tm != fm and (fk - tk) % 12 == (9 if tm == "major" else 3)


def boundary_f(truth, found, tolerance):
    inner_t = truth[1:-1]
    inner_f = found[1:-1]
    if not inner_t and not inner_f:
        return 1.0
    hits = 0
    used = set()
    for b in inner_t:
        for i, f in enumerate(inner_f):
            if i not in used and abs(b - f) <= tolerance:
                used.add(i)
                hits += 1
                break
    p = hits / len(inner_f) if inner_f else 0
    r = hits / len(inner_t) if inner_t else 0
    return 2 * p * r / (p + r) if p + r else 0.0


def chord_recall(truth_chords, bars, step=0.25):
    """bars: any list of {start, end, chord} spans (the analysis's chord timeline)."""
    if not bars:
        return 0.0
    hit = total = 0
    for start, end, chord in truth_chords:
        for t in np.arange(start + step / 2, end, step):
            found = next((b["chord"] for b in bars if b["start"] <= t < b["end"]), "none")
            if found == "none":
                continue
            total += 1
            hit += tuple(found) == tuple(chord) if found else 0
    return hit / total if total else 0.0


def degrade(src, dst, condition):
    if condition == "mp3":
        mp3 = dst.with_suffix(".mp3")
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src), "-b:a", "128k", str(mp3)], check=True)
        return mp3
    if condition == "noise":
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src), "-filter_complex",
                        "anoisesrc=color=pink:amplitude=0.03:seed=7[n];[0:a][n]amix=inputs=2:duration=first:normalize=0",
                        str(dst)], check=True)
        return dst
    return src


def _track_job(job):
    i, plan, style, tempo, conditions = job
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        notes = compose.arrange(plan, style, seed=i, develop=False)
        audio = compose.render(notes, tempo, style, seed=i)
        src = tmp / f"track{i}.wav"
        synth.write_wav(src, audio)
        truth_chords, truth_bounds = truth_timeline(plan, tempo)
        for condition in conditions:
            path = degrade(src, tmp / f"track{i}_{condition}.wav", condition)
            started = time.time()
            mono = media.decode(path, analyze.SR)[0]
            stereo = media.decode(path, 44100, 2)
            result = analyze.analyze(mono, stereo, 44100)
            seconds = time.time() - started
            bpm = result["tempo"]["bpm"] or 0
            ratio = bpm / tempo if tempo else 0
            key = result.get("key")
            found_key = (compose.PITCHES.index(key["tonic"]), key["mode"]) if key else (None, None)
            truth_key = (plan["key"], plan["mode"])
            found_bounds = [s["start"] for s in result["sections"]] + ([result["sections"][-1]["end"]] if result["sections"] else [])
            rows.append({
                "track": i, "style": style, "condition": condition, "tempo": tempo, "found_bpm": bpm,
                "tempo_exact": abs(ratio - 1) <= 0.005,
                "tempo_acc1": abs(ratio - 1) <= 0.04,
                "tempo_acc2": any(abs(ratio - m) <= 0.04 * m for m in (1, 2, 0.5, 3, 1 / 3)),
                "key_exact": found_key == truth_key,
                "key_mirex": key_score(truth_key, found_key) if key else 0.0,
                "key_relative": relative(truth_key, found_key) if key else False,
                "chords": chord_recall(truth_chords, result.get("chords", [])),
                "bounds_3s": boundary_f(truth_bounds, found_bounds, 3.0),
                "bounds_05s": boundary_f(truth_bounds, found_bounds, 0.5),
                "music": max(result["kind"], key=result["kind"].get) == "music",
                "seconds": seconds, "duration": result["duration"],
            })
    return rows


def run(count=24, seed=2026, conditions=("clean", "mp3", "noise"), jobs=4, progress=print):
    from concurrent.futures import ProcessPoolExecutor
    rng = np.random.default_rng(seed)
    styles, work = list(EVAL_STYLES), []
    for i in range(count):
        plan, style = compose.random_plan(rng), styles[i % len(styles)]
        work.append((i, plan, style, float(round(rng.uniform(*compose.STYLES[style]["tempo"]))), conditions))
    rows = []
    with ProcessPoolExecutor(jobs) as pool:
        for i, found in enumerate(pool.map(_track_job, work)):
            rows += found
            if progress:
                progress(f"track {i + 1}/{count} {work[i][2]} done")
    return rows


def summarize(rows):
    metrics = ["tempo_exact", "tempo_acc1", "tempo_acc2", "key_exact", "key_mirex", "key_relative", "chords", "bounds_3s", "bounds_05s", "music"]
    table = {}
    for condition in dict.fromkeys(r["condition"] for r in rows):
        sel = [r for r in rows if r["condition"] == condition]
        table[condition] = {m: float(np.mean([float(r[m]) for r in sel])) for m in metrics}
        table[condition]["realtime_x"] = float(sum(r["duration"] for r in sel) / max(sum(r["seconds"] for r in sel), 1e-9))
    by_style = {}
    for style in dict.fromkeys(r["style"] for r in rows):
        sel = [r for r in rows if r["style"] == style]
        by_style[style] = {m: float(np.mean([float(r[m]) for r in sel])) for m in metrics}
    return table, by_style


def results_markdown(rows, count, seed):
    table, by_style = summarize(rows)
    pct = lambda v: f"{100 * v:.1f}%"
    lines = [
        "# Evaluation results", "",
        f"Generated by `rea-audio eval --count {count} --seed {seed}`. The set is synthesized by rea-audio "
        "from random plans, so the answers are exact and anyone can rebuild it. It tests the analysis "
        "on music whose answers are known; it is not a measure on commercial recordings, which still need "
        "a hand-labelled set.", "",
        "| Condition | Tempo within 0.5% | Tempo within 4% | Tempo (octave ok) | Key exact | Key (MIREX) | Chords (time-weighted) | Sections ±3 s | Sections ±0.5 s | Called music | Speed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition, m in table.items():
        lines.append(f"| {condition} | {pct(m['tempo_exact'])} | {pct(m['tempo_acc1'])} | {pct(m['tempo_acc2'])} | {pct(m['key_exact'])} | "
                     f"{pct(m['key_mirex'])} | {pct(m['chords'])} | {pct(m['bounds_3s'])} | {pct(m['bounds_05s'])} | "
                     f"{pct(m['music'])} | {m['realtime_x']:.0f}× real time |")
    lines += ["", "By style (all conditions):", "",
              "| Style | Tempo (octave ok) | Key exact | Chords | Sections ±3 s |", "|---|---:|---:|---:|---:|"]
    for style, m in by_style.items():
        lines.append(f"| {style} | {pct(m['tempo_acc2'])} | {pct(m['key_exact'])} | {pct(m['chords'])} | {pct(m['bounds_3s'])} |")
    lines += ["", "Metrics: tempo within 0.5% and 4% (octave column also accepts ×2, ×½, ×3, ×⅓); key MIREX weighting "
              "(exact 1, fifth 0.5, relative 0.3, parallel 0.2); chords as the share of time where the bar chord "
              "matches the true chord (major/minor triads); section boundaries as F-measure within ±3 s and ±0.5 s. "
              "Conditions: the rendered WAV, a 128 kb/s MP3 of it, and pink noise mixed in at about -30 dB.", ""]
    return "\n".join(lines)


# Notes ------------------------------------------------------------------------------

NOTE_STYLES = ("house", "techno", "melodic", "synthwave", "trap", "lofi")
DRUM_PART = {"kick": "kick", "snare": "clap", "clap": "clap", "hat": "hat", "open_hat": "hat"}


def match(truth, found, tolerance=0.05):
    """How many of `found` pair off with `truth` in time, one to one: (hits, truths, founds)."""
    truth, found = sorted(truth), sorted(found)
    i = j = hits = 0
    while i < len(truth) and j < len(found):
        if abs(truth[i] - found[j]) <= tolerance:
            hits, i, j = hits + 1, i + 1, j + 1
        elif truth[i] < found[j]:
            i += 1
        else:
            j += 1
    return hits, len(truth), len(found)


def _note_track(path, seed, style, seconds):
    rng = np.random.default_rng(seed)
    plan = compose.random_plan(rng)
    first = int(rng.integers(1, max(2, len(plan["sections"]) - 2)))
    plan["sections"] = plan["sections"][first:first + 3]
    low, high = compose.STYLES[style]["tempo"]
    beat = 60 / float(round(rng.uniform(low, high)))
    notes = compose.arrange(plan, style, seed=seed, develop=False)
    synth.write_wav(path, compose.render(notes, 60 / beat, style, seed=seed)[:, :seconds * synth.SR])
    return [(n["part"], int(n["note"]), n["start"] * beat) for n in notes if n["start"] * beat < seconds - 0.2]


def score_notes(truth, stems):
    """Counts per part for one track, from its separated stems: hits within 50 ms, real, found, hits within 20 ms."""
    from . import transcribe
    sound = lambda part: media.decode(stems[part], analyze.SR, 1)[0]
    heard, out = transcribe.drums(sound("drums")), {}
    for part in transcribe.PARTS:
        times = {round(t, 2) for p, _, t in truth if DRUM_PART.get(p) == part}
        found = [t for t, _ in heard[part]]
        out[part] = (*match(times, found), match(times, found, 0.02)[0])
    bass = [(t, n) for p, n, t in truth if p in ("bass", "sub808")]
    found = [(start, note) for start, _, note, _ in transcribe.bass(sound("bass"))]
    starts = [t for t, _ in bass], [t for t, _ in found]
    out["bass start"] = (*match(*starts), match(*starts, 0.02)[0])
    exact = lambda within: sum(match([t for t, n in bass if n == note], [t for t, n in found if n == note], within)[0]
                               for note in {n for _, n in bass})
    out["bass start and pitch"] = (exact(0.05), len(bass), len(found), exact(0.02))
    return out


def _note_job(job):
    from . import acoustics
    seed, style, seconds = job
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "track.wav"
        truth = _note_track(path, seed, style, seconds)
        files = acoustics.stems(path, Path(tmp) / "stems")["stem_files"]
        return style, score_notes(truth, {Path(f).stem: f for f in files})


def run_notes(count=18, seed=900, seconds=60, jobs=3, progress=print):
    """Render tracks whose every note is known, separate them with demucs, and score what is heard."""
    from concurrent.futures import ProcessPoolExecutor
    work = [(seed + i, NOTE_STYLES[i % len(NOTE_STYLES)], seconds) for i in range(count)]
    rows = []
    with ProcessPoolExecutor(jobs) as pool:
        for i, row in enumerate(pool.map(_note_job, work)):
            rows.append(row)
            if progress:
                progress(f"track {i + 1}/{count} {row[0]} done")
    return rows


def notes_markdown(rows, count, seed):
    f1 = lambda c: f"{200 * c[0] / max(c[1] + c[2], 1):.1f}"
    parts = list(rows[0][1])
    total = {p: np.sum([r[p] for _, r in rows], axis=0) for p in parts}
    styles = [s for s in NOTE_STYLES if any(s == name for name, _ in rows)]
    lines = ["# Note accuracy", "",
             f"Generated by `rea-audio eval --notes --count {count} --seed {seed}`. Each track is synthesized by rea-audio, so "
             "every note is known; demucs separates it, and the notes heard in the stems are compared with the real ones. "
             "The method was tuned on other tracks (seeds 500-517), never on these. Synthesized music is easier than "
             "recordings: expect lower scores on real ones.", "",
             "| Part | Precision | Recall | F1 | F1 within 20 ms | " + " | ".join(styles) + " |", "|---|---:|---:|---:|---:|" + "---:|" * len(styles)]
    for p in parts:
        hits, truths, founds, close = total[p]
        by = [f1(np.sum([r[p] for name, r in rows if name == s], axis=0)) for s in styles]
        lines.append(f"| {p} | {100 * hits / max(founds, 1):.1f} | {100 * hits / max(truths, 1):.1f} | **{f1(total[p])}** | {f1((close, truths, founds))} | " + " | ".join(by) + " |")
    lines += ["", "A note counts when it starts within 50 ms of a real one (each real note once); the 20 ms column shows how tight the timing is. Style columns are F1.", ""]
    return "\n".join(lines)


# Labelled recordings ----------------------------------------------------------------

AUDIO = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aiff", ".aif"}


def read_key(text):
    """'F# minor', 'Bb maj', 'Ebm' or 'C' as (pitch class, mode), or None."""
    found = re.match(r"\s*([A-Ga-g])([#b♯♭]?)[\s:-]*(\w*)", text)
    if not found:
        return None
    letter, accidental, mode = found.groups()
    root = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[letter.upper()]
    root += {"#": 1, "♯": 1, "b": -1, "♭": -1}.get(accidental, 0)
    minor = mode == "m" or mode.lower().startswith("min")
    if mode and not minor and mode != "M" and not mode.lower().startswith("maj"):
        return None
    return root % 12, "minor" if minor else "major"


def _labelled(job):
    path, labels = job
    try:
        result = analyze.analyze(media.decode(path, analyze.SR)[0], media.decode(path, 44100, 2), 44100)
    except media.AnalysisError as error:
        return {"file": path.name, "error": str(error)}
    row = {"file": path.name}
    if ".bpm" in labels:
        try:
            truth = float(labels[".bpm"].read_text().split()[0])
        except (ValueError, IndexError):
            truth = 0
        if truth > 0:
            ratio = (result["tempo"]["bpm"] or 0) / truth
            row.update(tempo=abs(ratio - 1) <= 0.04, tempo_octave=any(abs(ratio - m) <= 0.04 * m for m in (1, 2, 0.5, 3, 1 / 3)))
    if ".key" in labels:
        truth, key = read_key(labels[".key"].read_text()), result.get("key")
        if truth:
            found = (compose.PITCHES.index(key["tonic"]), key["mode"]) if key else None
            row.update(key=found == truth, key_mirex=key_score(truth, found) if found else 0.0)
    if ".beats" in labels:
        truth = [float(t) for t in re.findall(r"^\s*(\d+(?:\.\d+)?)", labels[".beats"].read_text(), re.M)]  # skips headers
        hits, a, b = match([t for t in truth if t >= 5], [t for t in result.get("beats") or [] if t >= 5], 0.07)
        row["beats"] = 2 * hits / max(a + b, 1)
    return row


def run_dataset(folder, limit=None, jobs=4, progress=print):
    """Score recordings that have labels beside them (or anywhere under the folder) with the same file name:
    .bpm (a number), .key ('F# minor') and .beats (a time in seconds per line)."""
    from concurrent.futures import ProcessPoolExecutor
    files = sorted(p for p in Path(folder).rglob("*") if p.is_file())
    labels = {}
    for p in files:
        if p.suffix.lower() in (".bpm", ".key", ".beats"):
            for name in (p.stem, p.with_suffix("")):  # anywhere under the folder, or right beside the audio
                labels.setdefault(name, {})[p.suffix.lower()] = p
    work = [(p, labels.get(p.with_suffix("")) or labels[p.stem]) for p in files if p.suffix.lower() in AUDIO and p.stem in labels][:limit]
    if not work:
        raise media.AnalysisError(f"no audio with .bpm, .key or .beats labels of the same name under {folder}")
    rows = []
    with ProcessPoolExecutor(jobs) as pool:
        for i, row in enumerate(pool.map(_labelled, work)):
            rows.append(row)
            if progress and (i + 1) % 25 == 0:
                progress(f"{i + 1}/{len(work)}")
    return rows


def dataset_markdown(rows, name):
    good = [r for r in rows if "error" not in r]
    lines = [f"# Accuracy on {name}", "", f"{len(good)} labelled recordings, scored by `rea-audio eval --dataset`"
             + (f"; {len(rows) - len(good)} could not be read." if len(good) < len(rows) else "."), "",
             "| Measure | Score | Tracks |", "|---|---:|---:|"]
    for field, label in (("tempo", "Tempo within 4%"), ("tempo_octave", "Tempo, half and double time allowed"),
                         ("key", "Key exactly right"), ("key_mirex", "Key, MIREX weighting"), ("beats", "Beats within 70 ms (F1)")):
        values = [float(r[field]) for r in good if field in r]
        if values:
            lines.append(f"| {label} | {100 * np.mean(values):.1f}% | {len(values)} |")
    return "\n".join(lines) + "\n"
