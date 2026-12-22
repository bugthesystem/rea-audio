"""Score the analysis on tracks whose answers are known.

The eval set is synthesized by rea-audio itself from random plans (key, mode,
tempo, form, chords, style), so the ground truth is exact and the set can be
rebuilt anywhere. Each track is scored clean, as a 128 kb/s MP3 and with noise.
This measures self-consistency on synthetic music, not accuracy on commercial
recordings; RESULTS.md says so.
"""

import subprocess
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


def run(count=24, seed=2026, conditions=("clean", "mp3", "noise"), progress=print):
    rng = np.random.default_rng(seed)
    rows = []
    styles = list(EVAL_STYLES)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for i in range(count):
            plan = compose.random_plan(rng)
            style = styles[i % len(styles)]
            low, high = compose.STYLES[style]["tempo"]
            tempo = float(round(rng.uniform(low, high)))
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
            if progress:
                progress(f"track {i + 1}/{count} {style} done")
    return rows


def summarize(rows):
    metrics = ["tempo_acc1", "tempo_acc2", "key_exact", "key_mirex", "key_relative", "chords", "bounds_3s", "bounds_05s", "music"]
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
        "| Condition | Tempo | Tempo (octave ok) | Key exact | Key (MIREX) | Chords (time-weighted) | Sections ±3 s | Sections ±0.5 s | Called music | Speed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition, m in table.items():
        lines.append(f"| {condition} | {pct(m['tempo_acc1'])} | {pct(m['tempo_acc2'])} | {pct(m['key_exact'])} | "
                     f"{pct(m['key_mirex'])} | {pct(m['chords'])} | {pct(m['bounds_3s'])} | {pct(m['bounds_05s'])} | "
                     f"{pct(m['music'])} | {m['realtime_x']:.0f}× real time |")
    lines += ["", "By style (all conditions):", "",
              "| Style | Tempo (octave ok) | Key exact | Chords | Sections ±3 s |", "|---|---:|---:|---:|---:|"]
    for style, m in by_style.items():
        lines.append(f"| {style} | {pct(m['tempo_acc2'])} | {pct(m['key_exact'])} | {pct(m['chords'])} | {pct(m['bounds_3s'])} |")
    lines += ["", "Metrics: tempo within 4% (octave column also accepts ×2, ×½, ×3, ×⅓); key MIREX weighting "
              "(exact 1, fifth 0.5, relative 0.3, parallel 0.2); chords as the share of time where the bar chord "
              "matches the true chord (major/minor triads); section boundaries as F-measure within ±3 s and ±0.5 s. "
              "Conditions: the rendered WAV, a 128 kb/s MP3 of it, and pink noise mixed in at about -30 dB.", ""]
    return "\n".join(lines)
