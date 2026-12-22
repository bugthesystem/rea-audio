"""Make new music on a breakdown's skeleton, and order variations into playlists.

What is kept is structure: form, bar counts, energy curve, chord progression by
scale degree, and (unless changed) key and tempo. Every note and every sound is
written here, so a variation contains no audio and no melody from the source.
"""

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import compose, media, midi, package, pipeline, synth
from .compose import PITCHES, STYLES

INTENSITY = {"ambient": 0.2, "lofi": 0.4, "synthwave": 0.6, "trap": 0.7, "techno": 0.75, "house": 0.8, "melodic": 0.65}
TARGET_LUFS = -14.0


def skeleton(breakdown):
    """The plan a breakdown supports, or None when it has no musical form."""
    music, overrides = package.effective(breakdown)
    key = overrides.get("key") or music.get("key")
    tempo = overrides.get("tempo") or (music.get("tempo") or {}).get("bpm")
    sections = music.get("sections") or []
    if not (key and tempo and sections):
        return None
    tonic, mode = PITCHES.index(key["tonic"]), key["mode"]
    home = compose.diatonic(tonic, mode)[0]
    plan_sections, last = [], None
    for s in sections:
        chords = []
        for c in s["chords"]:
            c = tuple(c) if c else last
            chords.append(c)
            last = c or last
        plan_sections.append({"label": s["label"], "role": s.get("role"), "energy": s["energy"], "chords": chords})
    first = next((c for s in plan_sections for c in s["chords"] if c), home)
    for s in plan_sections:
        s["chords"] = [c or first for c in s["chords"]]
    return {"key": tonic, "mode": mode, "meter": 4, "tempo": float(tempo), "sections": plan_sections}


def match_style(tempo, beat_strength=0.3, mode=None):
    """Styles ordered by how naturally they fit the source tempo and pulse."""
    def cost(name):
        low, high = STYLES[name]["tempo"]
        centre = (low + high) / 2
        best = min((abs(np.log2(t / centre)), m) for m, t in ((0, tempo), (0.15, tempo * 2), (0.15, tempo / 2)))
        fits = any(low <= t <= high for t in (tempo, tempo * 2, tempo / 2))
        penalty = 0 if fits else 1
        if name == "ambient":
            penalty += 0.5 if beat_strength > 0.2 else -0.5
        if mode and name in ("house", "techno", "melodic"):
            penalty += 0.2 if (name == "techno") == (mode == "major") else 0
        return penalty + best[0] + best[1]
    return sorted(STYLES, key=cost)


def parse_key(text):
    tonic, _, mode = text.strip().partition(" ")
    tonic = tonic[:1].upper() + tonic[1:]
    flats = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}
    tonic = flats.get(tonic, tonic)
    if tonic not in PITCHES or mode not in ("major", "minor"):
        raise media.AnalysisError(f'key must look like "A minor" or "Eb major", not {text!r}')
    return PITCHES.index(tonic), mode


def reshape_form(sections, diverge, rng):
    """Move away from the source form: reorder, drop, double and resize middle sections.
    The first and last sections stay so the track still opens and closes."""
    if diverge < 0.5 or len(sections) < 4:
        return [dict(s) for s in sections], []
    first, middle, last = sections[0], [dict(s) for s in sections[1:-1]], sections[-1]
    median_energy = float(np.median([s["energy"] for s in sections]))
    notes = []
    for i in range(len(middle) - 1):
        if rng.random() < diverge * 0.5:
            middle[i], middle[i + 1] = middle[i + 1], middle[i]
            notes.append(f"swapped {middle[i + 1]['label']} and {middle[i]['label']}")
    out = []
    for i, s in enumerate(middle):
        still_to_come = len(middle) - i - 1
        quiet = s["energy"] < median_energy - 0.1
        if (rng.random() < diverge * 0.25 and len(out) + still_to_come >= 2 and s.get("role") != "chorus" and not quiet):
            notes.append(f"dropped a {s['label']}")
            continue
        bars = len(s["chords"])
        if rng.random() < diverge * 0.3:
            bars = max(4, bars // 2) if rng.random() < 0.5 else min(32, bars * 2)
            if bars != len(s["chords"]):
                notes.append(f"{s['label']} now {bars} bars")
        s = {**s, "chords": [s["chords"][i % len(s["chords"])] for i in range(bars)]}
        out.append(s)
        repeats = sum(1 for o in out if o["label"] == s["label"])
        if s["energy"] >= 0.75 and repeats < 2 and rng.random() < diverge * 0.35:
            out.append(dict(s))
            notes.append(f"doubled {s['label']}")
    if out and all(s["energy"] >= median_energy - 0.1 for s in out):
        # Keep contrast: a track that never drops needs a breakdown a little past the middle.
        at = max(1, round(len(out) * 0.55))
        source = out[min(at, len(out) - 1)]
        out.insert(at, {**source, "energy": 0.35, "role": "breakdown",
                        "chords": [source["chords"][i % len(source["chords"])] for i in range(8)]})
        notes.append(f"added an 8-bar breakdown before section {at + 2}")
    return [dict(first)] + out + [dict(last)], notes


def realize(plan, spec):
    """Apply a variation spec to a plan: key, mode, reharmonization, tempo, and how far to diverge."""
    rng = np.random.default_rng(spec["seed"])
    diverge = float(spec.get("diverge", 0.0))
    changes = []
    key, mode = spec.get("key", plan["key"]), spec.get("mode", plan["mode"])
    if "key" not in spec and diverge >= 0.3:
        key = int((plan["key"] + rng.choice([7, 5] if diverge < 0.7 else [7, 5, 2, 10, 3, 9])) % 12)
    if "mode" not in spec and diverge >= 0.85:
        mode = "major" if plan["mode"] == "minor" else "minor"
    rate = max(0.35 if spec.get("reharm") else 0.0, 0.7 * diverge)
    progressions = {}
    sections = []
    for s in plan["sections"]:
        if s["label"] not in progressions:
            chords = compose.remap_mode(s["chords"], plan["key"], plan["mode"], key, mode)
            if rate:
                chords = compose.reharmonize(chords, key, mode, rng, rate)
            progressions[s["label"]] = chords
        base = progressions[s["label"]]
        chords = base if len(base) == len(s["chords"]) else compose.remap_mode(s["chords"], plan["key"], plan["mode"], key, mode)
        sections.append({**s, "chords": chords})
    sections, form_changes = reshape_form(sections, diverge, rng)
    changes += form_changes
    low, high = STYLES[spec["style"]]["tempo"]
    source_tempo = plan["tempo"] * (1 + rng.uniform(-1, 1) * 0.08 * diverge)
    tempo = spec.get("tempo") or compose.fit_tempo(source_tempo, low, high)
    return {"key": key, "mode": mode, "meter": 4, "tempo": float(tempo), "sections": sections, "hats": plan.get("hats"),
            "kit": plan.get("kit"), "master": plan.get("master"), "diverge": diverge, "changes": changes}


def default_specs(plan, count, seed, beat_strength=0.3, diverge=0.0):
    order = match_style(plan["tempo"], beat_strength, plan["mode"])
    specs = []
    for i in range(count):
        spec = {"seed": seed + i, "style": order[i % len(order)], "diverge": diverge}
        if i == 1:
            spec["reharm"] = True
        elif i == 2:
            spec["mode"] = "major" if plan["mode"] == "minor" else "minor"
        elif i >= 3:
            rng = np.random.default_rng(seed + i)
            spec["key"] = int((plan["key"] + rng.choice([-5, -3, -2, 2, 3, 5])) % 12)
            spec["reharm"] = bool(rng.random() < 0.5)
        specs.append(spec)
    return specs


def key_name(key, mode):
    return f"{PITCHES[key]} {mode}"


def loudness_match(stereo, target=TARGET_LUFS):
    """Bring a render to the target integrated loudness (FFmpeg EBU R128 meter)."""
    with tempfile.TemporaryDirectory() as tmp:
        probe_path = Path(tmp) / "probe.wav"
        synth.write_wav(probe_path, stereo)
        measured = media.loudness(probe_path).get("integrated_lufs")
    if measured is None:
        return stereo, None
    gain = 10 ** ((target - measured) / 20)
    peak = np.abs(stereo).max() * gain
    if peak > 0.89:
        gain *= 0.89 / peak
    return (stereo * gain).astype(np.float32), measured


def render_variation(plan, spec, out_dir, source_plan=None, mp3=False, title=None):
    """Render one variation into out_dir; returns its description."""
    realized = realize(plan, spec)
    style = spec["style"]
    name = title or f"{style}-{PITCHES[realized['key']].replace('#', 's').lower()}-{realized['mode']}-{spec['seed']}"
    folder = Path(out_dir) / name
    folder.mkdir(parents=True, exist_ok=True)
    notes = compose.arrange(realized, style, seed=spec["seed"])
    audio = compose.render(notes, realized["tempo"], style, seed=spec["seed"],
                           drum_bus=(realized.get("kit") or {}).get("bus"))
    if realized.get("master"):
        from . import master
        audio, _ = master.apply(audio, realized["master"])
    else:
        audio, _ = loudness_match(audio)
    wav = folder / f"{name}.wav"
    synth.write_wav(wav, audio)
    midi.write(folder / f"{name}.mid", notes, realized["tempo"], title=name)
    files = [wav.name, f"{name}.mid"]
    if mp3:
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(wav), "-b:a", "256k", str(wav.with_suffix(".mp3"))], check=True)
        files.append(f"{name}.mp3")
    info = {
        "name": name, "style": style, "key": realized["key"], "mode": realized["mode"], "tempo": realized["tempo"],
        "seconds": round(audio.shape[1] / synth.SR, 1), "seed": spec["seed"], "reharm": bool(spec.get("reharm")),
        "diverge": realized["diverge"], "changes": realized["changes"],
        "folder": str(folder), "wav": str(wav), "files": files, "source": spec.get("source"),
        "form": " → ".join(f"{s['label']}×{len(s['chords'])}" for s in realized["sections"]),
    }
    (folder / "VARIATION.md").write_text(variation_md(info, plan, realized, source_plan is not None), encoding="utf-8")
    (folder / "variation.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    info["audio"] = audio
    return info


def variation_md(info, plan, realized, from_source):
    progressions = {}
    for s in realized["sections"]:
        progressions.setdefault(s["label"], " ".join(package.chord_text(c) for c in s["chords"][:8]))
    reshaped = bool(realized.get("changes"))
    swapped = info["reharm"] or realized.get("diverge", 0) > 0
    kept = (["energy shape"] if reshaped else ["form and bar counts", "energy curve"]) + [
        "chord progression by scale degree" + (" (some chords swapped for neighbours a third away)" if swapped else "")]
    if realized["key"] == plan["key"] and realized["mode"] == plan["mode"]:
        kept.append("key")
    if abs(realized["tempo"] - plan["tempo"]) < 0.5:
        kept.append("tempo")
    lines = [
        f"# {info['name']}", "",
        f"{STYLES[info['style']]['about'].capitalize()}.", "",
        f"- key: {key_name(realized['key'], realized['mode'])} (source: {key_name(plan['key'], plan['mode'])})",
        f"- tempo: {realized['tempo']:.0f} BPM (source: {plan['tempo']:.0f})",
        f"- length: {info['seconds']} s · form: {info['form']}",
        f"- seed: {info['seed']} (same seed, same music)",
        f"- diverge: {realized.get('diverge', 0):.2f}" + (f" · form: {'; '.join(realized['changes'])}" if realized.get("changes") else ""), "",
        "Progressions: " + " | ".join(f"{label}: {prog}" for label, prog in progressions.items()), "",
        ("Kept from the source: " if from_source else "Kept from the plan: ") + ", ".join(kept) + ".",
        "New: melody, voicings, bass line, drum parts, sounds and mix.", "",
        f"Files: {', '.join(info['files'])}. The MIDI file has one track per part, so you can swap in your own instruments.", "",
        "## Rights", "",
        "Every sound was synthesized by rea-audio from code: no samples, loops or soundfonts. The melody and parts were "
        "generated from the seed, not taken from any recording. rea-audio claims no rights in its output. "
        + ("The form and chord progression come from the source; those are generally not protected on their own, "
           "but this is not legal advice." if from_source else ""),
    ]
    return "\n".join(lines) + "\n"


def vary(out_dir, count=3, styles=None, key=None, tempo=None, reharm=False, flip=False, seed=1, mp3=False,
         diverge=0.0, log=print):
    breakdown = pipeline.load(out_dir)
    plan = skeleton(breakdown)
    if plan is None:
        log("no musical skeleton in this breakdown; using a default form at 90 BPM")
        plan = compose.random_plan(np.random.default_rng(seed))
        plan["tempo"] = 90.0
    beat_strength = ((breakdown.get("music") or {}).get("tempo") or {}).get("beat_strength", 0.3)
    if styles or key or tempo or reharm or flip:
        styles = styles or [match_style(plan["tempo"], beat_strength, plan["mode"])[0]]
        if len(styles) == 1:
            styles = styles * count
        specs = []
        for i, style in enumerate(styles):
            if style not in STYLES:
                raise media.AnalysisError(f"unknown style {style}; choose from {', '.join(STYLES)}")
            spec = {"seed": seed + i, "style": style, "reharm": reharm, "diverge": diverge}
            if key:
                spec["key"], spec["mode"] = parse_key(key)
            if flip:
                spec["mode"] = "major" if spec.get("mode", plan["mode"]) == "minor" else "minor"
            if tempo:
                spec["tempo"] = float(tempo)
            specs.append(spec)
    else:
        specs = default_specs(plan, count, seed, beat_strength, diverge)
    target = Path(out_dir) / "variations"
    made = []
    for spec in specs:
        info = render_variation(plan, spec, target, source_plan=plan, mp3=mp3)
        log(f"made {info['name']} ({info['seconds']} s)")
        info.pop("audio")
        made.append(info)
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(target.glob("*/variation.json"))]
    index = ["# Variations", "", f"From {breakdown['source']['name']}.", "",
             "| Name | Style | Key | BPM | Length |", "|---|---|---|---:|---:|"]
    index += [f"| [{r['name']}]({r['name']}/VARIATION.md) | {r['style']} | {key_name(r['key'], r['mode'])} | "
              f"{r['tempo']:.0f} | {r['seconds']} s |" for r in rows]
    (target / "index.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    return made


# Playlists ------------------------------------------------------------------

def camelot(key, mode):
    number = (key * 7 % 12 + 7) % 12 + 1 if mode == "major" else ((key + 3) * 7 % 12 + 7) % 12 + 1
    return number, "B" if mode == "major" else "A"


def transition_cost(a, b):
    (na, la), (nb, lb) = camelot(a["key"], a["mode"]), camelot(b["key"], b["mode"])
    steps = min(abs(na - nb), 12 - abs(na - nb))
    harmonic = steps + (0 if la == lb else 1)
    return harmonic + 8 * abs(np.log(a["tempo"] / b["tempo"]))


def order_tracks(tracks, flow="arc"):
    """Greedy order by key and tempo, steered by intensity: arc (calm, peak past the middle, ease off),
    rise (calm to intense) or fall (intense to calm)."""
    if flow != "arc":
        # Strict direction: whole intensity groups in order; key and tempo steer only inside a group.
        groups = sorted({INTENSITY[t["style"]] for t in tracks}, reverse=flow == "fall")
        order = []
        for level in groups:
            left = [t for t in tracks if INTENSITY[t["style"]] == level]
            while left:
                current = min(left, key=lambda t: transition_cost(order[-1], t) if order else t["tempo"])
                order.append(current)
                left.remove(current)
        return order
    if len(tracks) < 3:
        return sorted(tracks, key=lambda t: INTENSITY[t["style"]])
    left = list(tracks)
    current = min(left, key=lambda t: (INTENSITY[t["style"]], t["tempo"]))
    order = [current]
    left.remove(current)
    n = len(tracks)
    while left:
        x = len(order) / (n - 1)
        target = 0.25 + 0.6 * np.sin(np.pi * x * 0.85)
        current = min(left, key=lambda t: transition_cost(order[-1], t) + 3 * abs(INTENSITY[t["style"]] - target))
        order.append(current)
        left.remove(current)
    return order


def crossfade_mix(tracks, seconds=6.0):
    fade = int(seconds * synth.SR)
    mix = tracks[0]["audio"]
    for t in tracks[1:]:
        nxt = t["audio"]
        f = min(fade, mix.shape[1] // 3, nxt.shape[1] // 3)
        curve = np.linspace(0, np.pi / 2, f, dtype=np.float32)
        overlap = mix[:, -f:] * np.cos(curve) + nxt[:, :f] * np.sin(curve)
        mix = np.concatenate([mix[:, :-f], overlap, nxt[:, f:]], axis=1)
    return mix


def playlist(sources, out_dir, count=8, seed=1, mix=False, mp3=False, styles=None, flow="arc", diverge=0.0, log=print):
    out = Path(out_dir)
    if (out / "playlist.m3u").exists():
        raise media.AnalysisError(f"{out} already holds a playlist; choose another -o")
    plans = []
    for src in sources:
        breakdown = pipeline.load(src)
        plan = skeleton(breakdown)
        if plan is None:
            log(f"{src}: no musical skeleton, skipped")
            continue
        plans.append((breakdown["source"]["name"], plan))
    rng = np.random.default_rng(seed)
    if not plans:
        log("no sources with a skeleton: writing plans from scratch")
        for i in range(count):
            plan = compose.random_plan(rng)
            plan["tempo"] = 100.0
            plans.append((None, plan))
    for style in styles or []:
        if style not in STYLES:
            raise media.AnalysisError(f"unknown style {style}; choose from {', '.join(STYLES)}")
    styles = list(styles or STYLES)
    tracks = []
    for i in range(count):
        source_name, plan = plans[i % len(plans)]
        style = styles[(i + seed) % len(styles)]
        spec = {"seed": seed + i, "style": style, "reharm": bool(i % 2), "source": source_name, "diverge": diverge}
        if i >= len(plans):
            # Neighbours on the Camelot wheel: same key, a fifth up or a fifth down.
            spec["key"] = int((plan["key"] + rng.choice([0, 7, 5])) % 12)
        info = render_variation(plan, spec, out / "tracks", source_plan=plan if source_name else None, mp3=mp3,
                                title=f"{i + 1:02d}-{style}")
        log(f"made {info['name']} ({info['seconds']} s)")
        tracks.append(info)
    ordered = order_tracks(tracks, flow)
    lines = ["#EXTM3U"]
    md = ["# Playlist", "", f"{len(ordered)} tracks, ordered by key (Camelot wheel), tempo and an energy arc. "
          "Every track is synthesized by rea-audio: no samples, no copied melodies. Loudness is matched to "
          f"{TARGET_LUFS:.0f} LUFS.", "",
          f"Flow: {flow}.", "",
          "| # | Track | Style | Key | Camelot | BPM | Length | Skeleton from |", "|---:|---|---|---|---|---:|---:|---|"]
    for i, t in enumerate(ordered, 1):
        rel = Path(t["wav"]).relative_to(out)
        if mp3:
            rel = rel.with_suffix(".mp3")
        lines += [f"#EXTINF:{int(t['seconds'])},rea-audio - {t['name']}", str(rel)]
        number, letter = camelot(t["key"], t["mode"])
        md.append(f"| {i} | {t['name']} | {t['style']} | {key_name(t['key'], t['mode'])} | {number}{letter} | "
                  f"{t['tempo']:.0f} | {t['seconds']} s | {t.get('source') or 'scratch'} |")
    (out / "playlist.m3u").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if mix:
        audio = crossfade_mix(ordered)
        synth.write_wav(out / "mix.wav", audio)
        md += ["", f"Continuous mix: mix.wav ({audio.shape[1] / synth.SR / 60:.1f} min, 6 s equal-power crossfades)."]
    (out / "PLAYLIST.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    for t in tracks:
        t.pop("audio", None)
    return ordered


# Blends ---------------------------------------------------------------------

def _repeats(plan):
    labels = [s["label"] for s in plan["sections"]]
    return len(labels) - len(set(labels))


def _progressions(plan, key, mode):
    """Each distinct label's progression, carried by scale degree into key and mode."""
    seen, out = set(), []
    for s in plan["sections"]:
        if s["label"] in seen:
            continue
        seen.add(s["label"])
        out.append(compose.remap_mode(s["chords"], plan["key"], plan["mode"], key, mode)[:8])
    moving = [p for p in out if len(set(p)) >= 2]
    return moving or out


def blend_plan(sources, form=None, tempo_from=None, key=None, seed=1, log=print):
    """The plan of a new track from several references: form and energy from one, progressions from all,
    tempo from one, hats, drum kit and master from all. Returns (plan, credits for VARIATION.md)."""
    plans = []
    for src in sources:
        breakdown = pipeline.load(src)
        plan = skeleton(breakdown)
        if plan is None:
            log(f"{src}: no musical skeleton, skipped")
            continue
        plans.append((Path(src).name, plan))
    if len(plans) < 2:
        raise media.AnalysisError("blend needs at least two packages with a musical skeleton")

    def pick(index, what):
        if index is None:
            return None
        if not 1 <= index <= len(plans):
            raise media.AnalysisError(f"--{what} must be between 1 and {len(plans)}")
        return plans[index - 1]

    form_name, form_plan = pick(form, "form") or max(plans, key=lambda p: (_repeats(p[1]), len(p[1]["sections"])))
    tempo_name, tempo_plan = pick(tempo_from, "tempo-from") or (form_name, form_plan)
    tonic, mode = parse_key(key) if key else (form_plan["key"], form_plan["mode"])

    pool = []
    for name, plan in plans:
        pool += [(name, p) for p in _progressions(plan, tonic, mode)]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pool))
    assigned, sections = {}, []
    for s in form_plan["sections"]:
        if s["label"] not in assigned:
            assigned[s["label"]] = pool[order[len(assigned) % len(pool)]]
        name, cycle = assigned[s["label"]]
        bars = len(s["chords"])
        sections.append({**s, "chords": [cycle[i % len(cycle)] for i in range(bars)]})
    from . import replay
    grooves = [g for g in (replay.source_groove(src) for src in sources) if g]
    hats = replay.hat_pattern(grooves) if grooves else None
    plan = {"key": tonic, "mode": mode, "meter": 4, "tempo": tempo_plan["tempo"], "sections": sections, "hats": hats}
    # Drums: the sources' fitted kits (drumkit.json, from the drum lab), mixed in seed-drawn proportions.
    kits = [json.loads(p.read_text()) for p in (Path(src) / "drumkit.json" for src in sources) if p.exists()]
    if kits:
        from . import drumlab
        weights = np.random.default_rng([seed, 909]).dirichlet(np.ones(len(kits)) * 0.7)
        plan["kit"] = drumlab.morph([{**k["kit"], "bus": k.get("bus")} for k in kits], weights)
    # Mastering: the references' average tonal balance and loudness.
    from . import master
    plan["master"] = master.target([master.profile(src) for src in sources])

    meta = {"form": form_name, "tempo": tempo_name, "assigned": assigned, "hats": hats, "grooves": len(grooves),
            "key_chosen": bool(key)}
    return plan, meta


def blend(sources, out_dir, form=None, tempo_from=None, key=None, styles=None, seed=1, mp3=False, diverge=0.0, log=print,
          tempo=None):
    """One new track from several references: form from one, progressions from all, tempo from one."""
    plan, meta = blend_plan(sources, form, tempo_from, key, seed, log)
    form_name, tempo_name, assigned, hats = meta["form"], meta["tempo"], meta["assigned"], meta["hats"]
    tonic, mode = plan["key"], plan["mode"]
    out = Path(out_dir)
    made = []
    for i, style in enumerate(styles or [match_style(plan["tempo"], mode=plan["mode"])[0]]):
        if style not in STYLES:
            raise media.AnalysisError(f"unknown style {style}; choose from {', '.join(STYLES)}")
        spec = {"seed": seed + i, "style": style, "diverge": diverge}
        if tempo:
            spec["tempo"] = float(tempo)
        if key:
            spec["key"], spec["mode"] = tonic, mode
        info = render_variation(plan, spec, out, source_plan=plan, mp3=mp3, title=f"blend-{style}-{seed + i}")
        credits = ["", "## Blend", "",
                   f"- form and energy curve: {form_name}",
                   f"- tempo: {tempo_name} ({plan['tempo']:.0f} BPM, fitted to the style)",
                   f"- key: {key_name(tonic, mode)}" + (" (chosen)" if key else f" (from {form_name})")]
        if hats:
            credits.append(f"- hat pattern: measured from {meta['grooves']} sources, off-beat 16ths " + " ".join(str(p) for p in sorted(hats)))
        for label, (name, cycle) in assigned.items():
            credits.append(f"- section {label} progression: {name} · " + " ".join(package.chord_text(c) for c in cycle))
        with open(Path(info["folder"]) / "VARIATION.md", "a", encoding="utf-8") as handle:
            handle.write("\n".join(credits) + "\n")
        info.pop("audio")
        info["blend"] = {"form": form_name, "tempo": tempo_name,
                         "progressions": {label: name for label, (name, _) in assigned.items()}}
        (Path(info["folder"]) / "variation.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
        log(f"made {info['name']} ({info['seconds']} s)")
        made.append(info)
    return made
