"""Two tracks side by side, by the things that make them feel different: how relentless the kick is, how much the
pattern moves, how many notes the bass uses, how wide and how bright the mix is."""
import numpy as np

from . import analyze, master, media, pipeline, replay, synth, transcribe

WIDE = ((60, 250, "Width below 250 Hz"), (250, 4000, "Width 250 Hz to 4 kHz"), (8000, 16000, "Width above 8 kHz"))


def _pattern(times, starts, length):
    """Which 16ths of each bar are hit: bars x 16."""
    out = np.zeros((len(starts), 16), bool)
    for t in times:
        k = int(np.searchsorted(starts, t + length / 32, side="right")) - 1
        step = int(round((t - starts[k]) / length * 16)) if k >= 0 else 16
        if 0 <= step < 16:
            out[k, step] = True
    return out


def measure(out_dir):
    """The comparable numbers of one package. Notes come from its stems, or from the mix when there are none."""
    package = pipeline.load(out_dir)
    music, source = package.get("music"), package["source"]["path"]
    if not music or not music.get("bars"):
        raise media.AnalysisError(f"{out_dir} has no bars to compare: is it music?")
    stems = replay.find_stems(out_dir)
    sound = lambda part: media.decode(stems.get(part, source), analyze.SR, 1)[0]
    drums, bass = transcribe.drums(sound("drums")), transcribe.bass(sound("bass"))
    starts = np.array([b["start"] for b in music["bars"]])
    length = music["bars"][0]["end"] - starts[0] if len(starts) < 2 else float(np.median(np.diff(starts)))
    hits = {part: _pattern([t for t, _ in drums[part]], starts, length) for part in transcribe.PARTS}
    hits["bass"] = _pattern([b[0] for b in bass], starts, length)
    grid = np.concatenate(list(hits.values()), axis=1)
    changed = lambda gap: 100 * float(np.mean(grid[gap:] != grid[:-gap])) if len(grid) > gap else None
    stereo = media.decode(source, synth.SR, 2)
    mid, side = stereo.mean(axis=0), (stereo[0] - stereo[1]) / 2
    level = [20 * np.log10(np.sqrt(np.mean(mid[int(b["start"] * synth.SR):int(b["end"] * synth.SR)] ** 2)) + 1e-9)
             for b in music["bars"]]
    pitches = np.bincount([n % 12 for _, _, n, _ in bass], minlength=12)
    m, s = master.powers(mid), master.powers(side)
    share = lambda lo, hi: (synth.BANDS[:-1] >= lo * 0.99) & (synth.BANDS[:-1] < hi * 0.99)
    ratio = lambda a, b: float(10 * np.log10((a.sum() + 1e-12) / (b.sum() + 1e-12)))
    rows = {"Tempo, BPM": float((package.get("review") or {}).get("tempo") or music["tempo"]["bpm"]), "Bars": len(starts),
            "Bars without a kick, %": 100 * float(np.mean(hits["kick"].sum(axis=1) < 2)),
            "Loudness range between bars, dB": float(np.percentile(level, 95) - np.percentile(level, 5)),
            "Kicks a bar": float(hits["kick"].sum(axis=1).mean()), "Claps a bar": float(hits["clap"].sum(axis=1).mean()),
            "Hats a bar": float(hits["hat"].sum(axis=1).mean()), "Bass notes a bar": float(hits["bass"].sum(axis=1).mean()),
            "Bass pitches in regular use": int((pitches > 0.05 * max(pitches.sum(), 1)).sum()),
            "Pattern changed since last bar, %": changed(1), "Pattern changed since 8 bars ago, %": changed(8),
            "Below 120 Hz, dB of the mix": ratio(m[share(25, 120)], m), "Above 8 kHz, dB of the mix": ratio(m[share(8000, 16000)], m)}
    rows.update({name + ", dB": ratio(s[share(lo, hi)], m[share(lo, hi)]) for lo, hi, name in WIDE})
    loud = (package.get("sound") or {}).get("loudness") or media.loudness(source)
    rows["Loudness, LUFS"] = loud.get("integrated_lufs")
    return {k: round(v, 1) if isinstance(v, float) else v for k, v in rows.items()}, bool(stems)


def markdown(names, measured):
    lines = ["| | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    lines += [f"| {k} | " + " | ".join(str(m[k]) for m, _ in measured) + " |" for k in measured[0][0]]
    rough = [n for n, (_, stems) in zip(names, measured) if not stems]
    if rough:
        lines += ["", f"No stems for {', '.join(rough)}: its drum and bass rows are heard through the full mix, so they are rough."]
    return "\n".join(lines) + "\n"


def compare(folders):
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    with ThreadPoolExecutor(2) as pool:
        return markdown([Path(f).name for f in folders], list(pool.map(measure, folders)))
