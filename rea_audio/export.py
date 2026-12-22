"""Open a breakdown in a music program: MIDI that lines up with the audio, stems, and label tracks.

The MIDI carries a tempo map taken from the track's own beats, so with every file placed at the start
of the project the notes sit on the recording, even when the tempo drifts."""
import csv
import json
import shutil
from bisect import bisect_right
from pathlib import Path

import numpy as np

from . import midi

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


class Grid:
    """Seconds to quarter notes and back, straight lines between bars."""

    def __init__(self, beats, phase=0, meter=4):
        beats = [float(b) for b in beats]
        period = float(np.median(np.diff(beats)))
        lead = int(round(beats[0] / period)) or int(beats[0] > period / 4)  # shorter would need an absurd first tempo
        if lead == 0:  # the first beat is the start of the file
            beats[0] = 0.0
        self.meter = meter
        self.pickup = (lead + phase) % meter  # beats in a shorter first bar, 0 when bars start at once
        # One tempo per bar: beat-level tempo would only write the beat tracker's rounding into the project.
        index = sorted({0, *range(phase, len(beats), meter), len(beats) - 1})
        quarter, seconds = [float(lead + i) for i in index], [beats[i] for i in index]
        if lead:
            quarter, seconds = [0.0] + quarter, [0.0] + seconds
        self.quarter, self.seconds = quarter, seconds

    def _segment(self, points, value):
        return min(max(bisect_right(points, value) - 1, 0), len(points) - 2)

    def to_quarter(self, t):
        i = self._segment(self.seconds, t)
        a, b, x, y = self.seconds[i], self.seconds[i + 1], self.quarter[i], self.quarter[i + 1]
        return x + (t - a) * (y - x) / (b - a)

    def tempos(self):
        """(quarter, bpm) at each change."""
        out = []
        for a, b, x, y in zip(self.seconds, self.seconds[1:], self.quarter, self.quarter[1:]):
            out.append((x, 60 * (y - x) / (b - a)))
        return out


def notes(drums, bass, chords, grid, end):
    """What was heard as notes in quarter notes from the start of the file, by part."""
    out = []

    def add(part, note, start, stop, velocity):
        a, b = grid.to_quarter(max(0.0, start)), grid.to_quarter(min(stop, end))
        if b > a:
            out.append(dict(part=part, note=int(note), start=a, length=b - a, velocity=float(np.clip(velocity, .05, 1))))
    for part, hits in drums.items():
        for t, v in hits:
            add(part, 0, t, t + 0.05, v)
    for start, stop, note, v in bass:
        add("bass", note, start, stop, v)
    for c in chords:
        if c["chord"]:
            root, quality = c["chord"]
            for tone in (0, 3 if quality == "min" else 4, 7):
                add("chords", 48 + root + tone, c["start"], c["end"], .5)
    return out


def chord_name(chord):
    return NAMES[chord[0]] + ("m" if chord[1] == "min" else "") if chord else "N"


def export(out_dir, to=None, separate=False, log=print):
    """Write <package>/project: song.mid, stems, labels and the timeline as CSV. Returns the folder."""
    from . import analyze, media, package, pipeline, replay, transcribe
    out = Path(out_dir)
    to = Path(to or out / "project")
    breakdown = pipeline.load(out)
    music, corrected = package.effective(breakdown)
    beats = music.get("beats") or []
    if len(beats) < 8:
        raise media.AnalysisError("no beat grid in this breakdown, so there is nothing to line up")
    end = breakdown["source"]["duration"]
    chords, sections = music.get("chords") or [], music.get("sections") or []
    bpm, phase, meter = music["tempo"]["bpm"], music.get("downbeat_phase", 0) or 0, music.get("meter", 4)
    step = next((s for s in (2, 0.5) if abs(bpm / s / corrected.get("tempo", bpm) - 1) < 0.04), 1)  # heard at half or double time
    at = np.arange(phase % max(step, 1), len(beats) - 0.99, step)
    beats, phase, bpm = np.interp(at, range(len(beats)), beats).tolist(), int((phase - at[0]) / step) % meter, bpm / step
    grid = Grid(beats, phase, meter)
    stems = replay.find_stems(out, separate=separate)
    source = breakdown["source"]["path"]
    sound = lambda part: media.decode(stems.get(part, source), analyze.SR, 1)[0]
    doubt = {}
    drums, bass = transcribe.drums(sound("drums"), doubt), transcribe.bass(sound("bass"))
    heard = notes(drums, bass, chords, grid, end)

    to.mkdir(parents=True, exist_ok=True)
    title = Path(breakdown["source"]["name"]).stem
    markers = [(grid.to_quarter(s["start"]), f"{s['label']} {s.get('role') or ''}".strip()) for s in sections]
    midi.write(to / "song.mid", heard, bpm, meter=grid.meter, title=title,
               tempos=grid.tempos(), markers=markers, pickup=grid.pickup)
    if stems:
        (to / "stems").mkdir(exist_ok=True)
        for path in next(iter(stems.values())).parent.glob("*.wav"):
            shutil.copyfile(path, to / "stems" / path.name)

    def labels(name, rows):  # Audacity's label format: start, end, text
        (to / name).write_text("".join(f"{a:.6f}\t{b:.6f}\t{text}\n" for a, b, text in rows), encoding="utf-8")
    labels("sections.txt", [(s["start"], s["end"], f"{s['label']} {s.get('role') or ''}".strip()) for s in sections])
    labels("chords.txt", [(c["start"], c["end"], chord_name(c["chord"])) for c in chords])
    labels("beats.txt", [(b, b, str((i - phase) % grid.meter + 1)) for i, b in enumerate(beats)])
    with open(to / "notes.csv", "w", newline="", encoding="utf-8") as handle:
        table = csv.writer(handle)
        table.writerow(["part", "midi_note", "start_quarter", "length_quarters", "velocity"])
        for n in sorted(heard, key=lambda n: (n["part"], n["start"])):
            table.writerow([n["part"], n["note"], round(n["start"], 4), round(n["length"], 4), round(n["velocity"], 3)])
    counts = {}
    for n in heard:
        counts[n["part"]] = counts.get(n["part"], 0) + 1
    log("notes: " + ", ".join(f"{k} {v}" for k, v in counts.items())
        + ("" if stems else "\nno stems yet, so the notes are rough: add --stems"))
    unsure = [part for part in ("kick", "clap") if doubt.get(part, 0) > 0.2]
    if unsure:
        log(f"check by ear: {' and '.join(unsure)}. Many hits are close calls, often because the track has other percussion there")
    (to / "project.json").write_text(json.dumps({"title": title, "bpm": round(bpm, 1), "notes": counts,
                                                 "from_stems": sorted(stems), "close_calls": doubt}, indent=1) + "\n", encoding="utf-8")
    return to
