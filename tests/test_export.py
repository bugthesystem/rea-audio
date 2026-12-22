import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rea_audio import export, midi


def read(path):
    """Notes and markers of a MIDI file in seconds, following its tempo map: an independent reader."""
    data = Path(path).read_bytes()
    ppq = struct.unpack(">H", data[12:14])[0]
    tracks, at = [], 14
    while at < len(data):
        size = struct.unpack(">I", data[at + 4:at + 8])[0]
        chunk, at, i, tick, events = data[at + 8:at + 8 + size], at + 8 + size, 0, 0, []
        while i < len(chunk):
            delta = 0
            while True:
                byte = chunk[i]; i += 1
                delta = delta << 7 | byte & 127
                if byte < 128:
                    break
            tick += delta
            status = chunk[i]
            if status == 0xFF:
                kind, length = chunk[i + 1], chunk[i + 2]
                events.append((tick, kind, chunk[i + 3:i + 3 + length])); i += 3 + length
            else:
                size_ = 2 if status & 0xF0 == 0xC0 else 3
                events.append((tick, status, chunk[i + 1:i + size_])); i += size_
        tracks.append(events)
    tempos = [(t, int.from_bytes(d, "big") / 1e6) for t, k, d in tracks[0] if k == 0x51]

    def seconds(tick):
        total = 0.0
        for n, (start, us) in enumerate(tempos):
            stop = tempos[n + 1][0] if n + 1 < len(tempos) else tick
            total += max(0, min(tick, stop) - start) / ppq * us
        return total
    notes = [(seconds(t), k & 15, d[0]) for tr in tracks[1:] for t, k, d in tr if k & 0xF0 == 0x90 and d[1]]
    return sorted(notes), [(seconds(t), d.decode()) for t, k, d in tracks[0] if k == 6], [(t / ppq, d[0]) for t, k, d in tracks[0] if k == 0x58]


class ExportTest(unittest.TestCase):
    def test_midi_stays_on_a_drifting_recording(self):
        for first, phase in ((0.476, 3), (0.01, 0), (1.9, 2), (0.3, 1), (0.2, 0)):
            period = 0.46 + 0.03 * np.sin(np.arange(200) / 25)  # drifts between 122 and 140 BPM
            beats = np.concatenate([[first], first + np.cumsum(period)])
            grid = export.Grid(beats, phase)
            drums = {"kick": [(float(t), .9) for t in beats[:200]]}
            bass = [(float(t) + .2, float(t) + .4, 40, .7) for t in beats[:200:2]]
            chords = [{"start": float(beats[phase]), "end": float(beats[phase + 16]), "chord": (9, "min")}]
            with tempfile.TemporaryDirectory() as d:
                midi.write(Path(d) / "x.mid", export.notes(drums, bass, chords, grid, 999), 130, tempos=grid.tempos(),
                           markers=[(grid.to_quarter(float(beats[phase])), "A verse")], pickup=grid.pickup)
                notes, markers, meters = read(Path(d) / "x.mid")
            kicks = np.array([t for t, ch, n in notes if ch == 9])
            self.assertEqual(len(kicks), 200)
            self.assertLess(np.abs(kicks[1:] - beats[1:200]).max(), 0.008)  # 8 ms, well under a 16th
            self.assertAlmostEqual(markers[0][0], beats[phase], delta=0.005)
            second = grid.to_quarter(float(beats[1]))
            self.assertAlmostEqual(second, round(second), delta=0.05)
            # The first downbeat sits on a bar line.
            quarter = grid.to_quarter(float(beats[phase]))
            self.assertAlmostEqual((quarter - (meters[1][0] if grid.pickup else 0)) % 4, 0, delta=0.03)
            self.assertEqual(sorted(n for t, ch, n in notes if ch != 9 and n > 41), [57, 60, 64])


if __name__ == "__main__":
    unittest.main()
