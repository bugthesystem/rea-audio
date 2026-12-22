import unittest

import numpy as np

from rea_audio import analyze


class Harmony(unittest.TestCase):
    def test_overtones_of_a_bass_note_are_not_a_major_third(self):
        t = np.arange(analyze.SR * 3) / analyze.SR
        saw = sum(np.sin(2 * np.pi * 110 * k * t) / k for k in range(1, 16)).astype(np.float32)
        chroma = analyze.chroma_features(saw)[0].sum(axis=0)
        self.assertLess(chroma[1], 0.15 * chroma[9])  # C# against A

    def test_major_chord_on_the_root_can_still_be_a_minor_key(self):
        chords = [(8, "maj", 26), (4, "maj", 19), (6, "maj", 17), (8, "min", 16), (8, "maj", 20)]
        segments = [{"chord": (root, quality), "start": 0, "end": bars} for root, quality, bars in chords]
        key, mode, _, _ = analyze.estimate_key(np.roll(analyze.MINOR, 8), segments)
        self.assertEqual((analyze.PITCHES[key], mode), ("G#", "minor"))


if __name__ == "__main__":
    unittest.main()
