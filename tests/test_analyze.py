import unittest

import numpy as np

from rea_audio import analyze


class Harmony(unittest.TestCase):
    def test_overtones_of_a_bass_note_are_not_a_major_third(self):
        t = np.arange(analyze.SR * 3) / analyze.SR
        saw = sum(np.sin(2 * np.pi * 110 * k * t) / k for k in range(1, 16)).astype(np.float32)
        chroma = analyze.chroma_features(saw)[0].sum(axis=0)
        self.assertLess(chroma[1], 0.15 * chroma[9])  # C# against A


if __name__ == "__main__":
    unittest.main()
