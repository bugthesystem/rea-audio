import tempfile
import unittest
from pathlib import Path

import numpy as np

from rea_audio import compare, pipeline, synth

BEAT = 60 / 125


class CompareTest(unittest.TestCase):
    def package(self, folder, name, kick_until):
        """32 bars of kick, hats and a one-note bass, with the kick leaving after `kick_until` beats."""
        y = np.zeros((2, int(130 * BEAT * synth.SR)))
        for i in range(128):
            for t, hit in ((i, synth.kick(1, 1) if i < kick_until else None), (i + .5, synth.hat(.5, i)), (i + .5, synth.bass(40, .15, .5, 1))):
                if hit is not None:
                    a = int(t * BEAT * synth.SR)
                    y[:, a:a + len(hit)] += .4 * hit[:y.shape[1] - a]
        synth.write_wav(Path(folder) / f"{name}.wav", y)
        pipeline.decompose(Path(folder) / f"{name}.wav", Path(folder) / name, images=False, log=lambda *a: None)
        return Path(folder) / name

    def test_a_kick_that_leaves_shows(self):
        with tempfile.TemporaryDirectory() as d:
            steady, broken = self.package(d, "steady", 128), self.package(d, "broken", 64)
            (a, _), (b, _) = compare.measure(steady), compare.measure(broken)
            self.assertLess(a["Bars without a kick, %"], 7)
            self.assertAlmostEqual(b["Bars without a kick, %"], 50, delta=8)
            self.assertEqual(a["Bass pitches in regular use"], 1)
            self.assertLess(a["Width above 8 kHz, dB"], -60)
            self.assertIn("| steady | broken |", compare.compare([steady, broken]))


if __name__ == "__main__":
    unittest.main()
