import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from rea_audio import acoustics, media, synth


class StemsTest(unittest.TestCase):
    def test_an_mp3_is_separated_on_the_same_clock_as_the_analysis(self):
        real, given = acoustics.run_checked, {}

        def run(command, *args, **kwargs):
            if "demucs" not in command:
                return real(command, *args, **kwargs)
            given["name"] = Path(command[-1]).name
            given["audio"] = media.decode(command[-1], 44100, 2)

        with tempfile.TemporaryDirectory() as d:
            wav, mp3 = Path(d) / "a.wav", Path(d) / "my song.mp3"
            hit = synth.kick(1, 1)
            y = np.zeros((2, 44100 * 2))
            y[:, 22050:22050 + len(hit)] = hit[:66150] * .5
            synth.write_wav(wav, y)
            subprocess.run(["ffmpeg", "-v", "error", "-i", str(wav), str(mp3)], check=True)
            with mock.patch.object(acoustics, "run_checked", run):
                acoustics.stems(mp3, Path(d) / "out")
            self.assertEqual(given["name"], "my song.wav")
            np.testing.assert_allclose(given["audio"], media.decode(mp3, 44100, 2), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
