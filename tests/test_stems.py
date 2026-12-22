import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from rea_audio import acoustics, media, synth


class StemsTest(unittest.TestCase):
    def test_stems_keep_the_clock_and_the_level_of_the_track(self):
        real = acoustics.run_checked

        def run(command, *args, **kwargs):
            if "demucs" not in command:
                return real(command, *args, **kwargs)
            folder = Path(command[command.index("-o") + 1]) / "htdemucs" / Path(command[-1]).stem
            folder.mkdir(parents=True)  # stand-in for demucs: a stem three times as loud, cut at full scale
            real(["ffmpeg", "-v", "error", "-i", command[-1], "-af", "volume=3", "-c:a", "pcm_s24le",
                  str(folder / "drums.wav")])

        with tempfile.TemporaryDirectory() as d:
            wav, mp3 = Path(d) / "a.wav", Path(d) / "my song.mp3"
            hit = synth.kick(1, 1)
            y = np.zeros((2, 44100 * 2))
            y[:, 22050:22050 + len(hit)] = hit[:66150] * .5
            synth.write_wav(wav, y)
            subprocess.run(["ffmpeg", "-v", "error", "-i", str(wav), str(mp3)], check=True)
            with mock.patch.object(acoustics, "run_checked", run):
                files = acoustics.stems(mp3, Path(d) / "out")["stem_files"]
            self.assertEqual([Path(f).relative_to(d).as_posix() for f in files], ["out/htdemucs/my song/drums.wav"])
            stem = media.decode(files[0], 44100, 2)
            self.assertGreater(np.abs(stem).max(), 1.2)
            np.testing.assert_allclose(stem, 3 * media.decode(mp3, 44100, 2), atol=1e-5)


if __name__ == "__main__":
    unittest.main()
