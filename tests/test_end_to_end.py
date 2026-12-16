import array
import contextlib
import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

from rea_audio.cli import main


def write_wave(path, duration, amplitude):
    samples = array.array("h", (
        round(amplitude * math.sin(2 * math.pi * 440 * i / 16000))
        for i in range(round(16000 * duration))
    ))
    if sys.byteorder != "little":
        samples.byteswap()
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(16000)
        file.writeframes(samples.tobytes())


class EndToEndTests(unittest.TestCase):
    def test_analysis_to_render(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "reference.wav"
            replacement = root / "replacement.wav"
            write_wave(source, 3, 5000)
            write_wave(replacement, 1, 10000)
            review = root / "review.json"
            review.write_text(json.dumps({
                "summary": "A test tone.",
                "tracks": [{"description": "Replacement", "start": 0.5, "duration": 1}],
            }), encoding="utf-8")
            package = root / "package"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["decompose", str(source), "-o", str(package),
                                       "--window", "1", "--review", str(review)]), 0)
            analysis = json.loads((package / "analysis.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(analysis["duration"], 3, places=2)
            plan_path = package / "plan.json"
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            plan["tracks"][0]["file"] = "../replacement.wav"
            plan["tracks"][0]["gain_db"] = -6
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            output = root / "remake.wav"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["render", str(plan_path), "-o", str(output)]), 0)
            result = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(output), "-f", "s16le", "-"],
                capture_output=True, check=True,
            )
            samples = array.array("h")
            samples.frombytes(result.stdout)
            if sys.byteorder != "little":
                samples.byteswap()
            self.assertEqual(len(samples), 3 * 48000 * 2)
            self.assertEqual(max(map(abs, samples[:int(0.45 * 48000) * 2])), 0)
            middle = samples[int(0.75 * 48000) * 2:int(1.25 * 48000) * 2]
            self.assertGreater(max(map(abs, middle)), 2000)
            self.assertEqual(max(map(abs, samples[int(1.6 * 48000) * 2:])), 0)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["render", str(plan_path), "-o", str(output)]), 1)


if __name__ == "__main__":
    unittest.main()
