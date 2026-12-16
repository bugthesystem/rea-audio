import contextlib
import io
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from rea_audio.cli import AnalysisError, dbfs, main, measure, probe


class AudioTests(unittest.TestCase):
    def test_dbfs(self):
        self.assertEqual(dbfs(0), "-inf")
        self.assertEqual(dbfs(32768), "0.0")

    def test_end_to_end_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "audio.wav"
            output = Path(directory) / "AUDIO.md"
            with wave.open(str(source), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(16000)
                audio.writeframes(b"\x00\x00" * 16000 * 10 + b"\x00\x40" * 8000)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main([str(source), "-o", str(output)]), 0)
            text = output.read_text(encoding="utf-8")
            self.assertIn("00:10.000 | -inf", text)
            self.assertIn("00:10.000 | 00:10.500 | -6.0 | -6.0", text)
            self.assertIn("Not analyzed automatically", text)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main([str(source), "-o", str(output)]), 1)
            self.assertEqual(output.read_text(encoding="utf-8"), text)

    def test_invalid_input_is_reported(self):
        with self.assertRaises(AnalysisError):
            probe(Path("/not/a/real/audio/file.wav"))

    def test_missing_ffmpeg_is_reported(self):
        with patch("rea_audio.cli.subprocess.Popen", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(AnalysisError, "ffmpeg not found"):
                measure(Path("audio.wav"))


if __name__ == "__main__":
    unittest.main()
