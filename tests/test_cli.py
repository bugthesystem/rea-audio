import contextlib
import io
import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from rea_audio.cli import AnalysisError, dbfs, main, measure, probe, silence_spans


class AudioTests(unittest.TestCase):
    def test_dbfs(self):
        self.assertEqual(dbfs(0), "-inf")
        self.assertEqual(dbfs(32768), "0.0")

    def test_silence_spans_use_dbfs(self):
        windows = [
            (0.0, 1.0, 32768, 32768),
            (1.0, 2.0, 0, 0),
            (2.0, 3.0, 32768, 32768),
        ]
        self.assertEqual(silence_spans(windows), [(1.0, 3.0)])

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
            self.assertIn("Listening review: not provided.", text)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main([str(source), "-o", str(output)]), 1)
            self.assertEqual(output.read_text(encoding="utf-8"), text)

    def test_invalid_input_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing.wav"
            with self.assertRaises(AnalysisError):
                probe(path)

    def test_json_output(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "audio.wav"
            markdown = Path(directory) / "AUDIO.md"
            machine = Path(directory) / "AUDIO.json"
            with wave.open(str(source), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(16000)
                audio.writeframes(b"\x00\x00" * 16000)
            with contextlib.redirect_stdout(io.StringIO()):
                result = main([
                    str(source), "-o", str(markdown),
                    "--window", "1", "--json", str(machine),
                ])
            self.assertEqual(result, 0)
            data = json.loads(machine.read_text(encoding="utf-8"))
            self.assertEqual(data["duration"], 1.0)
            self.assertEqual(len(data["windows"]), 1)
            self.assertEqual(data["windows"][0]["rms_dbfs"], None)

    def test_review_merges_into_report_and_json(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "audio.wav"
            markdown = Path(directory) / "AUDIO.md"
            machine = Path(directory) / "AUDIO.json"
            review = Path(directory) / "review.json"
            with wave.open(str(source), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(16000)
                audio.writeframes(b"\x00\x00" * 16000)
            review.write_text(json.dumps({
                "summary": "A short dialogue clip.",
                "speech": [{"start": 0.25, "text": "One speaker."}],
                "uncertainties": ["Speaker identity unknown."],
            }), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                result = main([
                    str(source), "-o", str(markdown),
                    "--json", str(machine), "--review", str(review),
                ])
            self.assertEqual(result, 0)
            text = markdown.read_text(encoding="utf-8")
            self.assertIn("A short dialogue clip.", text)
            self.assertIn("00:00.250: One speaker.", text)
            data = json.loads(machine.read_text(encoding="utf-8"))
            self.assertEqual(data["review"]["uncertainties"], ["Speaker identity unknown."])

    def test_missing_ffmpeg_is_reported(self):
        with patch("rea_audio.cli.subprocess.Popen", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(AnalysisError, "ffmpeg not found"):
                measure(Path("audio.wav"))


if __name__ == "__main__":
    unittest.main()
