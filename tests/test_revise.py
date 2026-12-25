import unittest

from rea_audio import revise
from rea_audio.media import AnalysisError


class ReviseTest(unittest.TestCase):
    def test_redo_keeps_the_rest_in_pieces_the_engine_takes(self):
        chunks = revise.redo_plan("s", 392000, 120000, 160000, ["bigger drop"])["composition_plan"]["chunks"]
        new = [c for c in chunks if "text" in c]
        self.assertEqual(len(new), 1)
        self.assertEqual(new[0]["duration_ms"], 40000)
        self.assertEqual(sum(c["range"]["end_ms"] - c["range"]["start_ms"] for c in chunks if "range" in c) + 40000, 392000)
        self.assertTrue(all(c["range"]["end_ms"] - c["range"]["start_ms"] <= 120000 for c in chunks if "range" in c))

    def test_redo_refuses_a_passage_outside_the_limits(self):
        with self.assertRaises(AnalysisError):
            revise.redo_plan("s", 60000, 10000, 10500, ["x"])
        with self.assertRaises(AnalysisError):
            revise.redo_plan("s", 60000, 50000, 70000, ["x"])

    def test_times(self):
        self.assertEqual(revise.seconds("1:35.5"), 95.5)
        self.assertEqual(revise.seconds("90"), 90)


if __name__ == "__main__":
    unittest.main()
