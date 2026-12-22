import unittest

from rea_audio import engines


def plan(energies, bars=64, tempo=130.0):
    return {"key": 5, "mode": "minor", "tempo": tempo, "meter": 4,
            "sections": [{"label": chr(65 + i), "energy": e, "chords": [(5, "min"), (1, "maj")] * (bars // 2)}
                         for i, e in enumerate(energies)]}


class EnginesTest(unittest.TestCase):
    def test_plan_fits_elevenlabs_limits(self):
        realized = plan([0.4, 0.9, 0.3, 0.6], bars=72)  # four 133 s sections, each split in two
        sections = engines.describe(realized, "techno")
        chunks = engines.elevenlabs_body(sections, realized, "techno")["composition_plan"]["chunks"]
        self.assertLessEqual(len(chunks), 30)
        self.assertTrue(all(3000 <= c["duration_ms"] <= 120000 for c in chunks))
        total = sum(c["duration_ms"] for c in chunks) / 1000
        self.assertAlmostEqual(total, sum(s["seconds"] for s in sections), delta=1)
        self.assertIn("F minor", chunks[0]["positive_styles"])
        self.assertIn("Db", chunks[0]["text"])  # spelled in the key, not C#

    def test_roles_follow_the_energy_curve(self):
        roles = [s["role"] for s in engines.describe(plan([0.4, 0.6, 0.9, 0.3, 0.6, 0.95, 0.5]), "techno")]
        self.assertEqual(roles[0], "intro")
        self.assertEqual(roles[-1], "outro")
        self.assertEqual(roles[3], "breakdown")
        self.assertEqual(roles[2], "drop")

    def test_too_long_is_refused(self):
        realized = plan([0.5] * 12, bars=128, tempo=100)
        with self.assertRaises(ValueError):
            engines.elevenlabs_body(engines.describe(realized, "techno"), realized, "techno")


if __name__ == "__main__":
    unittest.main()
