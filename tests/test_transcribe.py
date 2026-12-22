import unittest

import numpy as np

from rea_audio import analyze, synth, transcribe


def decimate(y):
    """44.1 kHz to the analysis rate."""
    spec = np.fft.rfft(y)
    return np.fft.irfft(spec[:len(y) // 4 + 1], len(y) // 2).astype(np.float32) / 2


def place(events, seconds):
    """Mix (time, 44.1 kHz sound) pairs."""
    out = np.zeros(int(seconds * synth.SR))
    for t, sound in events:
        a = int(t * synth.SR)
        out[a:a + len(sound)] += sound[:len(out) - a]
    return decimate(out)


class TranscribeTest(unittest.TestCase):
    def test_drums_land_on_their_own_part(self):
        kicks, claps = np.arange(0.5, 11.5, 0.5), np.arange(1.0, 11.5, 1.0)
        y = place([(t, synth.kick(1, 1)) for t in kicks]
                  + [(t, synth.snare(.8, 1)) for t in claps], 12)
        heard = transcribe.drums(y)
        self.assertEqual(len(heard["kick"]), len(kicks))
        self.assertLess(max(abs(t - k) for (t, _), k in zip(heard["kick"], kicks)), 0.01)
        self.assertEqual(len(heard["clap"]), len(claps))
        self.assertLess(max(abs(t - c) for (t, _), c in zip(heard["clap"], claps)), 0.01)

    def test_hats_land_on_time(self):
        hats = np.arange(0.5, 7.5, 0.25)
        heard = transcribe.drums(place([(t, synth.hat(.8, 1)) for t in hats], 8))["hat"]
        self.assertEqual(len(heard), len(hats))
        self.assertLess(max(abs(t - h) for (t, _), h in zip(heard, hats)), 0.01)

    def test_a_bass_line_comes_back(self):
        line = [40, 40, 43, 45, 40, 38, 36, 40]
        y = place([(0.5 + i * .5, synth.bass(n, .4, .9, 1)) for i, n in enumerate(line)], 5)
        heard = transcribe.bass(y)
        self.assertEqual([n for _, _, n, _ in heard], line)
        self.assertLess(max(abs(s - (0.5 + i * .5)) for i, (s, *_) in enumerate(heard)), 0.05)

    def test_short_notes_over_a_rumble_keep_their_octave(self):
        line = [44, 44, 56] * 3
        rumble = .08 * np.sin(2 * np.pi * 48 * np.arange(synth.SR) / synth.SR)
        y = place([(0.5 + i * .11, synth.bass(n, .09, .9, 1, bright=.3, sub=0)) for i, n in enumerate(line)] + [(0.5, rumble)], 2)
        self.assertEqual([n for _, _, n, _ in transcribe.bass(y)], line)

    def test_silence_has_no_notes(self):
        leftovers = .01 * place([(t, synth.kick(1, 1)) for t in (.5, 1, 1.5)], 2)  # what separation leaves in an empty stem
        for y in (np.zeros(analyze.SR * 2, np.float32), leftovers):
            self.assertEqual(transcribe.bass(y), [])
            self.assertFalse(any(transcribe.drums(y).values()))


if __name__ == "__main__":
    unittest.main()
