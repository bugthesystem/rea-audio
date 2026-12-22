import tempfile
import unittest
from pathlib import Path

from rea_audio import learn


class LearnTest(unittest.TestCase):
    def test_text_file_lists_searches_and_links(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "list.txt"
            f.write_text("# my picks\nColyn - Lightyears\n\nhttps://soundcloud.com/a/b\n")
            tracks = learn.playlist_tracks(str(f))
        self.assertEqual(tracks, [("ytsearch1:Colyn - Lightyears", "Colyn - Lightyears"),
                                  ("https://soundcloud.com/a/b", "https://soundcloud.com/a/b")])

    def test_plain_track_name(self):
        self.assertEqual(learn.playlist_tracks("Colyn - Lightyears"), [("ytsearch1:Colyn - Lightyears", "Colyn - Lightyears")])

    def test_slug(self):
        self.assertEqual(learn.slug("Colyn - Lightyears (Original Mix)"), "colyn-lightyears-original-mix")


if __name__ == "__main__":
    unittest.main()
