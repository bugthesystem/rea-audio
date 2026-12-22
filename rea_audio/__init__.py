"""rea-audio: take any track apart, then make new music on its skeleton.

    import rea_audio
    song = rea_audio.decompose("song.mp3")
    song["music"]["tempo"]["bpm"], song["music"]["key"], song["music"]["sections"]
"""

__version__ = "0.4.0"


def decompose(audio, out=None, stems=False):
    """Measure a file and return its breakdown as a dict. With `out`, the AUDIO.md package is kept there."""
    import tempfile
    from . import pipeline
    adapters = ("stems",) if stems else ()
    if out:
        return pipeline.decompose(audio, out, adapters=adapters, log=lambda *a: None)
    if stems:
        raise ValueError("stems are files: give `out` a folder to keep them in")
    with tempfile.TemporaryDirectory() as folder:
        return pipeline.decompose(audio, folder, images=False, log=lambda *a: None)
