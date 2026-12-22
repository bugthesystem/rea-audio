"""Learn from a playlist: every track becomes a reference package (breakdown, stems, fitted drum kit,
master profile) that blend and generate can draw on.

Only measurements are kept for making music: structure, harmony, energy, drum fingerprints, tonal
balance. No audio from a reference is ever placed in a new track. Sources: a YouTube or SoundCloud
playlist (read with yt-dlp), a Spotify playlist (its public track list, each track then found by
search), or a text file with one "Artist - Title" or URL per line."""
import json
import re
import shutil
import sys
import urllib.request
from pathlib import Path

from .acoustics import run_checked
from .media import AnalysisError

LIBRARY = Path("out") / "library.json"


def _ytdlp():
    found = shutil.which("yt-dlp") or str(Path(sys.executable).parent / "yt-dlp")
    if not Path(found).exists():
        raise AnalysisError(f"yt-dlp is needed to find tracks: {sys.executable} -m pip install yt-dlp")
    return found


def spotify_tracks(url):
    """A Spotify playlist's public track list, from its embed page: [(search query, title)]."""
    match = re.search(r"playlist[/:]([A-Za-z0-9]+)", url)
    if not match:
        raise AnalysisError(f"not a Spotify playlist link: {url}")
    request = urllib.request.Request(f"https://open.spotify.com/embed/playlist/{match.group(1)}",
                                     headers={"User-Agent": "Mozilla/5.0"})
    page = urllib.request.urlopen(request, timeout=30).read().decode("utf-8", "replace")
    data = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', page, re.S)
    if not data:
        raise AnalysisError("Spotify's page did not carry a track list; paste the tracks as a text file instead")
    found = []

    def walk(node):
        if isinstance(node, dict):
            if isinstance(node.get("trackList"), list):
                for t in node["trackList"]:
                    title, artist = t.get("title"), t.get("subtitle")
                    if title:
                        found.append((f"ytsearch1:{artist} - {title}", f"{artist} - {title}"))
                return
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(json.loads(data.group(1)))
    return found


def playlist_tracks(source):
    """[(what to download, title)] for a playlist link, a text file of tracks or one 'Artist - Title'."""
    path = Path(source)
    if path.exists():
        try:
            lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
        except UnicodeDecodeError:
            raise AnalysisError(f"{source} is not a list of tracks; for an audio file use rea-audio decompose") from None
        return [(l if l.startswith("http") else f"ytsearch1:{l}", l) for l in lines]
    if "spotify.com" in source:
        return spotify_tracks(source)
    if not source.startswith("http"):
        return [(f"ytsearch1:{source}", source)]
    listing = run_checked([_ytdlp(), "--flat-playlist", "-J", source])
    info = json.loads(listing.stdout)
    entries = info.get("entries") or [info]
    return [(e.get("url") or e.get("webpage_url"), e.get("title") or e.get("id")) for e in entries if e]


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "track"


def fetch(target, downloads):
    """Download one track's audio as WAV; returns its path (kept: re-runs skip the download)."""
    meta = run_checked([_ytdlp(), "--no-playlist", "--print", "id", "--skip-download", target]).stdout.split()
    if not meta:
        raise AnalysisError(f"nothing found for {target}")
    folder = Path(downloads) / meta[0]
    wav = folder / "source.wav"
    if not wav.exists():
        folder.mkdir(parents=True, exist_ok=True)
        run_checked([_ytdlp(), "--no-playlist", "-x", "--audio-format", "wav", "-o", str(folder / "source.%(ext)s"), target])
    return wav


def study(wav, out_dir, log=print):
    """Breakdown with stems, fitted drum kit and master profile for one track (each step skipped if done)."""
    from . import drumlab, master, pipeline, replay, synth
    out = Path(out_dir)
    if not (out / "breakdown.json").exists() or not replay.find_stems(out):
        pipeline.decompose(wav, out, adapters=("stems",), images=False, log=lambda *a: None)
    if not (out / "drumkit.json").exists():
        ref = drumlab.reference(out)
        kit, report = {}, {}
        for part, fp in ref["fingerprints"].items():
            kit[part], dist = drumlab.fit(part, fp)
            report[part] = {"before": drumlab.default_distance(part, fp), "after": dist}
        ab = drumlab.ab_clip(out, kit, ref, seconds=14)[0]
        half, gap = int(14 * synth.SR), int(0.6 * synth.SR)
        bus = drumlab.fit_bus(ab[half + gap:], ab[:half])
        (out / "drumkit.json").write_text(json.dumps({"kit": kit, "bus": bus, "distance": report}, indent=1) + "\n")
    master.profile(out)
    replay.source_groove(out)


def learn(source, limit=20, root=Path("out"), log=print):
    """Learn every track of a playlist (up to `limit`); returns the package folders, also kept in library.json."""
    library = json.loads(LIBRARY.read_text()) if LIBRARY.exists() else {}
    learned = []
    for target, title in playlist_tracks(source)[:limit]:
        name = slug(title)
        out = root / name
        try:
            wav = fetch(target, root / "downloads")
            study(wav, out, log)
        except Exception as error:  # one bad track should not stop the playlist
            log(f"  skipped {title}: {error}")
            continue
        library[name] = {"title": title, "from": source, "package": str(out)}
        LIBRARY.write_text(json.dumps(library, indent=1) + "\n")
        learned.append(out)
        log(f"  learned {title} → {out}")
    return learned
