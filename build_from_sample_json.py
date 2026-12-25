#!/usr/bin/env python3
r"""One-command end-to-end builder for any playlist in a workout playlists JSON catalog.

1. Checks your local music library for lossless/local copies first
2. Scrapes only missing tracks from YouTube (best audio-only Opus -> FLAC)
3. Runs the full Workout Audio Modification Pipeline (tempo arc + 16 Hz multi-band AM + EBU R128 mastering)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audio_pipeline import process_playlist_spec
from config import (
    get_default_downloads_dir,
    get_default_music_lib,
    get_default_output_dir,
    get_default_playlists_json,
    get_default_specs_dir,
)
from yt_audio_scraper import (
    download_audio_url,
    find_in_local_library,
    index_local_library,
    search_best_youtube_audio,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build & process a complete workout playlist from a playlists JSON catalog.")
    parser.add_argument(
        "--playlist-json",
        type=Path,
        default=get_default_playlists_json(),
    )
    parser.add_argument(
        "--playlist-id",
        required=True,
        help="Playlist ID in JSON (e.g. iron-time-capsule, b-side, c-team, directors-cut, overclocked).",
    )
    parser.add_argument("--local-lib", type=Path, default=get_default_music_lib())
    parser.add_argument("--download-dir", type=Path, default=get_default_downloads_dir())
    parser.add_argument("--out-root", type=Path, default=get_default_output_dir())
    parser.add_argument("--preset", choices=["literature", "strong", "overdrive"], default="strong")
    parser.add_argument("--mod-freq", type=float, default=16.0)
    parser.add_argument("--format", choices=["mp3", "flac", "wav"], default="mp3")
    parser.add_argument("--no-mix", action="store_true")
    args = parser.parse_args()

    data = json.loads(args.playlist_json.read_text(encoding="utf-8"))
    pl = next((p for p in data.get("playlists", []) if p["id"] == args.playlist_id), None)
    if not pl:
        avail = [p["id"] for p in data.get("playlists", [])]
        raise SystemExit(f"Unknown --playlist-id '{args.playlist_id}'. Available: {avail}")

    indexed = index_local_library(args.local_lib)
    dl_dir = args.download_dir / pl["id"]
    dl_dir.mkdir(parents=True, exist_ok=True)
    archive = args.download_dir / "yt_download_archive.txt"

    resolved_tracks = []
    for tr in pl["tracks"]:
        artist, title = tr["artist"], tr["title"]
        local_hit = find_in_local_library(artist, title, indexed)
        if local_hit:
            print(f"[LOCAL] #{tr['track_number']:02d} {artist} - {title} -> {local_hit}")
            src = str(local_hit)
        else:
            q = tr.get("search_query") or f"{artist} - {title}"
            best = search_best_youtube_audio(q)
            if not best:
                raise RuntimeError(f"Could not resolve YouTube audio for: {q}")
            print(f"[YT-DL] #{tr['track_number']:02d} {q} -> {best.get('title')} (score={best['_rank_score']})")
            res = download_audio_url(
                url=best["_webpage_url"],
                out_dir=dl_dir,
                out_format="flac",
                custom_stem=f"{tr['track_number']:02d} - {artist} - {title}",
                artist_override=artist,
                title_override=title,
                archive_file=archive,
            )
            src = res["output_path"]
            time.sleep(1.2)

        resolved_tracks.append(
            {
                "track_number": tr["track_number"],
                "phase": tr["phase"],
                "artist": artist,
                "title": title,
                "source_path": src,
            }
        )

    spec_dir = get_default_specs_dir()
    spec_dir.mkdir(parents=True, exist_ok=True)
    spec_path = spec_dir / f"resolved_{pl['id']}.json"
    spec_path.write_text(
        json.dumps(
            {
                "id": pl["id"],
                "name": pl["name"],
                "description": pl.get("description", ""),
                "tracks": resolved_tracks,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    out_dir = args.out_root / f"Playlist_{pl['id']}_{args.preset}_16Hz"
    process_playlist_spec(
        spec_path=spec_path,
        out_dir=out_dir,
        preset=args.preset,
        mod_freq_hz=args.mod_freq,
        out_format=args.format,
        make_continuous_mix=not args.no_mix,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
