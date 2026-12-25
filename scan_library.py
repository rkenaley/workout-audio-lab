#!/usr/bin/env python3
"""Scan a local music library and match against a workout playlists JSON catalog."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path

from config import PROJECT_ROOT, get_default_music_lib, get_default_playlists_json

AUDIO_EXTS = {".mp3", ".flac", ".wav", ".m4a", ".ogg", ".opus", ".aac", ".wma", ".alac"}


def norm(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\(.*?\)|\[.*?\]", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def ffprobe_info(path: Path) -> dict:
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(path),
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
        )
        info = json.loads(out)
        fmt = info.get("format", {})
        astreams = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
        a = astreams[0] if astreams else {}
        return {
            "duration": float(fmt.get("duration", 0.0)),
            "bit_rate": int(fmt.get("bit_rate", 0) or 0),
            "sample_rate": int(a.get("sample_rate", 0) or 0),
            "channels": int(a.get("channels", 0) or 0),
            "codec": a.get("codec_name", ""),
        }
    except Exception as e:
        return {"error": str(e)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Index a local music directory and check coverage against a playlist catalog JSON.")
    parser.add_argument("--music-dir", type=Path, default=get_default_music_lib(), help="Root directory of your local music library.")
    parser.add_argument("--playlists-json", type=Path, default=get_default_playlists_json(), help="Path to workout playlists catalog JSON.")
    parser.add_argument("--out-json", type=Path, default=PROJECT_ROOT / "library_index_summary.json", help="Output JSON path for index report.")
    args = parser.parse_args()

    music_root: Path = args.music_dir
    if not music_root.exists():
        raise SystemExit(f"Music directory not found: {music_root}")

    files = []
    for root, _, fnames in os.walk(music_root):
        for f in fnames:
            p = Path(root) / f
            if p.suffix.lower() in AUDIO_EXTS:
                files.append(p)

    exts = Counter(p.suffix.lower() for p in files)
    print(f"Total audio files in {music_root}: {len(files)}")
    print("Extensions:", dict(exts))

    indexed = [(f, norm(str(f.relative_to(music_root))), norm(f.stem)) for f in files]
    match_report = {}

    if args.playlists_json.exists():
        data = json.loads(args.playlists_json.read_text(encoding="utf-8"))
        for pl in data.get("playlists", []):
            hits = []
            misses = []
            for t in pl["tracks"]:
                a_toks = [w for w in norm(t["artist"]).split() if w not in {"ft", "feat", "and", "the"}]
                t_toks = [w for w in norm(t["title"]).split() if w not in {"the", "a", "of", "in", "to", "and"}]
                best = None
                best_score = 0.0
                for f, rel_n, stem_n in indexed:
                    if not t_toks:
                        continue
                    t_hit_stem = sum(1 for w in t_toks if re.search(rf"\b{re.escape(w)}\b", stem_n)) / len(t_toks)
                    if t_hit_stem < 0.65:
                        continue
                    a_hit = sum(1 for w in a_toks if re.search(rf"\b{re.escape(w)}\b", rel_n)) / max(1, len(a_toks))
                    if a_hit < 0.5:
                        continue
                    extra_words = max(0, len(stem_n.split()) - len(t_toks) - 2)
                    mashup_pen = 0.08 if ("collision course" in rel_n or extra_words > 3) else 0.0
                    score = 0.6 * t_hit_stem + 0.4 * a_hit + (0.05 if f.suffix.lower() == ".flac" else 0.0) - mashup_pen
                    if score > best_score:
                        best_score = score
                        best = f
                if best:
                    hits.append({"track": t, "path": str(best), "score": round(best_score, 3)})
                else:
                    misses.append(t)
            match_report[pl["id"]] = {"name": pl["name"], "hits": hits, "misses": misses}
            print(f"\n=== Playlist: {pl['name']} ({len(hits)}/{len(pl['tracks'])} local hits) ===")
            for h in hits:
                t = h["track"]
                print(f"  HIT  #{t['track_number']:02d} [{t['phase']:11s}]: {t['artist']} - {t['title']}")
            for m in misses:
                print(f"  MISS #{m['track_number']:02d} [{m['phase']:11s}]: {m['artist']} - {m['title']}")

    args.out_json.write_text(
        json.dumps(
            {
                "total_files": len(files),
                "extensions": dict(exts),
                "playlist_matches": match_report,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved summary to {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
