#!/usr/bin/env python3
r"""High-Quality YouTube Audio-Only Scraper for Workout Audio Lab.

Features:
- Best native audio-only selection (Opus 48kHz / AAC), zero wasteful video download
- Output formats: flac (ideal for DSP input), mp3 (320k CBR + ID3 + cover art), opus (lossless remux), m4a
- Intelligent studio-audio search ranking (prefers Official Audio / Topic channels; filters out live, covers,
  slowed+reverb, nightcore, reactions, and 1-hour loops)
- Automatic chapter splitting for long workout mixes (e.g., The Presidential Pump series), including
  fallback parsing of timestamped tracklists in the video description
- Local music library deduplication + persistent download archive so re-runs are idempotent
- Batch downloading directly from workout_playlists.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yt_dlp

from config import get_default_downloads_dir, get_default_music_lib

DEFAULT_OUT_DIR = get_default_downloads_dir()
DEFAULT_LOCAL_LIB = get_default_music_lib()

PRESETS: dict[str, list[dict[str, Any]]] = {
    "300-violins": [
        {
            "label": "Jorge Quintero - 300 Violin Orchestra",
            "url": "https://www.youtube.com/watch?v=fCebJodm0lY",
            "artist": "Jorge Quintero",
            "title": "300 Violin Orchestra",
            "split_chapters": False,
        }
    ],
    "presidential-pump": [
        {
            "label": "The Presidential Pump I (Epic Classical Workout)",
            "url": "https://www.youtube.com/watch?v=sl9OmHy6c6o",
            "artist": "History Unleashed",
            "title": "The Presidential Pump",
            "split_chapters": True,
        },
        {
            "label": "The Presidential Pump II (Epic Orchestral Workout)",
            "url": "https://www.youtube.com/watch?v=5e9N6it3aFI",
            "artist": "History Unleashed",
            "title": "The Presidential Pump II",
            "split_chapters": True,
        },
        {
            "label": "The Presidential Pump III (Epic Pre-Battle Workout)",
            "url": "https://www.youtube.com/watch?v=Kvik5jO0y84",
            "artist": "History Unleashed",
            "title": "The Presidential Pump III",
            "split_chapters": True,
        },
    ],
}

PENALTY_KEYWORDS = [
    "live at",
    "live in",
    "live performance",
    "concert",
    "cover",
    "karaoke",
    "reaction",
    "slowed",
    "reverb",
    "nightcore",
    "sped up",
    "8d audio",
    "1 hour",
    "10 hours",
    "loop",
    "tutorial",
    "piano version",
    "acoustic",
    "bass boosted",
    "clean version",
    "radio edit",
    "chipmunk",
    "parody",
]

BONUS_KEYWORDS = [
    "official audio",
    "audio",
    "remastered",
    "hq",
    "high quality",
    "explicit",
]


def sanitize_filename(name: str) -> str:
    name = re.sub(r'[<>:"/\\|?*]+', "_", name)
    name = re.sub(r"\s+", " ", name).strip(" .")
    return name[:140]


def norm_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\(.*?\)|\[.*?\]", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def score_candidate(entry: dict[str, Any], query: str, allow_long: bool = False) -> float:
    title = (entry.get("title") or "").lower()
    channel = (entry.get("channel") or entry.get("uploader") or "").lower()
    dur = entry.get("duration") or 0
    views = entry.get("view_count") or 0
    q_lower = query.lower()

    score = 0.0

    # Token overlap with query
    q_tokens = [t for t in norm_text(query).split() if len(t) > 1]
    t_norm = norm_text(f"{title} {channel}")
    if q_tokens:
        overlap = sum(1 for t in q_tokens if t in t_norm) / len(q_tokens)
        score += 45.0 * overlap

    # Official Topic / VEVO / Verified Audio preference
    if channel.endswith(" - topic"):
        score += 32.0
    elif "vevo" in channel:
        score += 18.0
    if entry.get("channel_is_verified"):
        score += 8.0

    for kw in BONUS_KEYWORDS:
        if kw in title:
            score += 6.0

    # Penalize non-studio / meme edits unless explicitly asked for in query
    for kw in PENALTY_KEYWORDS:
        if kw in title and kw not in q_lower:
            score -= 28.0

    if "remix" in title and "remix" not in q_lower:
        score -= 22.0
    elif "remix" in q_lower and "remix" in title:
        score += 18.0
    if "instrumental" in title and "instrumental" not in q_lower:
        score -= 18.0

    # Duration sanity for standard songs
    if not allow_long:
        if dur < 75:
            score -= 40.0
        elif 110 <= dur <= 420:
            score += 14.0
        elif dur > 540:
            score -= 35.0
    else:
        if dur >= 600:
            score += 10.0

    # Log-scaled popularity tie-breaker
    if views > 0:
        import math

        score += min(16.0, math.log10(views + 1) * 2.2)

    return score


def _js_runtime_opts() -> dict[str, Any]:
    node_path = shutil.which("node")
    if node_path:
        return {
            "js_runtimes": {"node": {"path": node_path}},
            "remote_components": ["ejs:github"],
        }
    return {}


def search_best_youtube_audio(query: str, max_candidates: int = 8, allow_long: bool = False) -> dict[str, Any] | None:
    """Search YouTube and rank candidates to pick the cleanest studio audio upload."""
    search_spec = f"ytsearch{max_candidates}:{query} official audio"
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "skip_download": True,
        **_js_runtime_opts(),
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(search_spec, download=False)
    entries = (info or {}).get("entries") or []
    if not entries:
        return None

    scored = []
    for e in entries:
        if not e or not e.get("id"):
            continue
        s = score_candidate(e, query, allow_long=allow_long)
        scored.append((s, e))
    scored.sort(key=lambda x: x[0], reverse=True)
    best_score, best = scored[0]
    best["_rank_score"] = round(best_score, 2)
    best["_webpage_url"] = best.get("webpage_url") or f"https://www.youtube.com/watch?v={best['id']}"
    return best


def parse_description_chapters(description: str, total_duration: float) -> list[dict[str, Any]]:
    """Fallback parser for YouTube descriptions with MM:SS or HH:MM:SS tracklists."""
    if not description:
        return []
    pattern = re.compile(r"(?m)^\s*(?:[\d]+\.?\s*)?(?:\[)?(\d{1,2}:\d{2}(?::\d{2})?)(?:\])?\s*[-–—|:]?\s*(.+?)\s*$")
    raw: list[tuple[float, str]] = []
    for m in pattern.finditer(description):
        ts_str, label = m.group(1), m.group(2).strip()
        parts = [int(p) for p in ts_str.split(":")]
        if len(parts) == 2:
            sec = parts[0] * 60 + parts[1]
        else:
            sec = parts[0] * 3600 + parts[1] * 60 + parts[2]
        if sec < total_duration and len(label) >= 2:
            raw.append((float(sec), label))
    # Sort and deduplicate monotonically increasing timestamps
    raw.sort(key=lambda x: x[0])
    chapters: list[dict[str, Any]] = []
    for i, (start, title) in enumerate(raw):
        end = raw[i + 1][0] if i + 1 < len(raw) else float(total_duration)
        if end - start >= 15.0:
            chapters.append({"start_time": start, "end_time": end, "title": title})
    return chapters


def split_audio_by_chapters(
    audio_path: Path,
    chapters: list[dict[str, Any]],
    out_dir: Path,
    out_format: str,
    album_name: str,
    artist_default: str,
) -> list[dict[str, Any]]:
    """Split a long downloaded audio mix into individual tagged chapter tracks with FFmpeg."""
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for idx, ch in enumerate(chapters, start=1):
        start = float(ch["start_time"])
        end = float(ch["end_time"])
        title = str(ch["title"]).strip()
        safe = sanitize_filename(f"{idx:02d} - {title}")
        dest = out_dir / f"{safe}.{out_format}"

        codec_args = {
            "flac": ["-c:a", "flac", "-compression_level", "5"],
            "mp3": ["-c:a", "libmp3lame", "-b:a", "320k"],
            "opus": ["-c:a", "libopus", "-b:a", "192k"],
            "m4a": ["-c:a", "aac", "-b:a", "256k"],
            "wav": ["-c:a", "pcm_s16le"],
        }.get(out_format, ["-c:a", "flac"])

        cmd = [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start:.3f}",
            "-to",
            f"{end:.3f}",
            "-i",
            str(audio_path),
            *codec_args,
            "-metadata",
            f"title={title}",
            "-metadata",
            f"album={album_name}",
            "-metadata",
            f"artist={artist_default}",
            "-metadata",
            f"track={idx}/{len(chapters)}",
            str(dest),
        ]
        if not dest.exists():
            subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL)
        outputs.append(
            {
                "track_number": idx,
                "title": title,
                "start_s": round(start, 2),
                "end_s": round(end, 2),
                "duration_s": round(end - start, 2),
                "path": str(dest),
            }
        )
    return outputs


def download_audio_url(
    url: str,
    out_dir: Path,
    out_format: str = "flac",
    custom_stem: str | None = None,
    artist_override: str | None = None,
    title_override: str | None = None,
    split_chapters: bool = False,
    archive_file: Path | None = None,
    keep_full_on_split: bool = True,
) -> dict[str, Any]:
    """Download the highest-quality audio-only stream from YouTube."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # Probe metadata first so we know stream bitrates, duration, and chapters
    probe_opts = {"quiet": True, "no_warnings": True, "noplaylist": True, **_js_runtime_opts()}
    with yt_dlp.YoutubeDL(probe_opts) as ydl:
        meta = ydl.extract_info(url, download=False)

    vid_id = meta.get("id", "unknown")
    vid_title = title_override or meta.get("title") or vid_id
    vid_artist = artist_override or meta.get("artist") or meta.get("channel") or meta.get("uploader") or "Unknown"
    duration = float(meta.get("duration") or 0.0)

    # Inspect best available audio-only stream
    audio_fmts = [
        f
        for f in (meta.get("formats") or [])
        if f.get("acodec") not in (None, "none") and f.get("vcodec") in (None, "none")
    ]
    audio_fmts.sort(key=lambda x: (1 if str(x.get("acodec", "")).startswith("opus") else 0, x.get("abr") or 0), reverse=True)
    best_fmt = audio_fmts[0] if audio_fmts else {}

    stem = sanitize_filename(custom_stem or f"{vid_artist} - {vid_title}")
    outtmpl = str(out_dir / f"{stem}.%(ext)s")

    # Configure postprocessors for highest audio fidelity
    postprocessors: list[dict[str, Any]] = []
    if out_format == "opus":
        postprocessors.append({"key": "FFmpegExtractAudio", "preferredcodec": "opus", "preferredquality": "0"})
    elif out_format == "mp3":
        postprocessors.append({"key": "FFmpegExtractAudio", "preferredcodec": "mp3", "preferredquality": "320"})
    elif out_format == "flac":
        postprocessors.append({"key": "FFmpegExtractAudio", "preferredcodec": "flac"})
    elif out_format == "m4a":
        postprocessors.append({"key": "FFmpegExtractAudio", "preferredcodec": "m4a", "preferredquality": "256"})
    elif out_format == "wav":
        postprocessors.append({"key": "FFmpegExtractAudio", "preferredcodec": "wav"})

    can_embed_thumb = out_format in {"mp3", "m4a", "flac", "opus"} and bool(importlib.util.find_spec("mutagen"))
    postprocessors.append({"key": "FFmpegMetadata", "add_metadata": True})
    if can_embed_thumb:
        postprocessors.append({"key": "EmbedThumbnail"})

    ydl_opts: dict[str, Any] = {
        # Best audio-only stream: prefer Opus 48kHz highest bitrate, fallback best m4a/bestaudio
        "format": "bestaudio[acodec^=opus]/bestaudio[ext=webm]/bestaudio[ext=m4a]/bestaudio/best",
        "outtmpl": outtmpl,
        "noplaylist": True,
        "writethumbnail": can_embed_thumb,
        "postprocessors": postprocessors,
        "postprocessor_args": {"ffmpeg": ["-nostdin"]},
        "retries": 5,
        "fragment_retries": 5,
        "quiet": False,
        "no_warnings": False,
        "noprogress": True,
        **_js_runtime_opts(),
    }
    if archive_file is not None:
        ydl_opts["download_archive"] = str(archive_file)

    expected_path = out_dir / f"{stem}.{out_format}"
    if not expected_path.exists():
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])

    # Resolve actual produced file path
    final_path = expected_path
    if not final_path.exists():
        matches = sorted(out_dir.glob(f"{stem}.*"))
        audio_matches = [m for m in matches if m.suffix.lower() in {".flac", ".mp3", ".opus", ".m4a", ".wav", ".webm"}]
        if audio_matches:
            final_path = audio_matches[0]

    # Clean stray thumbnail files if any remained
    for ext in (".webp", ".jpg", ".png"):
        thumb = out_dir / f"{stem}{ext}"
        if thumb.exists():
            try:
                thumb.unlink()
            except OSError:
                pass

    chapters = meta.get("chapters") or parse_description_chapters(meta.get("description") or "", duration)
    chapter_tracks: list[dict[str, Any]] = []
    if split_chapters and chapters and final_path.exists():
        chap_dir = out_dir / f"{stem}_chapters"
        chapter_tracks = split_audio_by_chapters(
            audio_path=final_path,
            chapters=chapters,
            out_dir=chap_dir,
            out_format=out_format,
            album_name=vid_title,
            artist_default=vid_artist,
        )
        if not keep_full_on_split and chapter_tracks:
            try:
                final_path.unlink()
            except OSError:
                pass

    return {
        "video_id": vid_id,
        "url": url,
        "title": vid_title,
        "artist": vid_artist,
        "channel": meta.get("channel") or meta.get("uploader"),
        "duration_s": round(duration, 2),
        "source_stream": {
            "format_id": best_fmt.get("format_id"),
            "acodec": best_fmt.get("acodec"),
            "abr_kbps": best_fmt.get("abr"),
            "asr_hz": best_fmt.get("asr"),
            "ext": best_fmt.get("ext"),
        },
        "output_path": str(final_path),
        "chapter_count": len(chapters),
        "chapter_tracks": chapter_tracks,
    }


def index_local_library(lib_root: Path) -> list[tuple[Path, str]]:
    audio_exts = {".mp3", ".flac", ".wav", ".m4a", ".ogg", ".opus", ".aac"}
    items = []
    if not lib_root.exists():
        return items
    for root, _, fnames in os.walk(lib_root):
        for fn in fnames:
            p = Path(root) / fn
            if p.suffix.lower() in audio_exts:
                items.append((p, norm_text(str(p.relative_to(lib_root)))))
    return items


def find_in_local_library(artist: str, title: str, indexed: list[tuple[Path, str]]) -> Path | None:
    a_toks = [w for w in norm_text(artist).split() if w not in {"ft", "feat", "and", "the"}]
    t_toks = [w for w in norm_text(title).split() if w not in {"the", "a", "of", "in", "to", "and"}]
    if not t_toks:
        return None
    best_p, best_s = None, 0.0
    for p, rel_n in indexed:
        stem_n = norm_text(p.stem)
        t_hit = sum(1 for w in t_toks if re.search(rf"\b{re.escape(w)}\b", stem_n)) / len(t_toks)
        if t_hit < 0.7:
            continue
        a_hit = sum(1 for w in a_toks if re.search(rf"\b{re.escape(w)}\b", rel_n)) / max(1, len(a_toks))
        if a_hit < 0.5:
            continue
        # Prefer exact studio track stem over mashups/collabs when available
        extra_words = max(0, len(stem_n.split()) - len(t_toks) - 2)
        mashup_penalty = 0.08 if ("collision course" in rel_n or extra_words > 3) else 0.0
        score = 0.6 * t_hit + 0.4 * a_hit + (0.05 if p.suffix.lower() == ".flac" else 0.0) - mashup_penalty
        if score > best_s:
            best_s = score
            best_p = p
    return best_p


def main() -> int:
    parser = argparse.ArgumentParser(
        description="High-quality YouTube audio-only scraper for personal workout playlists."
    )
    parser.add_argument("--url", nargs="+", help="One or more YouTube video/playlist URLs.")
    parser.add_argument("--query", nargs="+", help="One or more 'Artist - Title' queries to rank and download.")
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS.keys()),
        help="Built-in favorite presets: '300-violins' or 'presidential-pump'.",
    )
    parser.add_argument("--playlist-json", type=Path, help="Path to workout_playlists.json.")
    parser.add_argument("--playlist-id", help="Playlist id inside --playlist-json (e.g. iron-time-capsule).")
    parser.add_argument("--local-lib", type=Path, default=DEFAULT_LOCAL_LIB, help="Local library to check before downloading.")
    parser.add_argument("--skip-local-check", action="store_true", help="Download even if track exists locally.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output folder for downloaded audio.")
    parser.add_argument(
        "--format",
        choices=["flac", "mp3", "opus", "m4a", "wav"],
        default="flac",
        help="Output audio format (default: flac for zero-loss DSP downstream).",
    )
    parser.add_argument("--split-chapters", action="store_true", help="Split long YouTube mixes into chapter tracks.")
    parser.add_argument("--allow-long", action="store_true", help="Allow mixes >9 min when using --query search.")
    parser.add_argument("--dry-run", action="store_true", help="Resolve & inspect best streams without downloading.")
    parser.add_argument("--delay", type=float, default=1.5, help="Polite delay (seconds) between batch downloads.")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    archive_file = out_dir / "yt_download_archive.txt"
    results: list[dict[str, Any]] = []

    if args.preset:
        for item in PRESETS[args.preset]:
            print(f"[PRESET] {item['label']} -> {item['url']}")
            if args.dry_run:
                with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "noplaylist": True}) as ydl:
                    meta = ydl.extract_info(item["url"], download=False)
                chapters = meta.get("chapters") or parse_description_chapters(
                    meta.get("description") or "", float(meta.get("duration") or 0)
                )
                results.append(
                    {
                        "label": item["label"],
                        "url": item["url"],
                        "duration_s": meta.get("duration"),
                        "chapter_count": len(chapters),
                        "chapters": chapters[:25],
                    }
                )
            else:
                res = download_audio_url(
                    url=item["url"],
                    out_dir=out_dir / args.preset,
                    out_format=args.format,
                    custom_stem=f"{item['artist']} - {item['title']}",
                    artist_override=item["artist"],
                    title_override=item["title"],
                    split_chapters=args.split_chapters or item.get("split_chapters", False),
                    archive_file=archive_file,
                )
                results.append(res)
                time.sleep(args.delay)

    if args.url:
        for u in args.url:
            print(f"[URL] {u}")
            if args.dry_run:
                with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "noplaylist": True}) as ydl:
                    meta = ydl.extract_info(u, download=False)
                results.append({"url": u, "title": meta.get("title"), "duration_s": meta.get("duration")})
            else:
                res = download_audio_url(
                    url=u,
                    out_dir=out_dir,
                    out_format=args.format,
                    split_chapters=args.split_chapters,
                    archive_file=archive_file,
                )
                results.append(res)
                time.sleep(args.delay)

    if args.query:
        for q in args.query:
            best = search_best_youtube_audio(q, allow_long=args.allow_long)
            if not best:
                print(f"[MISS] No YouTube results for: {q}")
                continue
            print(
                f"[MATCH] {q} -> {best.get('title')} ({best.get('channel')}, "
                f"{best.get('duration_string')}, score={best.get('_rank_score')}) | {best['_webpage_url']}"
            )
            if args.dry_run:
                results.append({"query": q, "matched": best})
            else:
                res = download_audio_url(
                    url=best["_webpage_url"],
                    out_dir=out_dir,
                    out_format=args.format,
                    custom_stem=q,
                    split_chapters=args.split_chapters,
                    archive_file=archive_file,
                )
                results.append(res)
                time.sleep(args.delay)

    if args.playlist_json:
        data = json.loads(args.playlist_json.read_text(encoding="utf-8"))
        playlists = data.get("playlists", [])
        if args.playlist_id:
            playlists = [p for p in playlists if p["id"] == args.playlist_id]
        indexed = [] if args.skip_local_check else index_local_library(args.local_lib)
        for pl in playlists:
            pl_dir = out_dir / pl["id"]
            print(f"\n=== Playlist: {pl['name']} ({pl['id']}) ===")
            for tr in pl["tracks"]:
                artist, title = tr["artist"], tr["title"]
                local_hit = None if args.skip_local_check else find_in_local_library(artist, title, indexed)
                if local_hit:
                    print(f"  [LOCAL] #{tr['track_number']:02d} {artist} - {title} -> {local_hit}")
                    results.append({"playlist": pl["id"], "track": tr, "source": "local", "path": str(local_hit)})
                    continue
                q = tr.get("search_query") or f"{artist} - {title}"
                best = search_best_youtube_audio(q)
                if not best:
                    print(f"  [MISS]  #{tr['track_number']:02d} {q}")
                    continue
                print(
                    f"  [YT]    #{tr['track_number']:02d} {q} -> {best.get('title')} "
                    f"({best.get('channel')}, score={best['_rank_score']})"
                )
                if args.dry_run:
                    results.append({"playlist": pl["id"], "track": tr, "source": "youtube_dry_run", "matched": best})
                else:
                    stem = f"{tr['track_number']:02d} - {artist} - {title}"
                    res = download_audio_url(
                        url=best["_webpage_url"],
                        out_dir=pl_dir,
                        out_format=args.format,
                        custom_stem=stem,
                        artist_override=artist,
                        title_override=title,
                        archive_file=archive_file,
                    )
                    res["playlist"] = pl["id"]
                    res["track_number"] = tr["track_number"]
                    res["phase"] = tr["phase"]
                    results.append(res)
                    time.sleep(args.delay)

    manifest = out_dir / "scrape_manifest.json"
    manifest.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDone. Wrote manifest ({len(results)} items) -> {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
