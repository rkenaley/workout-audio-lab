"""Portable configuration loader for Workout Audio Lab.

Resolution priority (highest first):
  1. Explicit CLI flag
  2. Environment variable (WORKOUT_MUSIC_LIB, WORKOUT_PLAYLISTS_JSON)
  3. Optional gitignored `local_config.json` in the repo root
  4. Portable repo-relative default paths
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_CONFIG_PATH = PROJECT_ROOT / "local_config.json"


def _load_local_config() -> dict[str, Any]:
    if LOCAL_CONFIG_PATH.exists():
        try:
            return json.loads(LOCAL_CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


_LOCAL_CFG = _load_local_config()


def get_default_music_lib() -> Path:
    val = os.environ.get("WORKOUT_MUSIC_LIB") or _LOCAL_CFG.get("music_library_dir")
    return Path(val) if val else (PROJECT_ROOT / "music_library")


def get_default_playlists_json() -> Path:
    val = os.environ.get("WORKOUT_PLAYLISTS_JSON") or _LOCAL_CFG.get("playlists_json")
    return Path(val) if val else (PROJECT_ROOT / "examples" / "sample_playlists.json")


def get_default_downloads_dir() -> Path:
    val = os.environ.get("WORKOUT_DOWNLOADS_DIR") or _LOCAL_CFG.get("downloads_dir")
    return Path(val) if val else (PROJECT_ROOT / "downloads_yt")


def get_default_output_dir() -> Path:
    val = os.environ.get("WORKOUT_OUTPUT_DIR") or _LOCAL_CFG.get("output_dir")
    return Path(val) if val else (PROJECT_ROOT / "output")


def get_default_specs_dir() -> Path:
    return PROJECT_ROOT / "specs"
