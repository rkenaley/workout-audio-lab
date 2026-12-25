# Workout Audio Lab — End-to-End Workflow Guide

This guide documents the complete signal-processing, media-acquisition, verification, and generative-synthesis workflow implemented in `workout-audio-lab`.

---

## 1. System Architecture & Signal Flow

```mermaid
flowchart TD
    A["Local Music Library<br/>(FLAC / MP3 / WAV / M4A)"] --> C["Track Resolver &<br/>Library Deduplicator"]
    B["YouTube Audio-Only Scraper<br/>(yt_audio_scraper.py)<br/>Opus 48kHz -> FLAC + Chapters"] --> C
    C --> D["Playlist Spec JSON<br/>(4 Phases, <= 60 min cap)"]
    D --> E["Stage 1: FFmpeg Decode +<br/>Dead-Air Silence Trim"]
    E --> F["Stage 2: Multi-Band Onset BPM<br/>& First-Downbeat (t_beat0) Detector"]
    F --> G["Stage 3: Phase Tempo Arc Planner +<br/>FFmpeg librubberband Pitch-Preserving Stretch"]
    G --> H["Stage 4: Zero-Phase 3-Band LR4 Crossover<br/>16.0 Hz Beat-Aligned Cosine AM + RMS Restore"]
    H --> I["Stage 5: Bass Motor-Entrainment EQ +<br/>Glue Comp + Pre-Limiter + 2-Pass EBU R128"]
    I --> J["Tagged Tracks (.mp3/.flac)<br/>+ .m3u8 Playlist"]
    I --> K["Seamless Equal-Power Crossfade<br/>Continuous Mix"]
    I --> L["Modulation PSD Audit +<br/>4-Panel Verification Dashboard PNG"]

    G0["Generative Multi-Stem Studio Engine<br/>(generative_workout_synth.py)<br/>8 Original Tracks, 122->172->118 BPM"] --> H
```

---

## 2. Step-by-Step Workflow

### Step A — Environment & Local Configuration
1. **System prerequisites**:
   - **Python 3.11+**
   - **FFmpeg** compiled with **`librubberband`** (e.g., Gyan FFmpeg full build on Windows, `brew install ffmpeg` on macOS, or `apt install ffmpeg` with librubberband on Linux). Verify with:
     ```bash
     ffmpeg -hide_banner -filters | grep rubberband
     ```
   - **Node.js** (optional, recommended for `yt-dlp` EJS signature solving).
2. **Python virtual environment**:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\pip.exe install -r requirements.txt
   # macOS / Linux:
   ./.venv/bin/pip install -r requirements.txt
   ```
3. **Optional local defaults** (kept private via `.gitignore`):
   Copy `local_config.example.json` to `local_config.json` and point `music_library_dir` to your personal audio store (or set `WORKOUT_MUSIC_LIB` / `WORKOUT_PLAYLISTS_JSON` environment variables).

---

### Step B — Acquire & Organize Tracks (`scan_library.py` & `yt_audio_scraper.py`)

1. **Audit local library coverage against a JSON catalog:**
   ```bash
   python scan_library.py --music-dir /path/to/music --playlists-json ./my_playlists.json
   ```
   Matches artist + title tokens, prefers lossless `.flac` over `.mp3`, and penalizes mashups when studio originals exist.

2. **High-quality audio-only YouTube acquisition (personal use / archival):**
   - **Query mode** (auto-ranks 8 candidates, favoring Official Audio / Topic channels and penalizing live concerts, covers, slowed+reverb, nightcore, and 1-hour loops):
     ```bash
     python yt_audio_scraper.py --query "Artist - Track Title" --format flac
     ```
   - **Long mix + automatic chapter splitting** (reads YouTube chapters or falls back to parsing `MM:SS` / `HH:MM:SS` tracklists in the description, exporting cleanly tagged individual chapter tracks):
     ```bash
     python yt_audio_scraper.py --url "https://www.youtube.com/watch?v=VIDEO_ID" --format flac --split-chapters
     ```
   - **Idempotent batching:** Downloaded video IDs are recorded in `downloads_yt/yt_download_archive.txt`, and already-split chapter files are skipped automatically on re-runs. All FFmpeg calls run with `-nostdin` and `stdin=DEVNULL` so pasting ahead in your terminal never interrupts encoding.

---

### Step C — Run the Neuro-Acoustic Workout Pipeline (`audio_pipeline.py`)

Given any playlist specification JSON (see `specs/example_playlist_spec.json`), the pipeline executes six deterministic stages per track:

1. **Decode & Silence Trim:** Decodes any input codec to 44.1 kHz stereo 32-bit float PCM and trims dead air `< -46 dBFS` (disabled automatically for tracks flagged `"is_speech": true`).
2. **Multi-Band BPM & Beat Anchor Detection:** Bandpass-filters 50–3000 Hz, computes a 200 Hz log-compressed onset flux envelope, scores harmonic lags across 70–188 BPM with a gentle perceptual prior, and locates the first strong transient `t_beat0` to phase-lock the 16 Hz modulator crests to real drum hits.
3. **4-Phase Workout Tempo Arc & Rubber Band Time-Stretch:**
   - **Ascent** (tracks 1–3): gentle ramp (`1.00x – 1.07x`, slower start)
   - **Crucible** (tracks 4–8): peak lifting drive (`1.04x – 1.14x`)
   - **Final Push** (tracks 9–11): high-RPM metabolic finisher (`1.07x – 1.16x`)
   - **Victory Lap** (closer): deliberate taper (`0.96x – 1.02x`)
   - Half-time hip-hop/groove tracks (`< 105 BPM`) use tighter groove-preserving clamps (`1.05x – 1.13x`) rather than unnatural `1.5x` stretching.
   - Stretched via FFmpeg `rubberband=tempo=...:pitch=1.0:transients=crisp:detector=compound:phase=laminar:formant=preserved:pitchq=quality:channels=together`.
4. **Zero-Phase 3-Band Linkwitz-Riley (LR4) 16.0 Hz Amplitude Modulation:**
   Splits audio with zero phase shift (`x == x_low + x_mid + x_high`) using forward-backward 2nd-order Butterworth crossovers at **140 Hz** and **2000 Hz**, then multiplies each band by a beat-aligned pure cosine envelope:
   $$m_b(t) = \left(1 - \frac{d_b(t)}{2}\right) + \frac{d_b(t)}{2}\cos\big(2\pi \cdot 16.0 \cdot (t - t_{\text{beat0}})\big)$$
   Followed by analytical per-band RMS restoration so overall EQ balance remains intact while driving a razor-sharp `+18` to `+25 dB` 16.0 Hz modulation spike.

   | Preset | Sub-Bass (`<140 Hz`) | Core Carrier (`140–2000 Hz`) | Air (`>2000 Hz`) | Use Case |
   | :--- | :---: | :---: | :---: | :--- |
   | `literature` | `0.00` | `0.28 – 0.50` | `0.00` | Subtle, conservative Woods et al. (2024) baseline |
   | `strong` *(default)* | `0.08 – 0.22` | `0.48 – 0.86` | `0.18 – 0.42` | Clearly audible flow-state lock with punchy kicks |
   | `overdrive` | `0.10 – 0.28` | `0.56 – 0.92` | `0.22 – 0.50` | Maximum 16 Hz entrainment intensity |

5. **Ergogenic EQ + Two-Pass EBU R128 Loudness Mastering:**
   - `highpass=28 Hz`, `+2.2 dB @ 62 Hz` (motor-entrainment kick/bass punch), `-1.2 dB @ 260 Hz` (mud cleanup), `+1.2 dB @ 3.8 kHz` (vocal/guitar/violin presence)
   - Gentle glue compression (`2.4:1`, `15 ms` attack) + transparent lookahead pre-limiter (`limit=0.88`)
   - Two-pass linear `loudnorm` (`-10.0` to `-11.2 LUFS`, `-1.0 dBTP` true peak)
6. **Packaging & Quantitative Verification:**
   - Exports individual tagged tracks (`.mp3` 320k CBR or `.flac`) + `.m3u8`
   - Renders a seamless equal-power crossfaded mix (`acrossfade=d=2.5:c1=qsin:c2=qsin`)
   - Re-decodes every final exported file to compute empirical 0–40 Hz modulation PSD, 16.0 Hz peak SNR (dB), empirical modulation depth, LUFS, and `< 60 min` compliance, saved to `pipeline_verification_report.json` and `verification_dashboard.png`.

---

### Step D — One-Command Hybrid Build (`build_from_sample_json.py`)

Combines local-library lookup, YouTube gap-filling for missing tracks, spec generation, and full DSP processing in a single command:

```bash
python build_from_sample_json.py --playlist-json ./my_playlists.json --playlist-id iron-time-capsule --preset strong --mod-freq 16.0 --format mp3
```

---

### Step E — Novel Generative 16 Hz Workout Album (`generative_workout_synth.py`)

Synthesizes an 8-track, ~34-minute original stereo workout album from scratch using pure NumPy/SciPy DSP (band-limited PolyBLEP oscillators, 7-voice unison strings & supersaws, asymmetric tube-overdrive cyber-djent guitars, growling Reese basses, TR-808/909 + Taiko war-drums, kick sidechain ducking, and multi-tap stereo reverb) arranged along a textbook tempo & Camelot harmonic arc:

| # | Phase | BPM | Key (Camelot) | Style |
| :-: | :--- | :-: | :--- | :--- |
| 01 | Ascent | 122 | D minor (`7A`) | Baroque War-Drum Prelude |
| 02 | Ascent | 130 | A minor (`8A`) | Industrial Pulse |
| 03 | Crucible | 140 | E minor (`9A`) | 300-Violins Staccato Ostinato |
| 04 | Crucible | 146 | B Phrygian (`10A`) | Cyber-Djent Industrial |
| 05 | Crucible | 150 | F# minor (`11A`) | Darksynth Retrowave |
| 06 | Final Push | 164 | C# minor (`12A`) | Neurofunk Breakbeat |
| 07 | Final Push | 172 | G# minor (`1A`) | Orchestral Drum & Bass Finisher |
| 08 | Victory Lap | 118 | D minor (`7A`) | Anthemic Symphonic Cooldown (AM taper) |

```bash
python generative_workout_synth.py --preset strong --mod-freq 16.0 --format mp3
```

---

## 3. Customizing & Tuning Tips

- **Change modulation rate:** Pass `--mod-freq 16.0` (beta focus/flow, default), `--mod-freq 18.0` (upper-beta alertness), or `--mod-freq 40.0` (gamma experiments).
- **Per-track manual overrides:** Inside any playlist spec JSON, individual tracks support optional keys:
  - `"is_speech": true` — keeps `1.00x` tempo, disables heavy EQ, applies gentle speech-safe 16 Hz AM (`0.38` core depth).
  - `"tempo_factor": 1.12` — explicitly overrides automatic tempo planning.
  - `"native_bpm_override": 140.0` — overrides detected BPM for complex polyrhythmic tracks.
  - `"max_duration_s": 240` — cleanly trims with a 3-second fade-out to stay under the 60-minute cap.
- **Lossless output:** Pass `--format flac` on any pipeline script to export archival lossless FLACs instead of 320 kbps MP3.
