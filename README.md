# Workout Audio Lab

**Science-backed ergogenic audio engineering for ≤ 60-minute workout playlists:** pitch-preserving tempo arcs, stronger-than-literature **16.0 Hz beta-band flow-state amplitude modulation**, bass motor-entrainment mastering, a high-fidelity YouTube audio-only scraper, and a novel multi-genre generative workout album synthesizer.

![Generative Apex 16Hz Flow Verification Dashboard](docs/generative_verification_dashboard.png)

---

## Why This Exists (Scientific Foundation)

See **[RESEARCH_AND_DSP_BLUEPRINT.md](RESEARCH_AND_DSP_BLUEPRINT.md)** for the full peer-reviewed synthesis and equations. In brief, this pipeline integrates six evidence-backed findings:

1. **16.0 Hz Beta-Band Rapid Amplitude Modulation (Woods et al., 2024, *Communications Biology*):** Rapid 16 Hz AM in music drives stimulus-brain phase locking (EEG Cohen's *d* = 3.74) and elevates sensorimotor, salience, and executive network activation on successful motor hits—aligning directly with 15–30 Hz beta corticomuscular coherence during physical output.
   - Instead of crude broadband tremolo (which turns cymbals harsh and kills kick punch), we use a **zero-phase 3-band Linkwitz-Riley (LR4)** crossover (`<140 Hz`, `140–2000 Hz`, `>2000 Hz`) with beat-aligned pure cosine AM, analytical RMS energy restoration, and stronger-than-literature core modulation depth (`0.58 → 0.76 → 0.86`, tapering on cooldown) achieving **`+20 dB` (100×) 16.0 Hz SNR** above the surrounding beta floor.
2. **Non-Linear 4-Phase Workout Tempo Arc (Karageorghis et al., 2011/2012; Patania et al., 2020; Terry et al., 2020):** Slower warmup (**Ascent**), driving peak (**Crucible**), high-RPM finisher (**Final Push**), and deliberate cooldown taper (**Victory Lap**), strictly capped **≤ 60 minutes**.
3. **Pitch- & Formant-Preserving Tempo Boosting (Waterhouse et al., 2010):** Accelerating familiar music by +4% to +16% via **FFmpeg `librubberband`** (`transients=crisp:formant=preserved:pitchq=quality`) boosts power output and cadence without chipmunk vocals or smeared drums.
4. **Low-Frequency Motor Entrainment EQ (Van Dyck et al., 2013; Hove et al., 2014):** Tight `+2.2 dB @ 62 Hz` sub/kick emphasis, `28 Hz` sub-sonic cleanup, `-1.2 dB @ 260 Hz` mud cut, and `+1.2 dB @ 3.8 kHz` presence clarity.
5. **Two-Pass EBU R128 Loudness Mastering:** Glue compression + transparent lookahead pre-limiter + linear `loudnorm` (`-10.0` to `-11.2 LUFS`, `-1.0 dBTP`) eliminates volume valleys across mixed MP3/FLAC/YouTube sources in noisy gym environments.
6. **Seamless Continuous Flow:** Automatic dead-air trimming, tagged `.mp3`/`.flac` track export, `.m3u8` playlist, equal-power crossfaded continuous workout mix, and automated 4-panel verification dashboards.

---

## Workflow Overview

```mermaid
flowchart LR
    A[Local Audio Library] --> C[Spec Builder]
    B[YouTube Audio-Only Scraper] --> C
    C --> D[BPM & Beat0 Detector]
    D --> E[Rubber Band Tempo Arc]
    E --> F[3-Band LR4 16 Hz AM]
    F --> G[Bass EQ + EBU R128 Master]
    G --> H[Tagged Tracks + Mix + Dashboard]
    S[Generative Workout Synth] --> F
```

For full technical details, parameters, and customization options, see **[docs/WORKFLOW_GUIDE.md](docs/WORKFLOW_GUIDE.md)**.

---

## Repository Contents

| File | Purpose |
| :--- | :--- |
| `audio_pipeline.py` | Core DSP engine: BPM/downbeat detection, Rubber Band tempo arc, 3-band LR4 16 Hz AM, bass EQ, 2-pass EBU R128 mastering, crossfaded mix, and 4-panel verification dashboard |
| `yt_audio_scraper.py` | High-quality audio-only `yt-dlp` wrapper: best native Opus 48 kHz extraction, studio-audio search ranker, local library deduplication, and automatic chapter splitting for long mixes |
| `build_from_sample_json.py` | One-command hybrid builder: checks local library first, scrapes missing tracks from YouTube, and runs `audio_pipeline.py` |
| `generative_workout_synth.py` | Original 8-track (~34 min) multi-genre stereo workout synthesizer (baroque war-drums, 300-violins ostinato, cyber-djent, darksynth, neurofunk/orchestral DnB, anthemic cooldown) with native 16 Hz AM |
| `scan_library.py` | Local audio library indexer & playlist coverage checker |
| `config.py` | Portable path resolver (CLI flags → env vars → optional gitignored `local_config.json` → repo-relative defaults) |
| `RESEARCH_AND_DSP_BLUEPRINT.md` | Peer-reviewed literature synthesis & mathematical DSP specification |
| `docs/WORKFLOW_GUIDE.md` | Detailed end-to-end operational & tuning manual |
| `specs/example_playlist_spec.json` | Example 4-phase playlist spec template |

---

## Quick Start

### 1. Prerequisites
- **Python 3.11+**
- **FFmpeg** built with **`librubberband`** (`ffmpeg -hide_banner -filters | grep rubberband`)
- **Node.js** *(optional, enables `yt-dlp` EJS signature solving)*

### 2. Install Dependencies
```bash
git clone https://github.com/rkenaley/workout-audio-lab.git
cd workout-audio-lab
python -m venv .venv
```

**Windows (PowerShell):**
```powershell
.\.venv\Scripts\pip.exe install -r requirements.txt
```

**macOS / Linux:**
```bash
./.venv/bin/pip install -r requirements.txt
```

*(Optional)* Copy `local_config.example.json` to `local_config.json` and set your local `music_library_dir` and `playlists_json` paths (ignored by Git).

---

## Usage Examples

### Process a Local Playlist Spec (Tempo Arc + 16 Hz Strong AM + Continuous Mix)
```bash
python audio_pipeline.py \
  --spec specs/example_playlist_spec.json \
  --out-dir output/my_workout_16hz \
  --preset strong \
  --mod-freq 16.0 \
  --format mp3
```
- Presets: `literature` (subtle), `strong` *(default — stronger than literature)*, `overdrive` (maximum 16 Hz pulse).
- Formats: `mp3` (320 kbps CBR), `flac` (lossless), `wav`, `m4a`.

### Generate a Novel 8-Track (~34 min) 16 Hz Workout Album from Scratch
```bash
python generative_workout_synth.py --preset strong --mod-freq 16.0 --format mp3
```
Produces 8 harmonically ordered tracks (`122 → 130 → 140 → 146 → 150 → 164 → 172 → 118 BPM`), an `.m3u8` playlist, a seamless crossfaded continuous mix, JSON telemetry, and a 4-panel verification chart—no external audio files required.

### High-Quality YouTube Audio-Only Scraping & Chapter Splitting
```bash
# Search and download best studio audio-only stream -> lossless FLAC
python yt_audio_scraper.py --query "Artist - Song Title" --format flac

# Download a long workout mix and auto-split into individual tagged chapter tracks
python yt_audio_scraper.py --url "https://www.youtube.com/watch?v=VIDEO_ID" --format flac --split-chapters

# Built-in presets (e.g., epic orchestral / classical workout mixes)
python yt_audio_scraper.py --preset presidential-pump --format flac --split-chapters
```

### One-Command Hybrid Build from a Playlist JSON Catalog
```bash
python build_from_sample_json.py \
  --playlist-json ./my_playlists.json \
  --playlist-id iron-time-capsule \
  --preset strong \
  --mod-freq 16.0 \
  --format mp3
```

---

## Disclaimer & License

- **Audio Acquisition Notice:** `yt_audio_scraper.py` is a thin wrapper around `yt-dlp` and `ffmpeg` intended for personal archival, royalty-free/Creative Commons audio, and user-owned media workflows. Respect YouTube's Terms of Service and applicable copyright laws in your jurisdiction. No copyrighted audio files are included in this repository.
- **Literature Attribution:** Open-access full-text citations were retrieved via [Europe PMC](https://europepmc.org/); see [RESEARCH_AND_DSP_BLUEPRINT.md](RESEARCH_AND_DSP_BLUEPRINT.md) for DOIs and direct links.
- **License:** [MIT](LICENSE)
