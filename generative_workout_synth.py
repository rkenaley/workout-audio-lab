#!/usr/bin/env python3
"""Novel Generative 16 Hz Flow-State Workout Music Synthesizer & Arranger.

Synthesizes an original, 8-track (~35 min, strictly <= 60 min) 4-phase workout album
tailored to epic orchestral / industrial / darksynth / high-RPM drum & bass aesthetics:
  - Phase 1 (Ascent,      122 -> 130 BPM): Baroque War-Drums & Industrial Pulse
  - Phase 2 (Crucible,    140 -> 150 BPM): 300-Violins Ostinato, Cyber-Djent Chainsaw, Darksynth Overclock
  - Phase 3 (Final Push,  164 -> 172 BPM): Neurofunk Breakbeat & Orchestral DnB Finisher
  - Phase 4 (Victory Lap, 118 BPM):        Anthemic Symphonic Cooldown with tapering 16 Hz AM

Uses band-limited PolyBLEP oscillators, unison stereo strings/supersaws, asymmetric tube-overdrive
djent guitars, TR-808/909 + Taiko drum synthesis, sidechain kick ducking, stereo Schroeder reverb,
and native beat-aligned 3-band 16.0 Hz beta-band amplitude modulation + EBU R128 mastering.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt, sosfiltfilt

# Import shared verification, 16 Hz AM, mastering, continuous mix, and dashboard tools
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import get_default_output_dir
from audio_pipeline import (
    PRESET_PROFILES,
    SAMPLE_RATE,
    apply_multiband_16hz_am,
    build_continuous_mix,
    master_and_export,
    measure_modulation_spectrum,
    render_verification_dashboard,
)

SR = SAMPLE_RATE


# ---------------------------------------------------------------------------
# Band-limited oscillators & DSP building blocks
# ---------------------------------------------------------------------------

def midi_to_hz(note: float) -> float:
    return 440.0 * (2.0 ** ((note - 69.0) / 12.0))


def polyblep(t: np.ndarray, dt: float | np.ndarray) -> np.ndarray:
    """Polynomial Band-Limited Step (PolyBLEP) residual to eliminate saw/square aliasing."""
    out = np.zeros_like(t)
    m1 = t < dt
    if np.any(m1):
        x = t[m1] / (dt[m1] if isinstance(dt, np.ndarray) else dt)
        out[m1] = x + x - x * x - 1.0
    m2 = t > (1.0 - dt)
    if np.any(m2):
        d = dt[m2] if isinstance(dt, np.ndarray) else dt
        x = (t[m2] - 1.0) / d
        out[m2] = x * x + x + x + 1.0
    return out


def blep_saw(freq: float | np.ndarray, n: int, phase0: float = 0.0) -> np.ndarray:
    if isinstance(freq, (int, float)):
        dt = float(freq) / SR
        ph = (phase0 + np.arange(n, dtype=np.float64) * dt) % 1.0
    else:
        dt = np.asarray(freq, dtype=np.float64) / SR
        ph = (phase0 + np.cumsum(dt)) % 1.0
    raw = 2.0 * ph - 1.0
    return raw - polyblep(ph, dt)


def blep_square(freq: float, n: int, pw: float = 0.5, phase0: float = 0.0) -> np.ndarray:
    dt = float(freq) / SR
    ph = (phase0 + np.arange(n, dtype=np.float64) * dt) % 1.0
    raw = np.where(ph < pw, 1.0, -1.0)
    raw += polyblep(ph, dt)
    raw -= polyblep((ph + (1.0 - pw)) % 1.0, dt)
    return raw


def adsr_env(n: int, a_s: float, d_s: float, s_lvl: float, r_s: float) -> np.ndarray:
    na = max(1, min(n, int(a_s * SR)))
    nr = max(1, min(n - na, int(r_s * SR)))
    nd = max(0, min(n - na - nr, int(d_s * SR)))
    ns = max(0, n - na - nd - nr)
    parts = [np.linspace(0.0, 1.0, na)]
    if nd > 0:
        parts.append(np.linspace(1.0, s_lvl, nd))
    if ns > 0:
        parts.append(np.full(ns, s_lvl))
    if nr > 0:
        start_r = s_lvl if (nd > 0 or ns > 0) else 1.0
        parts.append(np.linspace(start_r, 0.0, nr))
    env = np.concatenate(parts)[:n]
    return env


def stereo_reverb(sig: np.ndarray, mix: float = 0.24, decay: float = 0.45) -> np.ndarray:
    """Fast lush stereo multi-tap feedback-comb reverb."""
    if mix <= 0.001:
        return sig
    n = sig.shape[0]
    wet = np.zeros_like(sig)
    # Prime-like delay lengths in samples (~23ms to ~67ms) slightly offset L/R for wide stereo space
    delays_l = [1031, 1453, 1987, 2659]
    delays_r = [1087, 1511, 2063, 2741]
    for dl, dr in zip(delays_l, delays_r):
        # 4 echoes per comb tap via geometric decay (vectorized, super fast, zero blowup)
        for k in range(1, 7):
            g = (decay ** k) * 0.35
            sh_l = dl * k
            sh_r = dr * k
            if sh_l < n:
                wet[sh_l:, 0] += g * sig[:-sh_l, 0]
            if sh_r < n:
                wet[sh_r:, 1] += g * sig[:-sh_r, 1]
    # Warm lowpass damping on reverb tail
    sos = butter(2, 4200.0, btype="lowpass", fs=SR, output="sos")
    wet = sosfilt(sos, wet, axis=0)
    return sig * (1.0 - mix * 0.45) + wet * mix


def mix_into(buf: np.ndarray, sound: np.ndarray, start_idx: int, gain: float = 1.0) -> None:
    if start_idx >= buf.shape[0]:
        return
    if start_idx < 0:
        sound = sound[-start_idx:]
        start_idx = 0
    end_idx = min(buf.shape[0], start_idx + sound.shape[0])
    length = end_idx - start_idx
    if length <= 0:
        return
    if sound.ndim == 1:
        buf[start_idx:end_idx, 0] += gain * sound[:length]
        buf[start_idx:end_idx, 1] += gain * sound[:length]
    else:
        buf[start_idx:end_idx] += gain * sound[:length]


# ---------------------------------------------------------------------------
# Studio Drum & Percussion Synthesizers
# ---------------------------------------------------------------------------

def make_kick(f_start: float = 175.0, f_end: float = 47.0, dur: float = 0.28, drive: float = 1.8) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    freq = f_end + (f_start - f_end) * np.exp(-t / 0.028)
    phase = 2.0 * math.pi * np.cumsum(freq) / SR
    body = np.sin(phase) * np.exp(-t / 0.095)
    # Crisp transient beater click
    click = np.sin(2.0 * math.pi * 2400.0 * t) * np.exp(-t / 0.0035) * 0.45
    raw = np.tanh(drive * (body + click))
    # Clean fade-out tail
    raw *= np.linspace(1.0, 0.0, n) ** 0.3
    return np.column_stack([raw, raw])


def make_taiko(f_start: float = 115.0, f_end: float = 48.0, dur: float = 0.55) -> np.ndarray:
    rng = np.random.default_rng(101)
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    freq = f_end + (f_start - f_end) * np.exp(-t / 0.055)
    ph = 2.0 * math.pi * np.cumsum(freq) / SR
    body = (0.85 * np.sin(ph) + 0.35 * np.sin(ph * 1.52)) * np.exp(-t / 0.22)
    noise = rng.standard_normal((n, 2))
    sos = butter(2, [120.0, 900.0], btype="bandpass", fs=SR, output="sos")
    thump = sosfilt(sos, noise, axis=0) * np.exp(-t / 0.06)[:, None] * 0.55
    sig = np.column_stack([body, body]) + thump
    return np.tanh(1.4 * sig)


def make_snare(dur: float = 0.24, tone_hz: float = 195.0, bright: float = 1.0, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    freq = tone_hz * 0.72 + (tone_hz * 0.45) * np.exp(-t / 0.018)
    ph = 2.0 * math.pi * np.cumsum(freq) / SR
    body = np.sin(ph) * np.exp(-t / 0.055) * 0.75
    noise = rng.standard_normal((n, 2))
    sos = butter(2, [950.0, min(9500.0, 6200.0 * bright)], btype="bandpass", fs=SR, output="sos")
    snap = sosfilt(sos, noise, axis=0) * np.exp(-t / 0.075)[:, None] * 0.95
    out = np.column_stack([body, body]) + snap
    return np.tanh(1.5 * out)


def make_hihat(closed: bool = True, seed: int = 13) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dur = 0.065 if closed else 0.28
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    # Classic metallic cluster + air noise
    metal = np.zeros(n)
    for f in (2810.0, 3920.0, 4630.0, 5810.0, 7120.0, 8840.0):
        metal += np.sign(np.sin(2.0 * math.pi * f * t))
    metal = metal / 6.0
    noise = rng.standard_normal((n, 2))
    raw = noise * 0.65 + np.column_stack([metal, -metal * 0.85]) * 0.35
    sos = butter(2, 6500.0, btype="highpass", fs=SR, output="sos")
    filt = sosfilt(sos, raw, axis=0)
    decay = 0.022 if closed else 0.11
    return filt * np.exp(-t / decay)[:, None] * 0.55


def make_riser(dur: float, seed: int = 99) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    prog = t / max(dur, 1e-6)
    noise = rng.standard_normal((n, 2))
    # Block-swept bandpass noise + ascending pitch siren
    out = np.zeros((n, 2), dtype=np.float64)
    n_blocks = 32
    bsz = n // n_blocks
    for b in range(n_blocks):
        i0 = b * bsz
        i1 = n if b == n_blocks - 1 else (b + 1) * bsz
        fc = 260.0 * (22.0 ** (b / float(n_blocks)))
        fc = min(11000.0, fc)
        sos = butter(2, [max(80.0, fc * 0.65), min(16000.0, fc * 1.45)], btype="bandpass", fs=SR, output="sos")
        out[i0:i1] = sosfilt(sos, noise[i0:i1], axis=0)
    siren_f = 180.0 * (4.0 ** prog)
    siren = np.sin(2.0 * math.pi * np.cumsum(siren_f) / SR) * 0.25
    env = (prog ** 2.1) * np.minimum(1.0, (dur - t) / 0.04)
    return (out * 0.75 + np.column_stack([siren, -siren * 0.8])) * env[:, None]


# ---------------------------------------------------------------------------
# Melodic, Orchestral, Industrial, & Bass Synthesizers
# ---------------------------------------------------------------------------

def synth_string_note(midi: float, dur: float, staccato: bool = False, bright: float = 1.0) -> np.ndarray:
    """Rich multi-voice bowed orchestral string note with stereo spread & body formant."""
    n = int(dur * SR)
    if n < 32:
        return np.zeros((max(1, n), 2))
    t = np.arange(n, dtype=np.float64) / SR
    f0 = midi_to_hz(midi)
    # 7-voice unison detune with gentle violin vibrato
    detunes = [-0.011, -0.007, -0.003, 0.0, 0.0035, 0.0075, 0.0115]
    pans = np.linspace(-0.75, 0.75, len(detunes))
    vib = 1.0 + (0.0045 if not staccato else 0.0015) * np.sin(2.0 * math.pi * 5.6 * t) * np.minimum(1.0, t / 0.18)

    stereo = np.zeros((n, 2), dtype=np.float64)
    for k, (dt_c, pan) in enumerate(zip(detunes, pans)):
        w = blep_saw(f0 * (1.0 + dt_c) * vib, n, phase0=(k * 0.19) % 1.0)
        gl = math.cos((pan + 1.0) * math.pi / 4.0)
        gr = math.sin((pan + 1.0) * math.pi / 4.0)
        stereo[:, 0] += w * gl
        stereo[:, 1] += w * gr
    stereo /= len(detunes) * 0.65

    # Violin/cello wooden body filter
    lp = min(14000.0, (3400.0 if not staccato else 5200.0) * bright)
    sos_lp = butter(2, lp, btype="lowpass", fs=SR, output="sos")
    sos_hp = butter(2, 135.0, btype="highpass", fs=SR, output="sos")
    stereo = sosfilt(sos_hp, sosfilt(sos_lp, stereo, axis=0), axis=0)

    if staccato:
        env = adsr_env(n, 0.012, 0.06, 0.45, min(0.06, dur * 0.35))
    else:
        env = adsr_env(n, min(0.16, dur * 0.25), 0.15, 0.82, min(0.22, dur * 0.3))
    return stereo * env[:, None]


def synth_brass_stab(midi_chord: list[float], dur: float) -> np.ndarray:
    """Epic cinematic war-horn / brass ensemble chord."""
    n = int(dur * SR)
    stereo = np.zeros((n, 2), dtype=np.float64)
    for idx, m in enumerate(midi_chord):
        f0 = midi_to_hz(m)
        for d, pan in ((-0.006, -0.5), (0.0, 0.0), (0.006, 0.5)):
            w = 0.7 * blep_saw(f0 * (1.0 + d), n, phase0=(idx * 0.17 + d * 10) % 1.0)
            w += 0.3 * blep_square(f0 * (1.0 + d) * 0.5, n, pw=0.4)
            gl = math.cos((pan + 1.0) * math.pi / 4.0)
            gr = math.sin((pan + 1.0) * math.pi / 4.0)
            stereo[:, 0] += w * gl
            stereo[:, 1] += w * gr
    stereo /= max(1, len(midi_chord) * 2.5)
    # Brass flare filter: brighter body
    sos = butter(2, [95.0, 3200.0], btype="bandpass", fs=SR, output="sos")
    stereo = np.tanh(1.35 * sosfilt(sos, stereo, axis=0))
    env = adsr_env(n, min(0.06, dur * 0.2), 0.12, 0.75, min(0.18, dur * 0.3))
    return stereo * env[:, None]


def synth_supersaw_note(midi: float, dur: float, cutoff_hz: float = 3600.0, pluck: bool = False) -> np.ndarray:
    """7-voice wide detuned supersaw synth for darksynth / electro leads and arps."""
    n = int(dur * SR)
    f0 = midi_to_hz(midi)
    detunes = [-0.018, -0.011, -0.005, 0.0, 0.005, 0.011, 0.018]
    pans = np.linspace(-0.85, 0.85, len(detunes))
    stereo = np.zeros((n, 2), dtype=np.float64)
    for k, (d, pan) in enumerate(zip(detunes, pans)):
        w = blep_saw(f0 * (1.0 + d), n, phase0=(k * 0.23) % 1.0)
        gl = math.cos((pan + 1.0) * math.pi / 4.0)
        gr = math.sin((pan + 1.0) * math.pi / 4.0)
        stereo[:, 0] += w * gl
        stereo[:, 1] += w * gr
    stereo /= 4.2
    sos = butter(2, min(14000.0, cutoff_hz), btype="lowpass", fs=SR, output="sos")
    stereo = sosfilt(sos, stereo, axis=0)
    if pluck:
        env = adsr_env(n, 0.006, min(0.11, dur * 0.55), 0.28, min(0.05, dur * 0.25))
    else:
        env = adsr_env(n, 0.018, 0.12, 0.78, min(0.12, dur * 0.25))
    return stereo * env[:, None]


def synth_djent_chord(root_midi: float, dur: float, palm_mute: bool = False) -> np.ndarray:
    """Heavy industrial cyber-djent distorted power-chord synth (Mick Gordon inspired)."""
    n = int(dur * SR)
    notes = [root_midi, root_midi + 7.0, root_midi + 12.0]
    stereo = np.zeros((n, 2), dtype=np.float64)
    # Double-tracked L/R guitar spread
    for ch, det in ((0, -0.0045), (1, 0.0048)):
        acc = np.zeros(n, dtype=np.float64)
        for m in notes:
            f0 = midi_to_hz(m) * (1.0 + det)
            acc += blep_saw(f0, n, phase0=0.13 * ch) + 0.5 * blep_square(f0, n, pw=0.35)
        # Multi-stage asymmetric tube saturation
        acc = np.tanh(3.4 * acc + 0.25) - math.tanh(0.25)
        acc = np.tanh(2.2 * acc)
        stereo[:, ch] = acc
    # Guitar cabinet speaker filter (cut sub rumble & harsh fizz >4.6 kHz)
    lp = 2200.0 if palm_mute else 4600.0
    sos = butter(3, [85.0, lp], btype="bandpass", fs=SR, output="sos")
    stereo = sosfilt(sos, stereo, axis=0)
    if palm_mute:
        env = adsr_env(n, 0.004, min(0.085, dur * 0.65), 0.12, 0.02)
    else:
        env = adsr_env(n, 0.008, 0.06, 0.88, min(0.06, dur * 0.2))
    return stereo * env[:, None] * 0.72


def synth_reese_bass(midi: float, dur: float, growl_hz: float = 1100.0) -> np.ndarray:
    """Mono sub-anchor + stereo growling Reese bass."""
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    f0 = midi_to_hz(midi)
    sub = np.sin(2.0 * math.pi * f0 * t) * 0.72
    s1 = blep_saw(f0 * 0.992, n, phase0=0.0)
    s2 = blep_saw(f0 * 1.008, n, phase0=0.37)
    s3 = blep_saw(f0 * 2.004, n, phase0=0.19) * 0.45
    mid_l = np.tanh(2.2 * (s1 + s3))
    mid_r = np.tanh(2.2 * (s2 + s3))
    sos = butter(2, [130.0, min(6500.0, growl_hz)], btype="bandpass", fs=SR, output="sos")
    mid = sosfilt(sos, np.column_stack([mid_l, mid_r]), axis=0) * 0.55
    out = np.column_stack([sub, sub]) + mid
    env = adsr_env(n, 0.01, 0.06, 0.85, min(0.05, dur * 0.2))
    return out * env[:, None]


# ---------------------------------------------------------------------------
# Full-Track Arrangement Engine (8 Distinct Workout Compositions)
# ---------------------------------------------------------------------------

TRACK_BLUEPRINTS: list[dict[str, Any]] = [
    {
        "track_number": 1,
        "phase": "Ascent",
        "title": "Ignition Protocol (Baroque War-Drum Prelude)",
        "style": "orchestral_warmup",
        "bpm": 122.0,
        "key_name": "D minor (7A)",
        "root_midi": 38,  # D2
        "scale": [0, 2, 3, 5, 7, 8, 10],  # Natural minor
        "chords": [(0, 3, 7), (8, 12, 15), (10, 14, 17), (7, 11, 14)],  # Dm - Bb - C - A(maj)
        "bars": 120,  # ~3:56
    },
    {
        "track_number": 2,
        "phase": "Ascent",
        "title": "Iron Cadence (Industrial Pulse)",
        "style": "industrial_pulse",
        "bpm": 130.0,
        "key_name": "A minor (8A)",
        "root_midi": 33,  # A1
        "scale": [0, 2, 3, 5, 7, 8, 10],
        "chords": [(0, 3, 7), (5, 8, 12), (8, 12, 15), (7, 10, 14)],
        "bars": 132,  # ~4:03
    },
    {
        "track_number": 3,
        "phase": "Crucible",
        "title": "Presidential Fury (300 Violins Ostinato)",
        "style": "violins_ostinato",
        "bpm": 140.0,
        "key_name": "E minor (9A)",
        "root_midi": 40,  # E2
        "scale": [0, 2, 3, 5, 7, 8, 11],  # Harmonic minor for fierce epic drama!
        "chords": [(0, 3, 7), (8, 12, 15), (3, 7, 10), (7, 11, 14)],  # Em - C - G - B7
        "bars": 152,  # ~4:20
    },
    {
        "track_number": 4,
        "phase": "Crucible",
        "title": "Crucible Chainsaw (Cyber-Djent Industrial)",
        "style": "cyber_djent",
        "bpm": 146.0,
        "key_name": "B Phrygian (10A)",
        "root_midi": 35,  # B1 (Drop B!)
        "scale": [0, 1, 3, 5, 7, 8, 10],  # Phrygian metal aggression
        "chords": [(0, 7, 12), (1, 8, 13), (3, 10, 15), (0, 7, 12)],
        "bars": 160,  # ~4:23
    },
    {
        "track_number": 5,
        "phase": "Crucible",
        "title": "Hyperdrive Overclock (Darksynth Retrowave)",
        "style": "darksynth",
        "bpm": 150.0,
        "key_name": "F# minor (11A)",
        "root_midi": 42,  # F#2
        "scale": [0, 2, 3, 5, 7, 8, 10],
        "chords": [(0, 3, 7), (8, 12, 15), (10, 14, 17), (5, 8, 12)],
        "bars": 164,  # ~4:22
    },
    {
        "track_number": 6,
        "phase": "Final Push",
        "title": "Adrenaline Breach (Neurofunk Breakbeat)",
        "style": "neurofunk_dnb",
        "bpm": 164.0,
        "key_name": "C# minor (12A)",
        "root_midi": 37,  # C#2
        "scale": [0, 2, 3, 5, 7, 8, 10],
        "chords": [(0, 3, 7), (7, 10, 14), (8, 12, 15), (5, 8, 12)],
        "bars": 180,  # ~4:23
    },
    {
        "track_number": 7,
        "phase": "Final Push",
        "title": "Apex Velocity (Orchestral DnB Finisher)",
        "style": "orchestral_dnb",
        "bpm": 172.0,
        "key_name": "G# minor (1A)",
        "root_midi": 44,  # G#2
        "scale": [0, 2, 3, 5, 7, 8, 11],
        "chords": [(0, 3, 7), (8, 12, 15), (10, 14, 17), (7, 11, 14)],
        "bars": 188,  # ~4:22
    },
    {
        "track_number": 8,
        "phase": "Victory Lap",
        "title": "Conqueror's Horizon (Anthemic Cooldown)",
        "style": "anthemic_cooldown",
        "bpm": 118.0,
        "key_name": "D minor (7A)",
        "root_midi": 38,  # D2 (full harmonic circle back to Track 1!)
        "scale": [0, 2, 3, 5, 7, 8, 10],
        "chords": [(0, 3, 7), (8, 12, 15), (3, 7, 10), (10, 14, 17)],  # Dm - Bb - F - C heroic!
        "bars": 124,  # ~4:12
    },
]


def section_for_bar(bar: int, total_bars: int) -> str:
    """Standard high-energy workout song architecture."""
    frac = bar / float(total_bars)
    if frac < 0.12:
        return "intro"
    if frac < 0.28:
        return "verse"
    if frac < 0.34:
        return "buildup1"
    if frac < 0.58:
        return "drop1"
    if frac < 0.70:
        return "breakdown"
    if frac < 0.76:
        return "buildup2"
    if frac < 0.93:
        return "drop2"
    return "outro"


def render_generative_track(bp: dict[str, Any]) -> np.ndarray:
    """Synthesize a full multi-stem stereo workout track with sidechain, reverb, and song arc."""
    bpm = float(bp["bpm"])
    bars = int(bp["bars"])
    style = bp["style"]
    root = int(bp["root_midi"])
    scale = bp["scale"]
    chords = bp["chords"]

    beat_s = 60.0 / bpm
    step_s = beat_s / 4.0  # 16th note
    bar_s = beat_s * 4.0
    total_s = bars * bar_s + 2.0
    n_tot = int(total_s * SR)

    drums = np.zeros((n_tot, 2), dtype=np.float64)
    bass = np.zeros((n_tot, 2), dtype=np.float64)
    music = np.zeros((n_tot, 2), dtype=np.float64)  # strings, brass, leads, guitars
    fx = np.zeros((n_tot, 2), dtype=np.float64)
    kick_env = np.ones(n_tot, dtype=np.float64)  # sidechain ducking mask

    # Pre-synthesize crisp drum kit tailored to track style
    kick = make_kick(
        f_start=190.0 if "dnb" in style or "djent" in style else 165.0,
        f_end=46.0 if style != "anthemic_cooldown" else 50.0,
        dur=0.25 if bpm >= 155 else 0.30,
        drive=2.1 if style in ("cyber_djent", "neurofunk_dnb", "industrial_pulse") else 1.65,
    )
    taiko = make_taiko()
    snare = make_snare(
        tone_hz=210.0 if "dnb" in style else 185.0,
        bright=1.3 if "dnb" in style or "darksynth" in style else 1.0,
        seed=bp["track_number"] * 17,
    )
    hat_c = make_hihat(closed=True, seed=bp["track_number"] * 31)
    hat_o = make_hihat(closed=False, seed=bp["track_number"] * 47)

    # Pre-compute sidechain duck curve (120 ms recovery)
    n_duck = int(min(0.14, beat_s * 0.38) * SR)
    duck_curve = 0.38 + 0.62 * (np.linspace(0.0, 1.0, n_duck) ** 0.7)

    def add_kick(idx: int, gain: float = 1.0, duck: bool = True) -> None:
        mix_into(drums, kick, idx, gain)
        if duck and 0 <= idx < n_tot:
            e = min(n_tot, idx + n_duck)
            kick_env[idx:e] = np.minimum(kick_env[idx:e], duck_curve[: e - idx])

    # Render risers once at the two buildup sections
    b1_start = next((b for b in range(bars) if section_for_bar(b, bars) == "buildup1"), None)
    b2_start = next((b for b in range(bars) if section_for_bar(b, bars) == "buildup2"), None)
    for b_st, sd in ((b1_start, 11), (b2_start, 29)):
        if b_st is not None:
            b_len = sum(1 for b in range(b_st, bars) if section_for_bar(b, bars) == section_for_bar(b_st, bars))
            riser = make_riser(b_len * bar_s, seed=bp["track_number"] * 100 + sd)
            mix_into(fx, riser, int(b_st * bar_s * SR), 0.38)

    # Melodic motif patterns (scale degree indices) per 16th-note step
    violin_motif = [0, 4, 2, 4, 5, 4, 2, 4, 6, 4, 2, 4, 7, 5, 4, 2]
    darksynth_arp = [0, 7, 12, 7, 3, 7, 10, 7, 0, 7, 12, 15, 12, 10, 7, 3]
    djent_rhythm = [1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0]  # syncopated chug!
    dnb_kick_steps = {0, 10}
    dnb_snare_steps = {4, 12}

    prev_sec = ""
    for bar in range(bars):
        sec = section_for_bar(bar, bars)
        bar_t0 = bar * bar_s
        bar_idx = int(bar_t0 * SR)
        chord_rel = chords[(bar // 2) % len(chords)]
        chord_root = root + chord_rel[0]
        is_drop = sec in ("drop1", "drop2")
        is_peak = sec == "drop2"
        is_build = sec in ("buildup1", "buildup2")

        # Impact boom entering each drop
        if sec != prev_sec and is_drop:
            mix_into(drums, taiko, bar_idx, 1.15)
        prev_sec = sec

        # ----------------- 1. DRUMS & PERCUSSION -----------------
        if sec == "intro":
            if style in ("orchestral_warmup", "violins_ostinato", "anthemic_cooldown"):
                for st in (0, 6, 8, 12, 14):
                    mix_into(drums, taiko, int((bar_t0 + st * step_s) * SR), 0.72 if st in (0, 8) else 0.45)
            else:
                for st in (0, 4, 8, 12):
                    add_kick(int((bar_t0 + st * step_s) * SR), 0.85)
                if bar >= 4:
                    for st in range(2, 16, 4):
                        mix_into(drums, hat_c, int((bar_t0 + st * step_s) * SR), 0.42)
        elif is_build:
            # Accelerating snare roll into the drop!
            in_b = bar - (b1_start if sec == "buildup1" else b2_start)
            stride = 4 if in_b < 2 else (2 if in_b < 5 else 1)
            for st in range(0, 16, stride):
                g = 0.45 + 0.55 * ((in_b * 16 + st) / max(1, 8 * 16))
                mix_into(drums, snare, int((bar_t0 + st * step_s) * SR), g * 0.85)
            if in_b < 6:
                for st in (0, 8):
                    add_kick(int((bar_t0 + st * step_s) * SR), 0.75)
        elif sec == "breakdown":
            # Half-time war drums or sparse cinematic pulse
            mix_into(drums, taiko, bar_idx, 0.72)
            if bar % 2 == 1:
                mix_into(drums, taiko, int((bar_t0 + 8 * step_s) * SR), 0.55)
        elif sec == "outro":
            if bar < bars - 4:
                add_kick(bar_idx, 0.78)
                add_kick(int((bar_t0 + 8 * step_s) * SR), 0.65)
                mix_into(drums, snare, int((bar_t0 + 12 * step_s) * SR), 0.45)
        else:
            # Full verse / drop1 / drop2 beats by style
            if style in ("neurofunk_dnb", "orchestral_dnb"):
                for st in dnb_kick_steps:
                    add_kick(int((bar_t0 + st * step_s) * SR), 1.05)
                if is_peak and bar % 2 == 1:
                    add_kick(int((bar_t0 + 6 * step_s) * SR), 0.75)
                for st in dnb_snare_steps:
                    mix_into(drums, snare, int((bar_t0 + st * step_s) * SR), 1.0)
                # Ghost snares for authentic breakbeat roll
                for st in (7, 9, 15):
                    mix_into(drums, snare, int((bar_t0 + st * step_s) * SR), 0.32)
                for st in range(0, 16, 2):
                    mix_into(drums, hat_o if st in (2, 10) else hat_c, int((bar_t0 + st * step_s) * SR), 0.55 if st % 4 == 2 else 0.35)
            elif style == "cyber_djent":
                for st, hit in enumerate(djent_rhythm):
                    if hit and (st % 2 == 0 or is_drop):
                        add_kick(int((bar_t0 + st * step_s) * SR), 1.02 if st % 4 == 0 else 0.80)
                for st in (4, 12):
                    mix_into(drums, snare, int((bar_t0 + st * step_s) * SR), 1.02)
                for st in range(0, 16, 2):
                    mix_into(drums, hat_o if is_drop and st % 4 == 0 else hat_c, int((bar_t0 + st * step_s) * SR), 0.48)
            elif style in ("violins_ostinato", "orchestral_warmup"):
                # Driving hybrid orchestral + four-on-the-floor war percussion
                for st in (0, 4, 8, 12):
                    add_kick(int((bar_t0 + st * step_s) * SR), 0.98)
                for st in (0, 6, 12, 14):
                    mix_into(drums, taiko, int((bar_t0 + st * step_s) * SR), 0.62 if is_drop else 0.42)
                for st in (4, 12):
                    mix_into(drums, snare, int((bar_t0 + st * step_s) * SR), 0.88 if is_drop else 0.60)
                for st in range(0, 16, 2):
                    mix_into(drums, hat_c, int((bar_t0 + st * step_s) * SR), 0.42 if st % 4 == 2 else 0.25)
            elif style == "anthemic_cooldown":
                for st in (0, 8):
                    add_kick(int((bar_t0 + st * step_s) * SR), 0.92)
                if is_drop:
                    add_kick(int((bar_t0 + 10 * step_s) * SR), 0.68)
                mix_into(drums, snare, int((bar_t0 + 4 * step_s) * SR), 0.65)
                mix_into(drums, snare, int((bar_t0 + 12 * step_s) * SR), 0.72)
                for st in range(0, 16, 4):
                    mix_into(drums, hat_c, int((bar_t0 + st * step_s) * SR), 0.32)
            else:
                # Industrial pulse / darksynth four-on-the-floor stomp
                for st in (0, 4, 8, 12):
                    add_kick(int((bar_t0 + st * step_s) * SR), 1.05)
                for st in (4, 12):
                    mix_into(drums, snare, int((bar_t0 + st * step_s) * SR), 0.92)
                for st in range(0, 16, 2):
                    mix_into(drums, hat_o if st % 4 == 2 else hat_c, int((bar_t0 + st * step_s) * SR), 0.52 if st % 4 == 2 else 0.30)

        # ----------------- 2. BASSLINE -----------------
        if sec not in ("intro",) or bar >= 8:
            growl = 2400.0 if is_drop else (1400.0 if sec == "verse" else 850.0)
            if style in ("darksynth", "industrial_pulse"):
                # Rolling 16th-note octave bassline
                for st in range(0, 16, 2):
                    note_m = chord_root + (12 if st % 4 == 2 else 0)
                    b_snd = synth_reese_bass(note_m, step_s * 1.85, growl_hz=growl)
                    mix_into(bass, b_snd, int((bar_t0 + st * step_s) * SR), 0.65 if is_drop else 0.50)
            elif style in ("neurofunk_dnb", "orchestral_dnb"):
                # Sustained growling neuro Reese bass
                b_snd = synth_reese_bass(chord_root, bar_s * 0.96, growl_hz=growl * 1.25)
                mix_into(bass, b_snd, bar_idx, 0.72 if is_drop else 0.52)
            elif style == "cyber_djent":
                # Locked to syncopated djent riff
                for st, hit in enumerate(djent_rhythm):
                    if hit:
                        b_snd = synth_reese_bass(chord_root, step_s * 1.9, growl_hz=1800.0)
                        mix_into(bass, b_snd, int((bar_t0 + st * step_s) * SR), 0.68)
            else:
                # Orchestral/Anthemic deep sustained sub-cello pedal
                b_snd = synth_reese_bass(chord_root, bar_s * 0.98, growl_hz=720.0)
                mix_into(bass, b_snd, bar_idx, 0.60 if is_drop else 0.45)

        # ----------------- 3. MELODY, ORCHESTRAL STRINGS, DJENT, SYNTHS -----------------
        # Warm sustaining orchestral string chord bed on bar changes (every 2 bars)
        if bar % 2 == 0 and style in ("orchestral_warmup", "violins_ostinato", "orchestral_dnb", "anthemic_cooldown"):
            oct_shift = 24 if is_peak else 12
            for rel in chord_rel:
                s_note = synth_string_note(root + rel + oct_shift, bar_s * 1.98, staccato=False, bright=1.25 if is_drop else 0.85)
                mix_into(music, s_note, bar_idx, 0.28 if is_drop else 0.22)
            if is_drop or sec == "breakdown":
                # Epic cinematic war brass hits on bar 1 of every 2-bar chord
                brass_notes = [root + r + 12 for r in chord_rel]
                mix_into(music, synth_brass_stab(brass_notes, bar_s * 0.85), bar_idx, 0.42 if is_drop else 0.30)

        # Signature 300-Violins / Presidential Pump blistering 16th-note violin ostinato!
        if style in ("violins_ostinato", "orchestral_dnb", "orchestral_warmup") and sec in ("verse", "buildup1", "drop1", "buildup2", "drop2"):
            v_oct = 36 if (is_peak or style == "orchestral_dnb") else 24
            step_stride = 1 if (is_drop or style == "violins_ostinato") else 2
            for st in range(0, 16, step_stride):
                deg = violin_motif[(st + bar * 2) % len(violin_motif)]
                semi = scale[deg % len(scale)] + 12 * (deg // len(scale))
                v_note = synth_string_note(chord_root + v_oct + semi, step_s * (0.92 if step_stride == 1 else 1.75), staccato=True, bright=1.35 if is_drop else 1.0)
                mix_into(music, v_note, int((bar_t0 + st * step_s) * SR), 0.36 if is_drop else 0.24)

        # Cyber-Djent distorted guitar power-chord chugs + screaming industrial lead
        if style == "cyber_djent" and sec not in ("breakdown", "outro"):
            for st, hit in enumerate(djent_rhythm):
                if hit:
                    # Slight chromatic tension note on step 14
                    m_note = chord_root + (1 if st == 14 and bar % 2 == 1 else 0)
                    pm = (not is_drop) or (st in (2, 5, 13))
                    g_snd = synth_djent_chord(m_note + 12, step_s * (1.8 if not pm else 1.1), palm_mute=pm)
                    mix_into(music, g_snd, int((bar_t0 + st * step_s) * SR), 0.48 if is_drop else 0.36)
            if is_drop and bar % 2 == 0:
                # High industrial saw lead motif
                for st in (0, 3, 6, 8, 12):
                    deg = (st + bar) % len(scale)
                    l_snd = synth_supersaw_note(root + 36 + scale[deg], step_s * 2.5, cutoff_hz=4800.0, pluck=True)
                    mix_into(music, l_snd, int((bar_t0 + st * step_s) * SR), 0.26)

        # Darksynth / Industrial Pulse / Neurofunk driving supersaw arpeggios & soaring leads
        if style in ("darksynth", "industrial_pulse", "neurofunk_dnb", "anthemic_cooldown") and sec not in ("outro",):
            arp_oct = 24 if style != "anthemic_cooldown" else 24
            cutoff = 5200.0 if is_drop else (3200.0 if sec in ("verse", "buildup1", "buildup2") else 1800.0)
            stride = 1 if (is_drop and style != "anthemic_cooldown") else 2
            for st in range(0, 16, stride):
                semi = darksynth_arp[(st + bar) % len(darksynth_arp)]
                a_snd = synth_supersaw_note(chord_root + arp_oct + semi, step_s * (0.95 if stride == 1 else 1.8), cutoff_hz=cutoff, pluck=True)
                mix_into(music, a_snd, int((bar_t0 + st * step_s) * SR), 0.26 if is_drop else 0.18)

            # Anthemic soaring melody during Drops & Breakdown
            if is_drop or (style == "anthemic_cooldown" and sec in ("verse", "breakdown")):
                mel_steps = (0, 6, 8, 12) if style != "anthemic_cooldown" else (0, 4, 8, 12)
                for idx_m, st in enumerate(mel_steps):
                    deg = (bar + idx_m * 2) % len(scale)
                    lead_m = root + (36 if is_peak else 24) + scale[deg]
                    l_snd = synth_supersaw_note(lead_m, step_s * 3.6, cutoff_hz=4400.0 if is_drop else 2400.0, pluck=False)
                    mix_into(music, l_snd, int((bar_t0 + st * step_s) * SR), 0.24 if is_drop else 0.16)

    # Apply lush stereo reverb to melodic/orchestral bus and subtle ambience to snare/fx
    rev_mix = 0.34 if style in ("orchestral_warmup", "violins_ostinato", "anthemic_cooldown", "orchestral_dnb") else 0.22
    music_wet = stereo_reverb(music, mix=rev_mix, decay=0.48)
    drums_wet = stereo_reverb(drums, mix=0.10, decay=0.28)

    # Sidechain pump bass + music slightly under kick transients for modern studio clarity
    sc = kick_env[:, None]
    mix = drums_wet * 0.95 + (bass * sc) * 0.85 + (music_wet * (0.65 + 0.35 * sc)) * 0.90 + fx * 0.85

    # Clean fade-in (0.5s) & fade-out (2.5s)
    n_fi = int(0.5 * SR)
    n_fo = int(2.5 * SR)
    mix[:n_fi] *= np.linspace(0.0, 1.0, n_fi)[:, None]
    mix[-n_fo:] *= np.linspace(1.0, 0.0, n_fo)[:, None]

    # Peak normalize before 16 Hz AM & EBU R128 mastering
    pk = float(np.max(np.abs(mix))) + 1e-9
    mix = (mix / pk) * 0.88
    return mix.astype(np.float32)


def generate_workout_album(
    out_dir: Path,
    preset: str = "strong",
    mod_freq_hz: float = 16.0,
    out_format: str = "mp3",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks_dir = out_dir / "tracks"
    tracks_dir.mkdir(parents=True, exist_ok=True)
    profiles = PRESET_PROFILES[preset]

    playlist_name = "Generative Apex 16Hz Flow"
    records: list[dict[str, Any]] = []
    exported_paths: list[Path] = []
    total_s = 0.0

    with tempfile.TemporaryDirectory(prefix="gen_workout_") as tmp_root:
        tmp = Path(tmp_root)
        for bp in TRACK_BLUEPRINTS:
            t_num = bp["track_number"]
            phase = bp["phase"]
            title = bp["title"]
            bpm = float(bp["bpm"])
            prof = profiles[phase]
            print(f"[GEN {t_num:02d}/{len(TRACK_BLUEPRINTS):02d}] ({phase:11s} | {bpm:5.1f} BPM | {bp['key_name']}) {title}")

            raw = render_generative_track(bp)
            mod_before = measure_modulation_spectrum(raw, sr=SR)

            # Apply exact beat-aligned (beat0 = 0.0) stronger-than-literature 16 Hz Multi-Band AM
            am_audio = apply_multiband_16hz_am(
                audio=raw,
                sr=SR,
                mod_freq_hz=mod_freq_hz,
                d_low=prof.am_low,
                d_mid=prof.am_mid,
                d_high=prof.am_high,
                beat0_s=0.0,
                fade_in_s=2.0,
                taper_out=prof.taper_out,
            )
            am_wav = tmp / f"gen_{t_num:02d}_am.wav"
            sf.write(am_wav, am_audio, SR, subtype="FLOAT")

            safe = re.sub(r'[<>:"/\\|?*]+', "_", f"{t_num:02d} - Apex Flow Lab - {title}")
            dst = tracks_dir / f"{safe}.{out_format}"
            meta = {
                "title": f"{title} [16Hz Generative]",
                "artist": "Apex Flow Lab (Generative Synth)",
                "album": f"{playlist_name} ({preset.title()} 16Hz)",
                "track": f"{t_num}/{len(TRACK_BLUEPRINTS)}",
                "genre": f"Workout / {phase}",
                "comment": f"Generative={bp['style']}; Key={bp['key_name']}; BPM={bpm}; AM={mod_freq_hz}Hz({prof.am_low}/{prof.am_mid}/{prof.am_high})",
            }
            loud_info = master_and_export(
                src_wav=am_wav,
                dst_audio=dst,
                target_lufs=prof.target_lufs,
                metadata=meta,
                out_format=out_format,
                enable_workout_eq=True,
            )

            # Verify final encoded output directly
            ver_wav = tmp / f"gen_{t_num:02d}_ver.wav"
            import subprocess
            subprocess.run(
                ["ffmpeg", "-nostdin", "-y", "-hide_banner", "-loglevel", "error", "-i", str(dst), "-ar", str(SR), "-ac", "2", "-c:a", "pcm_f32le", str(ver_wav)],
                check=True,
                stdin=subprocess.DEVNULL,
            )
            fin_audio, _ = sf.read(ver_wav, dtype="float32")
            fin_dur_s = len(fin_audio) / float(SR)
            mod_after = measure_modulation_spectrum(fin_audio, sr=SR)
            total_s += fin_dur_s
            exported_paths.append(dst)

            print(
                f"    Dur: {fin_dur_s/60:.2f} min | 16Hz SNR: {mod_before['snr_16hz_db']:+5.1f} -> "
                f"{mod_after['snr_16hz_db']:+5.1f} dB (emp depth={mod_after['empirical_16hz_depth']:.2f}) | "
                f"LUFS: {loud_info['output_lufs']:.1f} | TP: {loud_info['output_tp_db']:.1f} dBTP"
            )

            records.append(
                {
                    "track_number": t_num,
                    "phase": phase,
                    "artist": "Apex Flow Lab (Generative)",
                    "title": title,
                    "style": bp["style"],
                    "key": bp["key_name"],
                    "output_path": str(dst),
                    "orig_duration_s": round(len(raw) / float(SR), 2),
                    "final_duration_s": round(fin_dur_s, 2),
                    "native_bpm": bpm,
                    "tempo_factor": 1.0,
                    "final_bpm": bpm,
                    "am_params": {"freq_hz": mod_freq_hz, "d_low": prof.am_low, "d_mid": prof.am_mid, "d_high": prof.am_high},
                    "mod_before": mod_before,
                    "mod_after": mod_after,
                    "loudness": loud_info,
                }
            )

    # Write M3U8 playlist
    m3u = out_dir / "Generative_Apex_16Hz_Flow.m3u8"
    lines = ["#EXTM3U", f"#PLAYLIST:{playlist_name}"]
    for r in records:
        lines.append(f"#EXTINF:{int(round(r['final_duration_s']))},{r['artist']} - {r['title']}")
        lines.append(f"tracks/{Path(r['output_path']).name}")
    m3u.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Build seamless continuous mix
    mix_path = out_dir / f"Generative_Apex_16Hz_Flow_CONTINUOUS_MIX.{out_format}"
    print(f"\nRendering seamless generative continuous mix -> {mix_path.name} ...")
    mix_dur_s = build_continuous_mix(exported_paths, mix_path, crossfade_s=3.0, out_format=out_format)

    report = {
        "playlist_name": playlist_name,
        "preset": preset,
        "mod_freq_hz": mod_freq_hz,
        "track_count": len(records),
        "total_duration_s": round(total_s, 2),
        "total_duration_min": round(total_s / 60.0, 2),
        "continuous_mix_path": str(mix_path),
        "continuous_mix_duration_min": round(mix_dur_s / 60.0, 2),
        "under_60_min_verified": (total_s / 60.0) <= 60.0 and (mix_dur_s / 60.0) <= 60.0,
        "mean_16hz_snr_before_db": round(float(np.mean([r["mod_before"]["snr_16hz_db"] for r in records])), 2),
        "mean_16hz_snr_after_db": round(float(np.mean([r["mod_after"]["snr_16hz_db"] for r in records])), 2),
        "m3u8_path": str(m3u),
        "tracks": records,
    }
    report_path = out_dir / "pipeline_verification_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    dash_png = out_dir / "verification_dashboard.png"
    render_verification_dashboard(report, dash_png)
    print(f"Saved generative report -> {report_path}")
    print(f"Saved generative dashboard -> {dash_png}")
    print(
        f"GENERATIVE SUMMARY: {report['total_duration_min']:.2f} min (mix: {report['continuous_mix_duration_min']:.2f} min, <=60m: {report['under_60_min_verified']}) | "
        f"Mean 16Hz SNR: {report['mean_16hz_snr_before_db']:+.1f} -> {report['mean_16hz_snr_after_db']:+.1f} dB"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate novel 16 Hz flow-state workout playlist.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=get_default_output_dir() / "03_Generative_Apex_16Hz_Flow",
    )
    parser.add_argument("--preset", choices=["literature", "strong", "overdrive"], default="strong")
    parser.add_argument("--mod-freq", type=float, default=16.0)
    parser.add_argument("--format", choices=["mp3", "flac", "wav"], default="mp3")
    args = parser.parse_args()
    generate_workout_album(args.out_dir, preset=args.preset, mod_freq_hz=args.mod_freq, out_format=args.format)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
