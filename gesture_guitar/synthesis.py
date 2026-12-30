"""Karplus-Strong plucked guitar string audio synthesis."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy.io import wavfile

SAMPLE_RATE = 44100
DURATION = 1.8  # seconds

# Standard guitar open-string frequencies (Hz) + fretted notes
NOTE_FREQS: Dict[str, float] = {
    "E2": 82.41,
    "A2": 110.00,
    "D3": 146.83,
    "G3": 196.00,
    "B3": 246.94,
    "E4": 329.63,
    "F4": 349.23,
    "G4": 392.00,
    "A4": 440.00,
    "B4": 493.88,
    "C5": 523.25,
    "D5": 587.33,
    "E5": 659.25,
}

NOTE_NAMES: List[str] = list(NOTE_FREQS.keys())


def karplus_strong(
    freq: float,
    duration: float = DURATION,
    sr: int = SAMPLE_RATE,
    decay: float = 0.996,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Synthesize a plucked guitar-like waveform using Karplus-Strong algorithm."""
    if freq <= 0:
        raise ValueError(f"Frequency must be positive, got {freq}")
    if duration <= 0:
        raise ValueError(f"Duration must be positive, got {duration}")

    n_samples = int(sr * duration)
    period = max(2, int(sr / freq))
    generator = rng if rng is not None else np.random.default_rng()

    # Initial noise burst (pluck)
    buf = generator.uniform(-1.0, 1.0, period).astype(np.float32)

    output = np.empty(n_samples, dtype=np.float32)
    idx = 0
    for i in range(n_samples):
        nxt = idx + 1
        if nxt == period:
            nxt = 0
        sample = buf[idx]
        output[i] = sample
        buf[idx] = decay * 0.5 * (sample + buf[nxt])
        idx = nxt

    # Soft exponential envelope to remove residual noise
    t = np.linspace(0.0, duration, n_samples, dtype=np.float32)
    output *= np.exp(-2.2 * t)

    # Normalize
    peak = float(np.max(np.abs(output)))
    if peak > 0:
        output = output / peak * 0.85
    return output


def save_wav(path: str | Path, data: np.ndarray, sr: int = SAMPLE_RATE) -> Path:
    """Write normalized float audio array to a 16-bit PCM WAV file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(data * 32767.0, -32768.0, 32767.0).astype(np.int16)
    wavfile.write(str(target), sr, pcm)
    return target


def generate_default_sounds(
    out_dir: Optional[str | Path] = None,
    duration: float = DURATION,
    sr: int = SAMPLE_RATE,
    seed: Optional[int] = None,
) -> List[Path]:
    """Generate all default guitar WAV samples into `out_dir`."""
    target_dir = Path(out_dir) if out_dir is not None else Path(__file__).resolve().parent / "sounds"
    target_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    written: List[Path] = []
    for name, freq in NOTE_FREQS.items():
        audio = karplus_strong(freq, duration=duration, sr=sr, rng=rng)
        written.append(save_wav(target_dir / f"{name}.wav", audio, sr=sr))
    return written
