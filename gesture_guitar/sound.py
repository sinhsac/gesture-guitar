"""Audio playback engine backed by pygame.mixer and bundled WAV samples."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Dict, Optional

from .synthesis import NOTE_FREQS, NOTE_NAMES, SAMPLE_RATE

logger = logging.getLogger(__name__)


def default_sounds_dir() -> Path:
    """Locate the bundled `sounds` directory in both source and PyInstaller builds."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled = Path(meipass) / "gesture_guitar" / "sounds"
        if bundled.is_dir():
            return bundled
    return Path(__file__).resolve().parent / "sounds"


def nearest_note(freq: float) -> str:
    """Return the note name in `NOTE_FREQS` closest to `freq` (Hz)."""
    return min(NOTE_NAMES, key=lambda name: abs(NOTE_FREQS[name] - freq))


class GuitarSound:
    """Loads WAV guitar samples and plays the nearest pitch for a plucked string."""

    def __init__(
        self,
        sounds_dir: Optional[str | Path] = None,
        *,
        init_mixer: bool = True,
    ) -> None:
        self.sounds_dir = Path(sounds_dir) if sounds_dir is not None else default_sounds_dir()
        self.sounds: Dict[str, object] = {}
        self._pygame = None

        if init_mixer:
            self._init_audio()

    def _init_audio(self) -> None:
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        import pygame

        self._pygame = pygame
        pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=2, buffer=512)
        pygame.mixer.set_num_channels(16)
        self._load()

    def _load(self) -> None:
        if self._pygame is None:
            return
        for name in NOTE_NAMES:
            path = self.sounds_dir / f"{name}.wav"
            if path.is_file():
                self.sounds[name] = self._pygame.mixer.Sound(str(path))
            else:
                logger.warning("Missing sound sample: %s", path)

    def play_note(self, freq: float, volume: float = 0.7) -> Optional[str]:
        """Play the sample closest to `freq` (Hz). Returns the note name if played."""
        if not self.sounds:
            return None
        best = nearest_note(freq)
        snd = self.sounds.get(best)
        if snd is None:
            return None
        snd.set_volume(max(0.1, min(1.0, float(volume))))
        snd.play()
        return best

    def close(self) -> None:
        if self._pygame is not None and self._pygame.mixer.get_init():
            self._pygame.mixer.quit()
