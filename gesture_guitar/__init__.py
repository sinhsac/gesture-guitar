"""Gesture Guitar — Virtual Air Guitar with real-time hand tracking."""

from __future__ import annotations

__version__ = "0.1.0"

from .sound import GuitarSound, default_sounds_dir, nearest_note
from .strings import (
    BASE_FREQS,
    MAX_STRING_LEN,
    MAX_STRINGS,
    MIN_STRING_LEN,
    STRING_COLORS,
    GuitarString,
    String,
    default_strings,
    load_strings_config,
    save_strings_config,
)
from .synthesis import (
    DURATION,
    NOTE_FREQS,
    NOTE_NAMES,
    SAMPLE_RATE,
    generate_default_sounds,
    karplus_strong,
    save_wav,
)
from .tracker import HAND_CONNECTIONS, HandTracker, ensure_hand_landmarker_model
from .app import GestureGuitar, detect_pinch

__all__ = [
    "__version__",
    "BASE_FREQS",
    "DURATION",
    "HAND_CONNECTIONS",
    "MAX_STRINGS",
    "MAX_STRING_LEN",
    "MIN_STRING_LEN",
    "NOTE_FREQS",
    "NOTE_NAMES",
    "SAMPLE_RATE",
    "STRING_COLORS",
    "GestureGuitar",
    "GuitarSound",
    "GuitarString",
    "HandTracker",
    "String",
    "default_sounds_dir",
    "default_strings",
    "detect_pinch",
    "ensure_hand_landmarker_model",
    "generate_default_sounds",
    "karplus_strong",
    "load_strings_config",
    "nearest_note",
    "save_strings_config",
    "save_wav",
]
