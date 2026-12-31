"""Gesture Guitar — Virtual Air Guitar with real-time 2-hand tracking."""

from __future__ import annotations

__version__ = "0.3.0"

from .sound import GuitarSound, default_sounds_dir, nearest_note
from .strings import (
    BASE_FREQS,
    DEFAULT_PANEL_WIDTH,
    MAX_STRING_LEN,
    MAX_STRINGS,
    MIN_DRAW_LEN,
    MIN_STRING_LEN,
    STRING_COLORS,
    STRING_NAMES,
    STRING_THICKNESS,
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
from .tracker import (
    HAND_CONNECTIONS,
    HandTracker,
    default_bundled_model_path,
    ensure_hand_landmarker_model,
)
from .app import GestureGuitar, PanelButton, TrackedHand, detect_pinch

__all__ = [
    "__version__",
    "BASE_FREQS",
    "DEFAULT_PANEL_WIDTH",
    "DURATION",
    "HAND_CONNECTIONS",
    "MAX_STRINGS",
    "MAX_STRING_LEN",
    "MIN_DRAW_LEN",
    "MIN_STRING_LEN",
    "NOTE_FREQS",
    "NOTE_NAMES",
    "SAMPLE_RATE",
    "STRING_COLORS",
    "STRING_NAMES",
    "STRING_THICKNESS",
    "GestureGuitar",
    "GuitarSound",
    "GuitarString",
    "HandTracker",
    "PanelButton",
    "String",
    "TrackedHand",
    "default_bundled_model_path",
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
