"""Cross-version MediaPipe hand tracker (supports both Tasks API and legacy solutions)."""

from __future__ import annotations

import logging
import os
import sys
import urllib.request
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# Standard 21-point MediaPipe hand landmark skeleton connections
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17),                               # Palm base
)


def default_model_cache_path() -> Path:
    """Return a user-writable cache path for `hand_landmarker.task`."""
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "gesture-guitar" / "hand_landmarker.task"


def default_bundled_model_path() -> Path:
    """Locate the bundled `hand_landmarker.task` in both source and PyInstaller builds."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled = Path(meipass) / "gesture_guitar" / "models" / "hand_landmarker.task"
        if bundled.is_file():
            return bundled
    return Path(__file__).resolve().parent / "models" / "hand_landmarker.task"


def ensure_hand_landmarker_model(model_path: Optional[str | Path] = None) -> Path:
    """Locate the bundled MediaPipe HandLandmarker `.task` file (or download as fallback)."""
    if model_path is not None:
        explicit = Path(model_path)
        if explicit.is_file():
            return explicit
        raise FileNotFoundError(f"Hand landmarker model not found: {explicit}")

    bundled = default_bundled_model_path()
    if bundled.is_file() and bundled.stat().st_size > 0:
        return bundled

    cache_path = default_model_cache_path()
    if cache_path.is_file() and cache_path.stat().st_size > 0:
        return cache_path

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".task.tmp")
    logger.info("Downloading MediaPipe hand landmarker model to %s ...", cache_path)
    urllib.request.urlretrieve(HAND_LANDMARKER_MODEL_URL, tmp_path)
    tmp_path.replace(cache_path)
    return cache_path


class HandTracker:
    """Detects up to `max_num_hands` hands and returns 21 pixel landmarks per hand.

    Automatically supports both legacy `mediapipe.solutions.hands` (MediaPipe <= 0.10.21)
    and the modern MediaPipe Tasks `HandLandmarker` API (MediaPipe >= 0.10.30 / 1.x).
    """

    def __init__(
        self,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.6,
        min_tracking_confidence: float = 0.5,
        model_path: Optional[str | Path] = None,
    ) -> None:
        import mediapipe as mp

        self._mp = mp
        self._backend = "none"
        self._hands = None
        self._landmarker = None
        self._timestamp_ms = 0

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands") and model_path is None:
            self._backend = "solutions"
            self._mp_hands = mp.solutions.hands
            self._mp_draw = mp.solutions.drawing_utils
            self._mp_styles = mp.solutions.drawing_styles
            self._hands = self._mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
                model_complexity=1,
            )
            self._last_raw_landmarks = []
        else:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            resolved_model = ensure_hand_landmarker_model(model_path)
            options = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(resolved_model)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)
            self._backend = "tasks"
            self._last_raw_landmarks = []

    @property
    def backend(self) -> str:
        return self._backend

    def process(self, frame_bgr, timestamp_ms: Optional[int] = None) -> List[List[Tuple[int, int]]]:
        """Detect hands in a BGR OpenCV frame and return pixel landmarks."""
        import cv2

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        hands_px: List[List[Tuple[int, int]]] = []

        if self._backend == "solutions" and self._hands is not None:
            results = self._hands.process(rgb)
            self._last_raw_landmarks = list(results.multi_hand_landmarks or [])
            for hand_lms in self._last_raw_landmarks:
                hands_px.append([(int(lm.x * w), int(lm.y * h)) for lm in hand_lms.landmark])
        elif self._backend == "tasks" and self._landmarker is not None:
            if timestamp_ms is None:
                self._timestamp_ms += 33
                ts = self._timestamp_ms
            else:
                ts = max(self._timestamp_ms + 1, int(timestamp_ms))
                self._timestamp_ms = ts
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            results = self._landmarker.detect_for_video(mp_image, ts)
            self._last_raw_landmarks = list(results.hand_landmarks or [])
            for hand_lms in self._last_raw_landmarks:
                hands_px.append([(int(lm.x * w), int(lm.y * h)) for lm in hand_lms])

        return hands_px

    def draw_hands(self, frame_bgr, hands_px: Sequence[Sequence[Tuple[int, int]]]) -> None:
        """Render detected hand skeletons onto `frame_bgr`."""
        if self._backend == "solutions" and self._last_raw_landmarks:
            for hand_lms in self._last_raw_landmarks:
                self._mp_draw.draw_landmarks(
                    frame_bgr,
                    hand_lms,
                    self._mp_hands.HAND_CONNECTIONS,
                    self._mp_styles.get_default_hand_landmarks_style(),
                    self._mp_styles.get_default_hand_connections_style(),
                )
            return

        # Clean OpenCV skeleton rendering for MediaPipe Tasks backend
        import cv2

        for pts in hands_px:
            for start_idx, end_idx in HAND_CONNECTIONS:
                if start_idx < len(pts) and end_idx < len(pts):
                    cv2.line(frame_bgr, pts[start_idx], pts[end_idx], (220, 220, 220), 2, cv2.LINE_AA)
            for idx, pt in enumerate(pts):
                is_tip = idx in (4, 8, 12, 16, 20)
                color = (0, 220, 255) if is_tip else (80, 255, 160)
                radius = 5 if is_tip else 3
                cv2.circle(frame_bgr, pt, radius, color, -1, cv2.LINE_AA)
                cv2.circle(frame_bgr, pt, radius, (30, 30, 30), 1, cv2.LINE_AA)

    def close(self) -> None:
        if self._hands is not None:
            self._hands.close()
            self._hands = None
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
