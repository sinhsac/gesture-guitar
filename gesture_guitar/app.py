"""Main Gesture Guitar real-time Air Guitar application."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .sound import GuitarSound
from .strings import (
    MAX_STRINGS,
    GuitarString,
    default_strings,
    load_strings_config,
    save_strings_config,
)
from .tracker import HandTracker

logger = logging.getLogger(__name__)

WINDOW_NAME = "Gesture Guitar - Air Guitar"
CAM_WIDTH, CAM_HEIGHT = 1280, 720
PLUCK_THRESHOLD = 28.0   # pixels to trigger a string pluck
PLUCK_COOLDOWN = 0.25    # seconds between consecutive plucks on the same string
FPS = 30
TIP_IDS = (4, 8, 12, 16, 20)  # thumb, index, middle, ring, pinky


def detect_pinch(
    thumb_tip: Optional[Tuple[int, int]],
    index_tip: Optional[Tuple[int, int]],
    threshold: float = 40.0,
) -> Tuple[bool, Optional[Tuple[int, int]]]:
    """Check whether thumb and index finger tips are pinched together."""
    if thumb_tip is None or index_tip is None:
        return False, None
    dist = math.hypot(thumb_tip[0] - index_tip[0], thumb_tip[1] - index_tip[1])
    if dist < threshold:
        mid = ((thumb_tip[0] + index_tip[0]) // 2, (thumb_tip[1] + index_tip[1]) // 2)
        return True, mid
    return False, None


class GestureGuitar:
    """Real-time webcam Air Guitar powered by MediaPipe, OpenCV, and pygame."""

    def __init__(
        self,
        *,
        camera_index: int = 0,
        width: int = CAM_WIDTH,
        height: int = CAM_HEIGHT,
        fps: int = FPS,
        sounds_dir: Optional[str | Path] = None,
        config_path: str | Path = "strings_config.json",
        model_path: Optional[str | Path] = None,
        pluck_threshold: float = PLUCK_THRESHOLD,
        pluck_cooldown: float = PLUCK_COOLDOWN,
        show_help: bool = True,
        init_hardware: bool = True,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self.pluck_threshold = pluck_threshold
        self.pluck_cooldown = pluck_cooldown
        self.show_help = show_help
        self.config_path = Path(config_path)
        self.model_path = model_path
        self.sounds_dir = sounds_dir

        self.strings: List[GuitarString] = default_strings(width, height, MAX_STRINGS)
        self.selected_string: int = -1
        self.dragging_point: Optional[str] = None
        self.TIP_IDS = list(TIP_IDS)

        self.audio: Optional[GuitarSound] = None
        self.tracker: Optional[HandTracker] = None
        self.cap = None

        if init_hardware:
            self._init_hardware()

    def _init_hardware(self) -> None:
        import cv2

        self.audio = GuitarSound(self.sounds_dir)
        self.tracker = HandTracker(model_path=self.model_path)
        self.cap = cv2.VideoCapture(self.camera_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)

    def reset_strings(self) -> None:
        self.strings = default_strings(self.width, self.height, MAX_STRINGS)

    def _handle_pinch_interaction(self, pinch_pos: Optional[Tuple[int, int]], now: float) -> None:
        """Drag the nearest string endpoint while pinching."""
        if pinch_pos is None:
            self.selected_string = -1
            self.dragging_point = None
            return

        if self.selected_string >= 0 and self.dragging_point:
            string = self.strings[self.selected_string]
            if self.dragging_point == "p1":
                string.p1 = np.array(pinch_pos, dtype=float)
            else:
                string.p2 = np.array(pinch_pos, dtype=float)
            return

        best_dist = 45.0
        best: Optional[Tuple[int, str]] = None
        for i, string in enumerate(self.strings):
            if not string.active:
                continue
            d1 = math.hypot(string.p1[0] - pinch_pos[0], string.p1[1] - pinch_pos[1])
            d2 = math.hypot(string.p2[0] - pinch_pos[0], string.p2[1] - pinch_pos[1])
            if d1 < best_dist:
                best_dist = d1
                best = (i, "p1")
            if d2 < best_dist:
                best_dist = d2
                best = (i, "p2")

        if best:
            self.selected_string, self.dragging_point = best

    def _check_plucks(self, finger_tips: Sequence[Tuple[int, int]], now: float) -> List[int]:
        """Trigger audio playback when any fingertip crosses an active string."""
        plucked: List[int] = []
        for tip in finger_tips:
            for string in self.strings:
                if not string.active:
                    continue
                dist = string.distance_to_point(tip)
                if dist < self.pluck_threshold and (now - string.last_pluck_time) > self.pluck_cooldown:
                    string.last_pluck_time = now
                    string.vibrating = 1.0
                    vol = 1.0 - (dist / self.pluck_threshold) * 0.4
                    if self.audio is not None:
                        self.audio.play_note(string.frequency, volume=vol)
                    plucked.append(string.idx)
        return plucked

    def _draw_strings(self, frame, now: float) -> None:
        import cv2

        for string in self.strings:
            if not string.active:
                continue
            offset = 0
            if string.vibrating > 0.05:
                offset = int(8 * string.vibrating * math.sin(now * 40))
                string.vibrating *= 0.92

            p1 = (int(string.p1[0] + offset), int(string.p1[1]))
            p2 = (int(string.p2[0] + offset), int(string.p2[1]))

            cv2.line(frame, p1, p2, (40, 40, 40), 8, cv2.LINE_AA)
            cv2.line(frame, p1, p2, string.color, 3, cv2.LINE_AA)

            handle_color = (0, 255, 255) if self.selected_string == string.idx else (200, 200, 200)
            cv2.circle(frame, p1, 10, handle_color, -1, cv2.LINE_AA)
            cv2.circle(frame, p2, 10, handle_color, -1, cv2.LINE_AA)
            cv2.circle(frame, p1, 10, (30, 30, 30), 2, cv2.LINE_AA)
            cv2.circle(frame, p2, 10, (30, 30, 30), 2, cv2.LINE_AA)

            mid = string.mid_point()
            label = f"{string.frequency:.0f}Hz"
            cv2.putText(
                frame,
                label,
                (int(mid[0]) + 12, int(mid[1])),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                string.color,
                1,
                cv2.LINE_AA,
            )

    def _draw_help(self, frame) -> None:
        if not self.show_help:
            return
        import cv2

        lines = [
            "=== GESTURE GUITAR ===",
            "Pinch (thumb + index) to drag string endpoints",
            "Touch a string with any fingertip to pluck",
            "1-6 : Toggle strings 1-6",
            "+/- : Add / remove string",
            "R   : Reset default layout",
            "S/L : Save / Load layout",
            "H   : Toggle help overlay",
            "Q   : Quit",
        ]
        y = 30
        for line in lines:
            cv2.putText(frame, line, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, line, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
            y += 26

    def _draw_status(self, frame, fps: float, n_hands: int) -> None:
        import cv2

        _, w = frame.shape[:2]
        active_count = sum(1 for s in self.strings if s.active)
        text = f"FPS: {fps:.0f} | Hands: {n_hands} | Strings: {active_count}"
        cv2.putText(frame, text, (w - 380, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (w - 380, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 180), 1, cv2.LINE_AA)

    def save_config(self) -> Path:
        saved = save_strings_config(self.strings, self.config_path)
        logger.info("Saved string config -> %s", saved)
        return saved

    def load_config(self) -> bool:
        if not self.config_path.is_file():
            logger.warning("No config file found: %s", self.config_path)
            return False
        self.strings = load_strings_config(self.config_path)
        logger.info("Loaded string config <- %s", self.config_path)
        return True

    def close(self) -> None:
        if self.cap is not None:
            import cv2

            self.cap.release()
            self.cap = None
            cv2.destroyAllWindows()
        if self.tracker is not None:
            self.tracker.close()
            self.tracker = None
        if self.audio is not None:
            self.audio.close()
            self.audio = None

    def run(self) -> int:
        import cv2

        if self.cap is None or self.tracker is None or self.audio is None:
            self._init_hardware()

        if not self.cap.isOpened():
            logger.error("Cannot open webcam (camera index %d).", self.camera_index)
            self.close()
            return 1

        print("Starting Gesture Guitar...")
        print("Press H to toggle help, Q or ESC to quit.")

        prev_time = cv2.getTickCount()
        fps = 0.0

        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    logger.error("Failed to read frame from camera. Check your webcam.")
                    break

                frame = cv2.flip(frame, 1)
                now = cv2.getTickCount() / cv2.getTickFrequency()
                hands_px = self.tracker.process(frame, timestamp_ms=int(now * 1000))
                self.tracker.draw_hands(frame, hands_px)

                finger_tips: List[Tuple[int, int]] = []
                pinch_pos: Optional[Tuple[int, int]] = None

                for pts in hands_px:
                    tips = [pts[i] for i in self.TIP_IDS]
                    finger_tips.extend(tips)
                    is_pinch, mid = detect_pinch(tips[0], tips[1])
                    if is_pinch and mid is not None:
                        pinch_pos = mid
                        cv2.circle(frame, mid, 15, (0, 255, 255), 2, cv2.LINE_AA)

                self._handle_pinch_interaction(pinch_pos, now)
                self._check_plucks(finger_tips, now)

                self._draw_strings(frame, now)
                self._draw_help(frame)

                curr = cv2.getTickCount()
                fps = 0.9 * fps + 0.1 * (cv2.getTickFrequency() / (curr - prev_time + 1e-6))
                prev_time = curr
                self._draw_status(frame, fps, len(hands_px))

                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), 27):
                    break
                elif key == ord("h"):
                    self.show_help = not self.show_help
                elif key == ord("r"):
                    self.reset_strings()
                    logger.info("Reset strings to default layout")
                elif key == ord("s"):
                    self.save_config()
                elif key == ord("l"):
                    self.load_config()
                elif key in (ord("+"), ord("=")):
                    for string in self.strings:
                        if not string.active:
                            string.active = True
                            break
                elif key == ord("-"):
                    for string in reversed(self.strings):
                        if string.active:
                            string.active = False
                            break
                elif ord("1") <= key <= ord("6"):
                    idx = key - ord("1")
                    if idx < len(self.strings):
                        self.strings[idx].active = not self.strings[idx].active
        finally:
            self.close()

        print("Exited Gesture Guitar. Thanks for playing!")
        return 0
