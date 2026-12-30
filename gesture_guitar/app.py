"""Main Gesture Guitar real-time Air Guitar application."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .sound import GuitarSound
from .strings import (
    BASE_FREQS,
    DEFAULT_PANEL_WIDTH,
    MIN_DRAW_LEN,
    STRING_COLORS,
    STRING_NAMES,
    STRING_THICKNESS,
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


@dataclass(frozen=True)
class PanelButton:
    """Interactive button in the right-side string selector panel."""

    action: str               # "type" | "undo" | "reset" | "clear"
    value: Optional[int]      # string type index 0..5 for "type", else None
    label: str
    sublabel: str
    rect: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    color: Tuple[int, int, int]

    def contains(self, pt: Optional[Tuple[int, int]]) -> bool:
        if pt is None:
            return False
        x, y = pt
        x1, y1, x2, y2 = self.rect
        return x1 <= x <= x2 and y1 <= y <= y2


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
        panel_width: int = DEFAULT_PANEL_WIDTH,
        init_hardware: bool = True,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.frame_width = width
        self.frame_height = height
        self.fps = fps
        self.pluck_threshold = pluck_threshold
        self.pluck_cooldown = pluck_cooldown
        self.show_help = show_help
        self.panel_width = panel_width
        self.config_path = Path(config_path)
        self.model_path = model_path
        self.sounds_dir = sounds_dir

        # Start with a single default string; users pick other types from the right panel to draw.
        self.strings: List[GuitarString] = default_strings(
            width, height, num_strings=1, panel_width=self.panel_width
        )

        # Anchor-dragging state (Play Mode)
        self.selected_string: int = -1
        self.dragging_point: Optional[str] = None
        self._drag_source: Optional[str] = None  # "pinch" | "mouse"

        # Draw Mode state (triggered by choosing a string type in the right panel or keys 1-6)
        self.draw_string_type: Optional[int] = None
        self.drawing_p1: Optional[Tuple[int, int]] = None
        self.drawing_p2: Optional[Tuple[int, int]] = None
        self._draw_source: Optional[str] = None  # "pinch" | "mouse"

        # Pointer / gesture tracking for panel UI
        self._mouse_pos: Optional[Tuple[int, int]] = None
        self._was_pinching: bool = False
        self._panel_buttons: List[PanelButton] = self._build_panel_buttons(width, height)
        self._status_banner: str = ""
        self._status_banner_until: float = 0.0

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

    # ------------------------------------------------------------------
    # Right-side panel geometry & actions
    # ------------------------------------------------------------------
    def _effective_panel_width(self, frame_w: int) -> int:
        return min(self.panel_width, max(150, frame_w // 4))

    def _panel_x(self, frame_w: Optional[int] = None) -> int:
        w = frame_w if frame_w is not None else self.frame_width
        return w - self._effective_panel_width(w)

    def _is_in_panel(self, pt: Optional[Tuple[int, int]], frame_w: Optional[int] = None) -> bool:
        if pt is None:
            return False
        return pt[0] >= self._panel_x(frame_w)

    def _clamp_to_canvas(self, pt: Tuple[int, int]) -> Tuple[int, int]:
        max_x = max(20, self._panel_x(self.frame_width) - 10)
        max_y = max(20, self.frame_height - 10)
        x = max(10, min(max_x, int(pt[0])))
        y = max(10, min(max_y, int(pt[1])))
        return (x, y)

    def _build_panel_buttons(self, frame_w: int, frame_h: int) -> List[PanelButton]:
        pw = self._effective_panel_width(frame_w)
        px = frame_w - pw
        pad = 12
        x1 = px + pad
        x2 = frame_w - pad

        # Adapt button heights cleanly for both 720p and smaller 480p webcams
        header_h = 74
        footer_h = 62
        avail_h = max(240, frame_h - header_h - footer_h)
        # 6 string type buttons + gap + 3 action buttons
        gap = 7
        total_slots = 9
        btn_h = max(24, min(46, (avail_h - gap * (total_slots + 1)) // total_slots))

        buttons: List[PanelButton] = []
        y = header_h
        for i in range(len(BASE_FREQS)):
            buttons.append(
                PanelButton(
                    action="type",
                    value=i,
                    label=f"{i + 1}  {STRING_NAMES[i]}",
                    sublabel=f"{BASE_FREQS[i]:.0f}Hz",
                    rect=(x1, y, x2, y + btn_h),
                    color=STRING_COLORS[i],
                )
            )
            y += btn_h + gap

        y += 8  # separator space before action buttons
        action_h = max(24, min(38, btn_h - 4))
        actions = [
            ("undo", "UNDO", "Remove last", (80, 170, 255)),
            ("reset", "RESET (1)", "1 default string", (120, 220, 160)),
            ("clear", "CLEAR ALL", "Empty canvas", (110, 110, 240)),
        ]
        for action, label, sublabel, color in actions:
            buttons.append(
                PanelButton(
                    action=action,
                    value=None,
                    label=label,
                    sublabel=sublabel,
                    rect=(x1, y, x2, y + action_h),
                    color=color,
                )
            )
            y += action_h + gap

        return buttons

    def _set_banner(self, message: str, now: float, duration: float = 2.5) -> None:
        self._status_banner = message
        self._status_banner_until = now + duration

    def select_string_type(self, string_type: Optional[int], now: float = 0.0) -> None:
        """Select a string type (0..5) to enter Draw Mode, or None to return to Play Mode."""
        if string_type is None:
            self.draw_string_type = None
            self._cancel_drawing()
            return

        idx = int(string_type) % len(BASE_FREQS)
        if self.draw_string_type == idx:
            self.draw_string_type = None
            self._cancel_drawing()
            self._set_banner("Play Mode", now, 1.5)
        else:
            self.draw_string_type = idx
            self._cancel_drawing()
            self.selected_string = -1
            self.dragging_point = None
            self._drag_source = None
            self._set_banner(f"Draw {STRING_NAMES[idx]}: drag mouse or pinch-drag", now, 3.0)

    def _activate_panel_button(self, btn: PanelButton, now: float = 0.0) -> None:
        if btn.action == "type" and btn.value is not None:
            self.select_string_type(btn.value, now=now)
        elif btn.action == "undo":
            if self.strings:
                removed = self.strings.pop()
                self._set_banner(f"Removed {removed.note_name}", now, 1.8)
            else:
                self._set_banner("No strings to undo", now, 1.5)
        elif btn.action == "reset":
            self.reset_strings()
            self._set_banner("Reset to 1 default string", now, 2.0)
        elif btn.action == "clear":
            self.strings.clear()
            self.selected_string = -1
            self.dragging_point = None
            self._cancel_drawing()
            self._set_banner("Cleared all strings", now, 2.0)

    def _find_panel_button(self, pt: Optional[Tuple[int, int]]) -> Optional[PanelButton]:
        if pt is None:
            return None
        for btn in self._panel_buttons:
            if btn.contains(pt):
                return btn
        return None

    # ------------------------------------------------------------------
    # String management & drawing helpers
    # ------------------------------------------------------------------
    def reset_strings(self) -> None:
        self.strings = default_strings(
            self.frame_width,
            self.frame_height,
            num_strings=1,
            panel_width=self._effective_panel_width(self.frame_width),
        )
        self.selected_string = -1
        self.dragging_point = None
        self._drag_source = None
        self.draw_string_type = None
        self._cancel_drawing()

    def _cancel_drawing(self) -> None:
        self.drawing_p1 = None
        self.drawing_p2 = None
        self._draw_source = None

    def _commit_drawn_string(self, now: float = 0.0) -> Optional[GuitarString]:
        if self.draw_string_type is None or self.drawing_p1 is None or self.drawing_p2 is None:
            self._cancel_drawing()
            return None

        p1 = self._clamp_to_canvas(self.drawing_p1)
        p2 = self._clamp_to_canvas(self.drawing_p2)
        dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        string_type = self.draw_string_type
        self._cancel_drawing()

        if dist < MIN_DRAW_LEN:
            self._set_banner(f"String too short (min {MIN_DRAW_LEN}px)", now, 1.8)
            return None

        new_string = GuitarString(string_type, p1, p2, active=True)
        self.strings.append(new_string)
        self.draw_string_type = None  # return to Play Mode immediately after creating
        self._set_banner(f"Added {new_string.note_name} ({new_string.frequency:.0f}Hz)", now, 2.2)
        return new_string

    def _find_nearest_anchor(
        self,
        pos: Tuple[int, int],
        max_dist: float = 45.0,
    ) -> Optional[Tuple[int, str]]:
        best_dist = max_dist
        best: Optional[Tuple[int, str]] = None
        for i, string in enumerate(self.strings):
            if not string.active:
                continue
            d1 = math.hypot(string.p1[0] - pos[0], string.p1[1] - pos[1])
            d2 = math.hypot(string.p2[0] - pos[0], string.p2[1] - pos[1])
            if d1 < best_dist:
                best_dist = d1
                best = (i, "p1")
            if d2 < best_dist:
                best_dist = d2
                best = (i, "p2")
        return best

    # ------------------------------------------------------------------
    # Mouse & Hand-Pinch interactions
    # ------------------------------------------------------------------
    def _handle_mouse_event(self, event: int, x: int, y: int, now: float = 0.0) -> None:
        import cv2

        pt = (int(x), int(y))
        self._mouse_pos = pt

        if event == cv2.EVENT_LBUTTONDOWN:
            btn = self._find_panel_button(pt)
            if btn is not None:
                self._activate_panel_button(btn, now=now)
                return

            if self._is_in_panel(pt):
                return

            # In Draw Mode: start drawing a new string
            if self.draw_string_type is not None:
                clamped = self._clamp_to_canvas(pt)
                self.drawing_p1 = clamped
                self.drawing_p2 = clamped
                self._draw_source = "mouse"
                return

            # In Play Mode: allow dragging existing string anchors with the mouse
            anchor = self._find_nearest_anchor(pt, max_dist=26.0)
            if anchor is not None:
                self.selected_string, self.dragging_point = anchor
                self._drag_source = "mouse"

        elif event == cv2.EVENT_MOUSEMOVE:
            if self._draw_source == "mouse" and self.drawing_p1 is not None:
                self.drawing_p2 = self._clamp_to_canvas(pt)
            elif self._drag_source == "mouse" and self.selected_string >= 0 and self.dragging_point:
                if self.selected_string < len(self.strings):
                    clamped = self._clamp_to_canvas(pt)
                    s = self.strings[self.selected_string]
                    if self.dragging_point == "p1":
                        s.p1 = np.array(clamped, dtype=float)
                    else:
                        s.p2 = np.array(clamped, dtype=float)

        elif event == cv2.EVENT_LBUTTONUP:
            if self._draw_source == "mouse" and self.drawing_p1 is not None:
                self.drawing_p2 = self._clamp_to_canvas(pt)
                self._commit_drawn_string(now=now)
            if self._drag_source == "mouse":
                self.selected_string = -1
                self.dragging_point = None
                self._drag_source = None

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        import cv2

        now = cv2.getTickCount() / cv2.getTickFrequency()
        self._handle_mouse_event(event, x, y, now=now)

    def _handle_pinch_interaction(self, pinch_pos: Optional[Tuple[int, int]], now: float) -> None:
        """Handle pinch gestures for panel selection, drawing new strings, or moving anchors."""
        was_pinching = self._was_pinching
        self._was_pinching = pinch_pos is not None

        # Pinch released
        if pinch_pos is None:
            if self._draw_source == "pinch" and self.drawing_p1 is not None:
                self._commit_drawn_string(now=now)
            if self._drag_source in ("pinch", None):
                self.selected_string = -1
                self.dragging_point = None
                self._drag_source = None
            return

        # Edge trigger: pinch just started over a right-panel button
        if not was_pinching:
            btn = self._find_panel_button(pinch_pos)
            if btn is not None:
                self._activate_panel_button(btn, now=now)
                return

        # Continue pinch-drawing if already drawing
        if self._draw_source == "pinch" and self.drawing_p1 is not None:
            self.drawing_p2 = self._clamp_to_canvas(pinch_pos)
            return

        # Start pinch-drawing in Draw Mode (on canvas outside panel)
        if self.draw_string_type is not None and not self._is_in_panel(pinch_pos):
            if not was_pinching and self._draw_source is None:
                clamped = self._clamp_to_canvas(pinch_pos)
                self.drawing_p1 = clamped
                self.drawing_p2 = clamped
                self._draw_source = "pinch"
            return

        # Ignore panel area for anchor dragging
        if self._is_in_panel(pinch_pos) and self.selected_string < 0:
            return

        # Continue dragging an already grabbed anchor
        if self.selected_string >= 0 and self.dragging_point and self._drag_source in ("pinch", None):
            if self.selected_string < len(self.strings):
                clamped = self._clamp_to_canvas(pinch_pos)
                string = self.strings[self.selected_string]
                if self.dragging_point == "p1":
                    string.p1 = np.array(clamped, dtype=float)
                else:
                    string.p2 = np.array(clamped, dtype=float)
            return

        # Grab nearest existing string anchor
        anchor = self._find_nearest_anchor(pinch_pos, max_dist=45.0)
        if anchor is not None:
            self.selected_string, self.dragging_point = anchor
            self._drag_source = "pinch"

    def _check_plucks(self, finger_tips: Sequence[Tuple[int, int]], now: float) -> List[int]:
        """Trigger audio playback & realistic wave vibration when a fingertip plucks a string."""
        # Avoid accidental plucks while drawing a new string or dragging an anchor
        if self.drawing_p1 is not None or self.selected_string >= 0:
            return []

        plucked: List[int] = []
        for tip in finger_tips:
            if self._is_in_panel(tip):
                continue
            for i, string in enumerate(self.strings):
                if not string.active:
                    continue
                dist = string.distance_to_point(tip)
                if dist < self.pluck_threshold and (now - string.last_pluck_time) > self.pluck_cooldown:
                    vol = 1.0 - (dist / self.pluck_threshold) * 0.4
                    string.trigger_pluck(now, pt=tip, strength=vol)
                    if self.audio is not None:
                        self.audio.play_note(string.frequency, volume=vol)
                    plucked.append(i)
        return plucked

    # ------------------------------------------------------------------
    # Rendering: realistic vibrating strings, drawing preview, right panel
    # ------------------------------------------------------------------
    def _draw_strings(self, frame, now: float) -> None:
        import cv2

        # Separate translucent layer for vibrating string shimmer / motion blur
        glow_layer = None
        has_vibration = False

        for i, string in enumerate(self.strings):
            if not string.active:
                continue

            p1 = (int(round(string.p1[0])), int(round(string.p1[1])))
            p2 = (int(round(string.p2[0])), int(round(string.p2[1])))
            thick = string.thickness

            if string.vibrating > 0.015:
                pts_pos = string.compute_wave_points(now, num_segments=36, phase_sign=1.0)
                if string.vibrating > 0.015:
                    pts_neg = string.compute_wave_points(now, num_segments=36, phase_sign=-1.0)
                    poly_pos = np.round(pts_pos).astype(np.int32).reshape((-1, 1, 2))
                    poly_neg = np.round(pts_neg).astype(np.int32).reshape((-1, 1, 2))

                    if glow_layer is None:
                        glow_layer = frame.copy()
                    has_vibration = True

                    # Soft motion-blur ghost envelope (anti-phase + wide colored glow)
                    cv2.polylines(glow_layer, [poly_pos], False, string.color, thick + 6, cv2.LINE_AA)
                    cv2.polylines(glow_layer, [poly_neg], False, string.color, max(1, thick), cv2.LINE_AA)

                    # Subtle pluck ripple at the exact spot the finger hit
                    elapsed = max(0.0, now - string.last_pluck_time)
                    if elapsed < 0.35:
                        ripple_t = elapsed / 0.35
                        ripple_pt = string.pluck_point()
                        center = (int(round(ripple_pt[0])), int(round(ripple_pt[1])))
                        radius = int(10 + 34 * ripple_t)
                        cv2.circle(glow_layer, center, radius, string.color, 2, cv2.LINE_AA)

                    # Crisp vibrating string curve (anchors remain pinned at p1 & p2!)
                    cv2.polylines(frame, [poly_pos], False, (30, 30, 30), thick + 4, cv2.LINE_AA)
                    cv2.polylines(frame, [poly_pos], False, string.color, thick, cv2.LINE_AA)
                    # Bright metallic specular highlight down the core while vibrating
                    if string.vibrating > 0.25:
                        cv2.polylines(frame, [poly_pos], False, (245, 250, 255), 1, cv2.LINE_AA)
                else:
                    cv2.line(frame, p1, p2, (35, 35, 35), thick + 4, cv2.LINE_AA)
                    cv2.line(frame, p1, p2, string.color, thick, cv2.LINE_AA)
            else:
                # Rest state: taut straight string
                cv2.line(frame, p1, p2, (35, 35, 35), thick + 4, cv2.LINE_AA)
                cv2.line(frame, p1, p2, string.color, thick, cv2.LINE_AA)
                cv2.line(frame, p1, p2, (235, 235, 235), 1, cv2.LINE_AA)

            # Fixed anchor pegs at p1 and p2 (NEVER vibrate!)
            is_grabbed = self.selected_string == i
            p1_col = (0, 255, 255) if (is_grabbed and self.dragging_point == "p1") else (220, 220, 225)
            p2_col = (0, 255, 255) if (is_grabbed and self.dragging_point == "p2") else (220, 220, 225)

            for pt_anchor, col in ((p1, p1_col), (p2, p2_col)):
                cv2.circle(frame, pt_anchor, 10, (25, 25, 30), -1, cv2.LINE_AA)
                cv2.circle(frame, pt_anchor, 7, col, -1, cv2.LINE_AA)
                cv2.circle(frame, pt_anchor, 3, string.color, -1, cv2.LINE_AA)

            # Note & frequency label near midpoint
            mid = string.mid_point()
            label = f"{string.note_name} {string.frequency:.0f}Hz"
            lx, ly = int(mid[0]) + 14, int(mid[1])
            cv2.putText(frame, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.48, string.color, 1, cv2.LINE_AA)

        if has_vibration and glow_layer is not None:
            cv2.addWeighted(glow_layer, 0.35, frame, 0.65, 0, dst=frame)

    def _draw_new_string_preview(self, frame) -> None:
        if self.draw_string_type is None or self.drawing_p1 is None or self.drawing_p2 is None:
            return
        import cv2

        p1 = self.drawing_p1
        p2 = self.drawing_p2
        color = STRING_COLORS[self.draw_string_type]
        preview = GuitarString(self.draw_string_type, p1, p2)

        cv2.line(frame, p1, p2, (20, 20, 20), 6, cv2.LINE_AA)
        cv2.line(frame, p1, p2, color, 2, cv2.LINE_AA)
        cv2.circle(frame, p1, 10, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(frame, p2, 10, (0, 255, 255), 2, cv2.LINE_AA)

        mid = ((p1[0] + p2[0]) // 2 + 12, (p1[1] + p2[1]) // 2)
        if preview.length < MIN_DRAW_LEN:
            text = f"{preview.note_name} (drag longer...)"
            txt_col = (180, 180, 255)
        else:
            text = f"+ {preview.note_name} {preview.frequency:.0f}Hz"
            txt_col = color
        cv2.putText(frame, text, mid, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, mid, cv2.FONT_HERSHEY_SIMPLEX, 0.55, txt_col, 1, cv2.LINE_AA)

    def _draw_right_panel(
        self,
        frame,
        pointer_pts: Sequence[Tuple[int, int]],
    ) -> None:
        import cv2

        h, w = frame.shape[:2]
        px = self._panel_x(w)

        # Semi-transparent dark glass sidebar
        overlay = frame.copy()
        cv2.rectangle(overlay, (px, 0), (w, h), (18, 22, 34), -1)
        cv2.addWeighted(overlay, 0.76, frame, 0.24, 0, dst=frame)
        cv2.line(frame, (px, 0), (px, h), (70, 85, 115), 2)

        # Panel title & mode indicator
        cv2.putText(
            frame,
            "STRINGS",
            (px + 14, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (240, 245, 255),
            2,
            cv2.LINE_AA,
        )
        if self.draw_string_type is not None:
            mode_txt = f"DRAW: {STRING_NAMES[self.draw_string_type]}"
            mode_col = STRING_COLORS[self.draw_string_type]
        else:
            mode_txt = "MODE: PLAY"
            mode_col = (100, 255, 180)
        cv2.putText(
            frame,
            mode_txt,
            (px + 14, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            mode_col,
            1,
            cv2.LINE_AA,
        )

        # Buttons
        for btn in self._panel_buttons:
            x1, y1, x2, y2 = btn.rect
            is_selected = btn.action == "type" and btn.value == self.draw_string_type
            is_hovered = any(btn.contains(p) for p in pointer_pts)

            if is_selected:
                bg_col = (48, 68, 96)
                border_col = btn.color
                border_w = 2
            elif is_hovered:
                bg_col = (42, 52, 74)
                border_col = (190, 210, 240)
                border_w = 2
            else:
                bg_col = (28, 34, 50)
                border_col = (60, 72, 98)
                border_w = 1

            cv2.rectangle(frame, (x1, y1), (x2, y2), bg_col, -1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), border_col, border_w)

            # Left color swatch bar
            cv2.rectangle(frame, (x1, y1), (x1 + 6, y2), btn.color, -1)

            cy = (y1 + y2) // 2
            if btn.action == "type" and btn.value is not None:
                cv2.putText(
                    frame,
                    btn.label,
                    (x1 + 14, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (245, 248, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    btn.sublabel,
                    (x2 - 58, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    btn.color,
                    1,
                    cv2.LINE_AA,
                )
                # Tiny gauge indicator line
                gauge_y = y2 - 5
                cv2.line(
                    frame,
                    (x1 + 14, gauge_y),
                    (x2 - 10, gauge_y),
                    btn.color,
                    max(1, STRING_THICKNESS[btn.value] - 1),
                    cv2.LINE_AA,
                )
            else:
                cv2.putText(
                    frame,
                    btn.label,
                    (x1 + 14, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.47,
                    (235, 240, 250),
                    1,
                    cv2.LINE_AA,
                )

        # Footer instruction inside panel
        if self.draw_string_type is not None:
            hints = ["Drag mouse or", "pinch-drag on", "canvas to draw"]
        else:
            hints = ["Click/pinch type", "above to draw.", "Pinch peg: tune"]
        fy = h - 46
        for line in hints:
            cv2.putText(frame, line, (px + 12, fy), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (165, 180, 205), 1, cv2.LINE_AA)
            fy += 15

    def _draw_help(self, frame) -> None:
        if not self.show_help:
            return
        import cv2

        lines = [
            "=== GESTURE GUITAR ===",
            "Pick string on right panel -> drag/pinch-drag to draw",
            "Touch a string with any fingertip to pluck",
            "Pinch/drag anchor pegs to move or tune pitch",
            "1-6 : Pick string type to draw",
            "Z/Bksp: Undo  |  C: Clear  |  R: Reset (1 string)",
            "S/L : Save / Load  |  H: Help  |  Q/ESC: Quit",
        ]
        y = 28
        for line in lines:
            cv2.putText(frame, line, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, line, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 240, 240), 1, cv2.LINE_AA)
            y += 24

    def _draw_status(self, frame, fps: float, n_hands: int, now: float) -> None:
        import cv2

        h, w = frame.shape[:2]
        px = self._panel_x(w)
        active_count = sum(1 for s in self.strings if s.active)
        text = f"FPS: {fps:.0f} | Hands: {n_hands} | Strings: {active_count}"
        tx = max(15, px - 335)
        cv2.putText(frame, text, (tx, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (tx, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 255, 180), 1, cv2.LINE_AA)

        if self._status_banner and now < self._status_banner_until:
            bx = 18
            by = h - 22
            cv2.putText(frame, self._status_banner, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, self._status_banner, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (80, 240, 255), 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Config I/O & Main Loop
    # ------------------------------------------------------------------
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

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WINDOW_NAME, self._on_mouse)

        print("Starting Gesture Guitar...")
        print("Pick a string type from the right panel (or press 1-6) and drag/pinch-drag to draw.")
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
                h, w = frame.shape[:2]
                if w != self.frame_width or h != self.frame_height:
                    self.frame_width, self.frame_height = w, h
                    self._panel_buttons = self._build_panel_buttons(w, h)
                    # Keep the initial single string centered if camera returned a different resolution
                    if len(self.strings) == 1 and self.strings[0].last_pluck_time < 0:
                        self.strings = default_strings(
                            w, h, num_strings=1, panel_width=self._effective_panel_width(w)
                        )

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
                        cv2.circle(frame, mid, 14, (0, 255, 255), 2, cv2.LINE_AA)

                self._handle_pinch_interaction(pinch_pos, now)
                self._check_plucks(finger_tips, now)

                self._draw_strings(frame, now)
                self._draw_new_string_preview(frame)

                pointer_pts: List[Tuple[int, int]] = list(finger_tips)
                if self._mouse_pos is not None:
                    pointer_pts.append(self._mouse_pos)
                if pinch_pos is not None:
                    pointer_pts.append(pinch_pos)
                self._draw_right_panel(frame, pointer_pts)

                self._draw_help(frame)

                curr = cv2.getTickCount()
                fps = 0.9 * fps + 0.1 * (cv2.getTickFrequency() / (curr - prev_time + 1e-6))
                prev_time = curr
                self._draw_status(frame, fps, len(hands_px), now)

                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break
                elif key == 27:  # ESC cancels Draw Mode first, or quits
                    if self.draw_string_type is not None or self.drawing_p1 is not None:
                        self.select_string_type(None, now=now)
                    else:
                        break
                elif key == ord("h"):
                    self.show_help = not self.show_help
                elif key == ord("r"):
                    self.reset_strings()
                    self._set_banner("Reset to 1 default string", now, 2.0)
                elif key in (ord("z"), 8):  # Z or Backspace
                    if self.strings:
                        removed = self.strings.pop()
                        self._set_banner(f"Removed {removed.note_name}", now, 1.8)
                elif key == ord("c"):
                    self.strings.clear()
                    self.selected_string = -1
                    self.dragging_point = None
                    self._cancel_drawing()
                    self._set_banner("Cleared all strings", now, 2.0)
                elif key == ord("s"):
                    self.save_config()
                    self._set_banner("Saved string layout", now, 2.0)
                elif key == ord("l"):
                    if self.load_config():
                        self._set_banner("Loaded string layout", now, 2.0)
                    else:
                        self._set_banner("No saved config found", now, 2.0)
                elif ord("1") <= key <= ord("6"):
                    self.select_string_type(key - ord("1"), now=now)
        finally:
            self.close()

        print("Exited Gesture Guitar. Thanks for playing!")
        return 0
