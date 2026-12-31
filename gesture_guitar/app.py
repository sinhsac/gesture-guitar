"""Main Gesture Guitar real-time Air Guitar application with full 2-hand gesture UI."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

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
PANEL_DWELL_TIME = 0.65  # seconds to hold fingertip over a panel card to select it
FPS = 30
TIP_IDS = (4, 8, 12, 16, 20)  # thumb, index, middle, ring, pinky


@dataclass(frozen=True)
class PanelButton:
    """Interactive card/button in the right-side string selector panel."""

    action: str               # "type" | "undo" | "reset" | "clear"
    value: Optional[int]      # string type index 0..5 for "type", else None
    label: str
    sublabel: str
    rect: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    color: Tuple[int, int, int]

    @property
    def key(self) -> Tuple[str, Optional[int]]:
        return (self.action, self.value)

    def contains(self, pt: Optional[Tuple[int, int]]) -> bool:
        if pt is None:
            return False
        x, y = pt
        x1, y1, x2, y2 = self.rect
        return x1 <= x <= x2 and y1 <= y <= y2


@dataclass
class TrackedHand:
    """Smoothed per-hand state for reliable simultaneous 2-hand interaction."""

    hand_id: int
    palm_center: Tuple[float, float]
    palm_size: float
    index_tip: Tuple[int, int]
    thumb_tip: Tuple[int, int]
    finger_tips: List[Tuple[int, int]]
    pinch_active: bool = False
    was_pinching: bool = False
    pinch_pos: Optional[Tuple[int, int]] = None
    grabbed_string: int = -1
    grabbed_point: Optional[str] = None
    hover_btn_key: Optional[Tuple[str, Optional[int]]] = None
    hover_progress: float = 0.0
    panel_cooldown_until: float = 0.0
    lockout_until: float = 0.0
    last_seen: float = 0.0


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


def _ema_point(
    prev: Optional[Tuple[int, int]],
    curr: Tuple[int, int],
    alpha: float = 0.55,
) -> Tuple[int, int]:
    if prev is None:
        return curr
    return (
        int(round(prev[0] * (1.0 - alpha) + curr[0] * alpha)),
        int(round(prev[1] * (1.0 - alpha) + curr[1] * alpha)),
    )


class GestureGuitar:
    """Real-time webcam Air Guitar with full 2-hand gesture control."""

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
        panel_dwell_time: float = PANEL_DWELL_TIME,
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
        self.panel_dwell_time = max(0.2, float(panel_dwell_time))
        self.show_help = show_help
        self.panel_width = panel_width
        self.config_path = Path(config_path)
        self.model_path = model_path
        self.sounds_dir = sounds_dir

        # Start with a single default string; users pick other types from the right panel to draw.
        self.strings: List[GuitarString] = default_strings(
            width, height, num_strings=1, panel_width=self._effective_panel_width(width)
        )

        # Mouse / primary anchor-dragging state
        self.selected_string: int = -1
        self.dragging_point: Optional[str] = None
        self._drag_source: Optional[str] = None  # "pinch" | "mouse"

        # Draw Mode state (triggered by right-panel hover-dwell, pinch-tap, click, or keys 1-6)
        self.draw_string_type: Optional[int] = None
        self.drawing_p1: Optional[Tuple[int, int]] = None
        self.drawing_p2: Optional[Tuple[int, int]] = None
        self._draw_source: Optional[str] = None  # "two_hand" | "pinch" | "mouse"
        self._draw_hand_id: Optional[int] = None

        # Multi-hand tracking state (up to 2 hands with smoothing & hysteresis)
        self._tracked_hands: List[TrackedHand] = []
        self._next_hand_id: int = 1
        self._last_update_time: Optional[float] = None

        # Legacy single-pinch compatibility state & mouse tracking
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
    # Spacious 2-column right-side panel geometry & actions
    # ------------------------------------------------------------------
    def _effective_panel_width(self, frame_w: int) -> int:
        return min(self.panel_width, max(200, int(frame_w * 0.26)))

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
        """Build a spacious 2-column grid of large cards designed for hand-tracking selection."""
        pw = self._effective_panel_width(frame_w)
        px = frame_w - pw
        pad = 14 if pw >= 240 else 10
        gap_x = 14 if pw >= 240 else 10
        gap_y = 14 if frame_h >= 600 else 10

        inner_w = pw - 2 * pad
        col_w = (inner_w - gap_x) // 2

        header_h = 78 if frame_h >= 600 else 60
        footer_h = 64 if frame_h >= 600 else 48
        section_gap = 24 if frame_h >= 600 else 16
        avail_h = max(260, frame_h - header_h - footer_h - section_gap)

        # Allocate ~68% height to the 3 rows of string type cards, ~32% to the 2 rows of actions
        grid_h = int(avail_h * 0.68)
        card_h = max(48, min(106, (grid_h - 2 * gap_y) // 3))

        buttons: List[PanelButton] = []
        for i in range(len(BASE_FREQS)):
            row = i // 2
            col = i % 2
            x1 = px + pad + col * (col_w + gap_x)
            y1 = header_h + row * (card_h + gap_y)
            buttons.append(
                PanelButton(
                    action="type",
                    value=i,
                    label=STRING_NAMES[i],
                    sublabel=f"{BASE_FREQS[i]:.0f}Hz",
                    rect=(x1, y1, x1 + col_w, y1 + card_h),
                    color=STRING_COLORS[i],
                )
            )

        # Clear separation before utility buttons so fingertips don't accidentally hit CLEAR
        actions_top = header_h + 3 * card_h + 2 * gap_y + section_gap
        rem_h = max(92, frame_h - footer_h - actions_top)
        act_h = max(36, min(54, (rem_h - gap_y) // 2))

        # Row 1 of actions: UNDO | RESET (side by side, spacious)
        x_left = px + pad
        x_right = px + pad + col_w + gap_x
        buttons.append(
            PanelButton(
                action="undo",
                value=None,
                label="UNDO",
                sublabel="Last",
                rect=(x_left, actions_top, x_left + col_w, actions_top + act_h),
                color=(80, 180, 255),
            )
        )
        buttons.append(
            PanelButton(
                action="reset",
                value=None,
                label="RESET",
                sublabel="1 str",
                rect=(x_right, actions_top, x_right + col_w, actions_top + act_h),
                color=(110, 230, 165),
            )
        )

        # Row 2 of actions: CLEAR ALL (full width)
        clear_y = actions_top + act_h + gap_y
        buttons.append(
            PanelButton(
                action="clear",
                value=None,
                label="CLEAR ALL",
                sublabel="Empty canvas",
                rect=(x_left, clear_y, px + pw - pad, clear_y + act_h),
                color=(110, 115, 245),
            )
        )

        return buttons

    def _set_banner(self, message: str, now: float, duration: float = 2.6) -> None:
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
            self._set_banner("Play Mode", now, 1.6)
        else:
            self.draw_string_type = idx
            self._cancel_drawing()
            self._release_all_anchors()
            self._set_banner(
                f"Draw {STRING_NAMES[idx]}: 2-hand pinch stretch or 1-hand pinch-drag",
                now,
                3.2,
            )

    def _activate_panel_button(self, btn: PanelButton, now: float = 0.0) -> None:
        if btn.action == "type" and btn.value is not None:
            self.select_string_type(btn.value, now=now)
        elif btn.action == "undo":
            if self.strings:
                removed = self.strings.pop()
                self._release_all_anchors()
                self._set_banner(f"Removed {removed.note_name}", now, 1.8)
            else:
                self._set_banner("No strings to undo", now, 1.5)
        elif btn.action == "reset":
            self.reset_strings()
            self._set_banner("Reset to 1 default string", now, 2.0)
        elif btn.action == "clear":
            self.strings.clear()
            self._release_all_anchors()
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
    def _release_all_anchors(self) -> None:
        self.selected_string = -1
        self.dragging_point = None
        self._drag_source = None
        for hand in self._tracked_hands:
            hand.grabbed_string = -1
            hand.grabbed_point = None

    def reset_strings(self) -> None:
        self.strings = default_strings(
            self.frame_width,
            self.frame_height,
            num_strings=1,
            panel_width=self._effective_panel_width(self.frame_width),
        )
        self._release_all_anchors()
        self.draw_string_type = None
        self._cancel_drawing()

    def _cancel_drawing(self) -> None:
        self.drawing_p1 = None
        self.drawing_p2 = None
        self._draw_source = None
        self._draw_hand_id = None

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
        # Short grace lockout on all hands so a still-pinched second hand doesn't immediately grab a peg
        for hand in self._tracked_hands:
            hand.lockout_until = max(hand.lockout_until, now + 0.35)
        self._set_banner(f"Added {new_string.note_name} ({new_string.frequency:.0f}Hz)", now, 2.2)
        return new_string

    def _grabbed_anchors(self) -> Set[Tuple[int, str]]:
        anchors: Set[Tuple[int, str]] = set()
        if self.selected_string >= 0 and self.dragging_point is not None:
            anchors.add((self.selected_string, self.dragging_point))
        for hand in self._tracked_hands:
            if hand.grabbed_string >= 0 and hand.grabbed_point is not None:
                anchors.add((hand.grabbed_string, hand.grabbed_point))
        return anchors

    def _find_nearest_anchor(
        self,
        pos: Tuple[int, int],
        max_dist: float = 52.0,
        exclude: Optional[Set[Tuple[int, str]]] = None,
    ) -> Optional[Tuple[int, str]]:
        excluded = exclude or set()
        best_dist = max_dist
        best: Optional[Tuple[int, str]] = None
        for i, string in enumerate(self.strings):
            if not string.active:
                continue
            if (i, "p1") not in excluded:
                d1 = math.hypot(string.p1[0] - pos[0], string.p1[1] - pos[1])
                if d1 < best_dist:
                    best_dist = d1
                    best = (i, "p1")
            if (i, "p2") not in excluded:
                d2 = math.hypot(string.p2[0] - pos[0], string.p2[1] - pos[1])
                if d2 < best_dist:
                    best_dist = d2
                    best = (i, "p2")
        return best

    # ------------------------------------------------------------------
    # Multi-hand tracking, hover-dwell panel selection & 2-hand gestures
    # ------------------------------------------------------------------
    def _update_tracked_hands(
        self,
        hands_px: Sequence[Sequence[Tuple[int, int]]],
        now: float,
    ) -> List[TrackedHand]:
        """Match detected hands across frames, smooth cursors, and apply pinch hysteresis."""
        detections = []
        for pts in hands_px:
            if len(pts) < 21:
                continue
            wrist = pts[0]
            mid_mcp = pts[9]
            palm_center = ((wrist[0] + mid_mcp[0]) * 0.5, (wrist[1] + mid_mcp[1]) * 0.5)
            palm_size = max(45.0, math.hypot(mid_mcp[0] - wrist[0], mid_mcp[1] - wrist[1]))
            tips = [pts[i] for i in self.TIP_IDS]
            detections.append((palm_center, palm_size, tips[0], tips[1], tips))

        matched: List[TrackedHand] = []
        used_prev: Set[int] = set()

        for palm_center, palm_size, raw_thumb, raw_index, raw_tips in detections:
            best_prev: Optional[TrackedHand] = None
            best_dist = 240.0
            for prev in self._tracked_hands:
                if prev.hand_id in used_prev:
                    continue
                d = math.hypot(palm_center[0] - prev.palm_center[0], palm_center[1] - prev.palm_center[1])
                if d < best_dist:
                    best_dist = d
                    best_prev = prev

            if best_prev is not None:
                used_prev.add(best_prev.hand_id)
                hand = best_prev
                hand.was_pinching = hand.pinch_active
                hand.palm_center = palm_center
                hand.palm_size = palm_size
                hand.thumb_tip = _ema_point(hand.thumb_tip, raw_thumb, alpha=0.6)
                hand.index_tip = _ema_point(hand.index_tip, raw_index, alpha=0.55)
                hand.finger_tips = raw_tips
                hand.last_seen = now
            else:
                hand = TrackedHand(
                    hand_id=self._next_hand_id,
                    palm_center=palm_center,
                    palm_size=palm_size,
                    index_tip=raw_index,
                    thumb_tip=raw_thumb,
                    finger_tips=raw_tips,
                    last_seen=now,
                )
                self._next_hand_id += 1

            # Distance-invariant pinch detection with hysteresis (prevents flickering)
            enter_thresh = max(28.0, min(68.0, 0.40 * hand.palm_size))
            exit_thresh = max(40.0, min(88.0, 0.56 * hand.palm_size))
            raw_dist = math.hypot(raw_thumb[0] - raw_index[0], raw_thumb[1] - raw_index[1])
            thresh = exit_thresh if hand.was_pinching else enter_thresh
            if raw_dist < thresh:
                raw_mid = ((raw_thumb[0] + raw_index[0]) // 2, (raw_thumb[1] + raw_index[1]) // 2)
                hand.pinch_active = True
                hand.pinch_pos = _ema_point(hand.pinch_pos, raw_mid, alpha=0.55)
            else:
                hand.pinch_active = False
                hand.pinch_pos = None

            matched.append(hand)

        self._tracked_hands = matched
        return matched

    def _process_hands(
        self,
        hands_px: Sequence[Sequence[Tuple[int, int]]],
        now: float,
    ) -> List[int]:
        """Run full 2-hand gesture pipeline: panel dwell/tap, 2-hand draw, anchor tune, pluck."""
        dt = 0.033 if self._last_update_time is None else max(0.001, min(0.25, now - self._last_update_time))
        self._last_update_time = now

        hands = self._update_tracked_hands(hands_px, now)

        # 1) Right-side Panel Selection (either hand: index-tip hover-dwell OR instant pinch-tap)
        for hand in hands:
            if now < hand.panel_cooldown_until:
                hand.hover_progress = 0.0
                hand.hover_btn_key = None
                continue

            btn = self._find_panel_button(hand.index_tip)
            if btn is None and hand.pinch_pos is not None:
                btn = self._find_panel_button(hand.pinch_pos)

            if btn is not None:
                # Instant pinch-tap inside card
                if hand.pinch_active and not hand.was_pinching:
                    self._activate_panel_button(btn, now=now)
                    hand.hover_progress = 0.0
                    hand.hover_btn_key = None
                    hand.panel_cooldown_until = now + 0.85
                    hand.lockout_until = now + 0.35
                    continue

                # Smooth hover-dwell selection with index fingertip
                if hand.hover_btn_key == btn.key:
                    hand.hover_progress = min(1.0, hand.hover_progress + dt / self.panel_dwell_time)
                else:
                    hand.hover_btn_key = btn.key
                    hand.hover_progress = dt / self.panel_dwell_time

                if hand.hover_progress >= 1.0:
                    self._activate_panel_button(btn, now=now)
                    hand.hover_progress = 0.0
                    hand.hover_btn_key = None
                    hand.panel_cooldown_until = now + 0.90
            else:
                # Gentle decay so 1-2 frame jitter doesn't wipe out hover progress
                hand.hover_progress = max(0.0, hand.hover_progress - 2.5 * dt)
                if hand.hover_progress <= 0.0:
                    hand.hover_btn_key = None

        # 2) Draw Mode: 2-hand pinch stretch OR 1-hand pinch-drag
        if self.draw_string_type is not None and self._draw_source != "mouse":
            canvas_pinchers = [
                h
                for h in hands
                if h.pinch_active
                and h.pinch_pos is not None
                and not self._is_in_panel(h.pinch_pos)
                and now >= h.lockout_until
            ]

            if len(canvas_pinchers) >= 2:
                # Two-hand stretch: hand A sets p1, hand B sets p2 simultaneously!
                h0, h1 = canvas_pinchers[0], canvas_pinchers[1]
                self.drawing_p1 = self._clamp_to_canvas(h0.pinch_pos)  # type: ignore[arg-type]
                self.drawing_p2 = self._clamp_to_canvas(h1.pinch_pos)  # type: ignore[arg-type]
                self._draw_source = "two_hand"
                self._draw_hand_id = None
            elif self._draw_source == "two_hand":
                # Released one or both hands from 2-hand stretch -> commit new string!
                self._commit_drawn_string(now=now)
            elif len(canvas_pinchers) == 1:
                h = canvas_pinchers[0]
                clamped = self._clamp_to_canvas(h.pinch_pos)  # type: ignore[arg-type]
                if self._draw_source == "pinch" and self._draw_hand_id == h.hand_id and self.drawing_p1 is not None:
                    self.drawing_p2 = clamped
                elif self._draw_source is None and not h.was_pinching:
                    self.drawing_p1 = clamped
                    self.drawing_p2 = clamped
                    self._draw_source = "pinch"
                    self._draw_hand_id = h.hand_id
            elif self._draw_source == "pinch" and self.drawing_p1 is not None:
                # Released 1-hand pinch -> commit new string!
                self._commit_drawn_string(now=now)

        # 3) Play Mode: independent per-hand anchor dragging (2 hands can tune 2 pegs at once!)
        if self.draw_string_type is None:
            for hand in hands:
                if not hand.pinch_active or hand.pinch_pos is None or now < hand.lockout_until:
                    hand.grabbed_string = -1
                    hand.grabbed_point = None
                    continue

                if hand.grabbed_string >= 0 and hand.grabbed_point is not None:
                    if hand.grabbed_string < len(self.strings):
                        clamped = self._clamp_to_canvas(hand.pinch_pos)
                        string = self.strings[hand.grabbed_string]
                        if hand.grabbed_point == "p1":
                            string.p1 = np.array(clamped, dtype=float)
                        else:
                            string.p2 = np.array(clamped, dtype=float)
                    else:
                        hand.grabbed_string = -1
                        hand.grabbed_point = None
                    continue

                if self._is_in_panel(hand.pinch_pos):
                    continue

                already_held = self._grabbed_anchors()
                anchor = self._find_nearest_anchor(hand.pinch_pos, max_dist=52.0, exclude=already_held)
                if anchor is not None:
                    hand.grabbed_string, hand.grabbed_point = anchor

        # Keep legacy selected_string synced when not mouse-dragging
        if self._drag_source != "mouse":
            active_grab = next((h for h in hands if h.grabbed_string >= 0), None)
            if active_grab is not None:
                self.selected_string = active_grab.grabbed_string
                self.dragging_point = active_grab.grabbed_point
                self._drag_source = "pinch"
            else:
                self.selected_string = -1
                self.dragging_point = None
                self._drag_source = None

        # 4) Plucking: any FREE hand (not dragging a peg, not in panel) can pluck strings!
        #    So Hand 1 can tune/stretch a string while Hand 2 plucks it live!
        if self.drawing_p1 is not None:
            return []

        free_tips: List[Tuple[int, int]] = []
        for hand in hands:
            if hand.grabbed_string >= 0:
                continue
            if self._is_in_panel(hand.index_tip):
                continue
            free_tips.extend(hand.finger_tips)

        return self._check_plucks(free_tips, now, allow_while_anchor_grabbed=True)

    # ------------------------------------------------------------------
    # Mouse & legacy single-pinch helpers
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

            if self.draw_string_type is not None:
                clamped = self._clamp_to_canvas(pt)
                self.drawing_p1 = clamped
                self.drawing_p2 = clamped
                self._draw_source = "mouse"
                return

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
        """Single-pinch helper (kept for programmatic / unit-test compatibility)."""
        was_pinching = self._was_pinching
        self._was_pinching = pinch_pos is not None

        if pinch_pos is None:
            if self._draw_source == "pinch" and self.drawing_p1 is not None:
                self._commit_drawn_string(now=now)
            if self._drag_source in ("pinch", None):
                self.selected_string = -1
                self.dragging_point = None
                self._drag_source = None
            return

        if not was_pinching:
            btn = self._find_panel_button(pinch_pos)
            if btn is not None:
                self._activate_panel_button(btn, now=now)
                return

        if self._draw_source == "pinch" and self.drawing_p1 is not None:
            self.drawing_p2 = self._clamp_to_canvas(pinch_pos)
            return

        if self.draw_string_type is not None and not self._is_in_panel(pinch_pos):
            if not was_pinching and self._draw_source is None:
                clamped = self._clamp_to_canvas(pinch_pos)
                self.drawing_p1 = clamped
                self.drawing_p2 = clamped
                self._draw_source = "pinch"
            return

        if self._is_in_panel(pinch_pos) and self.selected_string < 0:
            return

        if self.selected_string >= 0 and self.dragging_point and self._drag_source in ("pinch", None):
            if self.selected_string < len(self.strings):
                clamped = self._clamp_to_canvas(pinch_pos)
                string = self.strings[self.selected_string]
                if self.dragging_point == "p1":
                    string.p1 = np.array(clamped, dtype=float)
                else:
                    string.p2 = np.array(clamped, dtype=float)
            return

        anchor = self._find_nearest_anchor(pinch_pos, max_dist=52.0)
        if anchor is not None:
            self.selected_string, self.dragging_point = anchor
            self._drag_source = "pinch"

    def _check_plucks(
        self,
        finger_tips: Sequence[Tuple[int, int]],
        now: float,
        *,
        allow_while_anchor_grabbed: bool = False,
    ) -> List[int]:
        """Trigger audio playback & realistic wave vibration when a fingertip plucks a string."""
        if self.drawing_p1 is not None:
            return []
        if not allow_while_anchor_grabbed and self.selected_string >= 0:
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
    # Rendering: realistic vibrating strings, 2-hand cursors, spacious right panel
    # ------------------------------------------------------------------
    def _draw_strings(self, frame, now: float) -> None:
        import cv2

        glow_layer = None
        has_vibration = False
        grabbed = self._grabbed_anchors()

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

                    # Pluck ripple at the exact contact point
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
                    if string.vibrating > 0.25:
                        cv2.polylines(frame, [poly_pos], False, (245, 250, 255), 1, cv2.LINE_AA)
                else:
                    cv2.line(frame, p1, p2, (35, 35, 35), thick + 4, cv2.LINE_AA)
                    cv2.line(frame, p1, p2, string.color, thick, cv2.LINE_AA)
            else:
                cv2.line(frame, p1, p2, (35, 35, 35), thick + 4, cv2.LINE_AA)
                cv2.line(frame, p1, p2, string.color, thick, cv2.LINE_AA)
                cv2.line(frame, p1, p2, (235, 235, 235), 1, cv2.LINE_AA)

            # Fixed anchor pegs at p1 and p2 (NEVER vibrate!)
            p1_col = (0, 255, 255) if (i, "p1") in grabbed else (220, 220, 225)
            p2_col = (0, 255, 255) if (i, "p2") in grabbed else (220, 220, 225)

            for pt_anchor, col in ((p1, p1_col), (p2, p2_col)):
                cv2.circle(frame, pt_anchor, 11, (25, 25, 30), -1, cv2.LINE_AA)
                cv2.circle(frame, pt_anchor, 8, col, -1, cv2.LINE_AA)
                cv2.circle(frame, pt_anchor, 3, string.color, -1, cv2.LINE_AA)

            mid = string.mid_point()
            label = f"{string.note_name} {string.frequency:.0f}Hz"
            lx, ly = int(mid[0]) + 14, int(mid[1])
            cv2.putText(frame, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.50, string.color, 1, cv2.LINE_AA)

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

        cv2.line(frame, p1, p2, (20, 20, 20), 7, cv2.LINE_AA)
        cv2.line(frame, p1, p2, color, 3, cv2.LINE_AA)
        cv2.circle(frame, p1, 12, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(frame, p2, 12, (0, 255, 255), 2, cv2.LINE_AA)

        mid = ((p1[0] + p2[0]) // 2 + 14, (p1[1] + p2[1]) // 2)
        if preview.length < MIN_DRAW_LEN:
            text = f"{preview.note_name} (stretch wider...)"
            txt_col = (180, 180, 255)
        else:
            prefix = "2-HAND " if self._draw_source == "two_hand" else "+ "
            text = f"{prefix}{preview.note_name} {preview.frequency:.0f}Hz"
            txt_col = color
        cv2.putText(frame, text, mid, cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, mid, cv2.FONT_HERSHEY_SIMPLEX, 0.58, txt_col, 1, cv2.LINE_AA)

    def _draw_hand_cursors(self, frame) -> None:
        """Render visual feedback for both hands: pinch rings + panel hover-dwell progress rings."""
        import cv2

        for hand in self._tracked_hands:
            # Pinch ring on canvas (both hands shown clearly)
            if hand.pinch_active and hand.pinch_pos is not None:
                ring_col = (0, 255, 255) if hand.grabbed_string >= 0 or self.draw_string_type is not None else (255, 220, 80)
                cv2.circle(frame, hand.pinch_pos, 16, (20, 20, 20), 4, cv2.LINE_AA)
                cv2.circle(frame, hand.pinch_pos, 16, ring_col, 2, cv2.LINE_AA)

            # Index fingertip pointer & radial dwell ring inside right-side panel
            if self._is_in_panel(hand.index_tip):
                pt = hand.index_tip
                cv2.circle(frame, pt, 10, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.circle(frame, pt, 4, (0, 235, 255), -1, cv2.LINE_AA)
                if hand.hover_progress > 0.02:
                    sweep = int(360 * min(1.0, hand.hover_progress))
                    cv2.ellipse(frame, pt, (20, 20), -90, 0, sweep, (0, 255, 190), 3, cv2.LINE_AA)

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
        cv2.rectangle(overlay, (px, 0), (w, h), (16, 20, 32), -1)
        cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, dst=frame)
        cv2.line(frame, (px, 0), (px, h), (75, 92, 128), 2)

        # Header & Mode status
        cv2.putText(
            frame,
            "STRING PANEL",
            (px + 14, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (240, 245, 255),
            2,
            cv2.LINE_AA,
        )
        if self.draw_string_type is not None:
            mode_txt = f"DRAW: {STRING_NAMES[self.draw_string_type]}"
            mode_col = STRING_COLORS[self.draw_string_type]
        else:
            mode_txt = "MODE: PLAY (2 HANDS)"
            mode_col = (100, 255, 180)
        cv2.putText(
            frame,
            mode_txt,
            (px + 14, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            mode_col,
            1,
            cv2.LINE_AA,
        )

        # Collect highest dwell progress per button across both hands
        dwell_by_key: Dict[Tuple[str, Optional[int]], float] = {}
        for hand in self._tracked_hands:
            if hand.hover_btn_key is not None and hand.hover_progress > 0.0:
                prev = dwell_by_key.get(hand.hover_btn_key, 0.0)
                dwell_by_key[hand.hover_btn_key] = max(prev, hand.hover_progress)

        for btn in self._panel_buttons:
            x1, y1, x2, y2 = btn.rect
            is_selected = btn.action == "type" and btn.value == self.draw_string_type
            dwell = dwell_by_key.get(btn.key, 0.0)
            is_hovered = dwell > 0.0 or any(btn.contains(p) for p in pointer_pts)

            if is_selected:
                bg_col = (46, 72, 104)
                border_col = btn.color
                border_w = 3
            elif is_hovered:
                bg_col = (42, 56, 82)
                border_col = (210, 230, 255)
                border_w = 2
            else:
                bg_col = (27, 33, 49)
                border_col = (60, 74, 102)
                border_w = 1

            cv2.rectangle(frame, (x1, y1), (x2, y2), bg_col, -1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), border_col, border_w)

            if btn.action == "type" and btn.value is not None:
                # Top color accent bar
                cv2.rectangle(frame, (x1, y1), (x2, y1 + 6), btn.color, -1)

                # Big readable note name + key number
                cv2.putText(
                    frame,
                    btn.label,
                    (x1 + 12, y1 + 36),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.74,
                    (248, 250, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    f"[{btn.value + 1}]",
                    (x2 - 34, y1 + 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (150, 170, 200),
                    1,
                    cv2.LINE_AA,
                )

                # Frequency label
                cv2.putText(
                    frame,
                    btn.sublabel,
                    (x1 + 12, y1 + 58),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    btn.color,
                    1,
                    cv2.LINE_AA,
                )

                # Visual string gauge bar
                gauge_y = y2 - 14
                cv2.line(
                    frame,
                    (x1 + 12, gauge_y),
                    (x2 - 12, gauge_y),
                    btn.color,
                    STRING_THICKNESS[btn.value],
                    cv2.LINE_AA,
                )
            else:
                # Left color accent bar for action buttons
                cv2.rectangle(frame, (x1, y1), (x1 + 6, y2), btn.color, -1)
                cy = (y1 + y2) // 2 + 5
                cv2.putText(
                    frame,
                    btn.label,
                    (x1 + 14, cy),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (242, 246, 255),
                    1,
                    cv2.LINE_AA,
                )

            # Animated dwell fill bar along bottom edge of card
            if dwell > 0.02:
                fill_x = x1 + int((x2 - x1) * min(1.0, dwell))
                cv2.rectangle(frame, (x1, y2 - 6), (fill_x, y2), (0, 255, 190), -1)

        # Footer gesture tips
        if self.draw_string_type is not None:
            hints = [
                "2-hand pinch: stretch",
                "1-hand pinch: drag",
                "Release to place string",
            ]
        else:
            hints = [
                "Point 0.6s: pick card",
                "Pinch peg: move/tune",
                "2 hands: tune + pluck!",
            ]
        fy = h - 46
        for line in hints:
            cv2.putText(frame, line, (px + 14, fy), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (170, 188, 214), 1, cv2.LINE_AA)
            fy += 15

    def _draw_help(self, frame) -> None:
        if not self.show_help:
            return
        import cv2

        lines = [
            "=== GESTURE GUITAR (2-HAND MODE) ===",
            "Point fingertip 0.6s (or pinch) on right panel -> pick string",
            "Draw string: 2-hand pinch stretch OR 1-hand pinch-drag",
            "Play: touch strings with fingertips (Hand 1 tunes, Hand 2 plucks!)",
            "1-6: Pick string  |  Z: Undo  |  C: Clear  |  R: Reset (1)",
            "S/L: Save / Load  |  H: Hide help  |  Q/ESC: Quit",
        ]
        y = 28
        for line in lines:
            cv2.putText(frame, line, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, line, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)
            y += 23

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
            cv2.putText(frame, self._status_banner, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, self._status_banner, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (80, 240, 255), 1, cv2.LINE_AA)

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

        print("Starting Gesture Guitar (2-Hand Mode)...")
        print("Point your index finger at a card in the right panel (0.65s) or pinch-tap to draw.")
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
                    if len(self.strings) == 1 and self.strings[0].last_pluck_time < 0:
                        self.strings = default_strings(
                            w, h, num_strings=1, panel_width=self._effective_panel_width(w)
                        )

                now = cv2.getTickCount() / cv2.getTickFrequency()
                hands_px = self.tracker.process(frame, timestamp_ms=int(now * 1000))
                self.tracker.draw_hands(frame, hands_px)

                self._process_hands(hands_px, now)

                self._draw_strings(frame, now)
                self._draw_new_string_preview(frame)

                pointer_pts: List[Tuple[int, int]] = [hand.index_tip for hand in self._tracked_hands]
                if self._mouse_pos is not None:
                    pointer_pts.append(self._mouse_pos)
                self._draw_right_panel(frame, pointer_pts)
                self._draw_hand_cursors(frame)
                self._draw_help(frame)

                curr = cv2.getTickCount()
                fps = 0.9 * fps + 0.1 * (cv2.getTickFrequency() / (curr - prev_time + 1e-6))
                prev_time = curr
                self._draw_status(frame, fps, len(hands_px), now)

                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break
                elif key == 27:
                    if self.draw_string_type is not None or self.drawing_p1 is not None:
                        self.select_string_type(None, now=now)
                    else:
                        break
                elif key == ord("h"):
                    self.show_help = not self.show_help
                elif key == ord("r"):
                    self.reset_strings()
                    self._set_banner("Reset to 1 default string", now, 2.0)
                elif key in (ord("z"), 8):
                    if self.strings:
                        removed = self.strings.pop()
                        self._release_all_anchors()
                        self._set_banner(f"Removed {removed.note_name}", now, 1.8)
                elif key == ord("c"):
                    self.strings.clear()
                    self._release_all_anchors()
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
