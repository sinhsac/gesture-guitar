"""Virtual guitar string geometry, realistic standing-wave physics, and config I/O."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

MAX_STRINGS = 6
MIN_STRING_LEN = 80    # pixels — shorter string yields higher pitch
MAX_STRING_LEN = 600   # pixels — longer string yields lower pitch
MIN_DRAW_LEN = 40      # minimum drag distance (px) to create a new string
DEFAULT_PANEL_WIDTH = 276

# Standard guitar open-string metadata (6 string types: E2 A2 D3 G3 B3 E4)
BASE_FREQS: List[float] = [82.41, 110.00, 146.83, 196.00, 246.94, 329.63]
STRING_NAMES: List[str] = ["E2", "A2", "D3", "G3", "B3", "E4"]
STRING_THICKNESS: List[int] = [5, 4, 4, 3, 3, 2]

# String display colors in BGR format
STRING_COLORS: List[Tuple[int, int, int]] = [
    (0, 200, 255),   # E2 - amber
    (0, 255, 180),   # A2 - mint green
    (255, 180, 0),   # D3 - sky blue
    (255, 100, 255), # G3 - pink
    (100, 255, 255), # B3 - yellow
    (180, 100, 255), # E4 - violet
]


class GuitarString:
    """Represents a single interactive virtual guitar string with fixed anchors."""

    def __init__(
        self,
        idx: int,
        p1: Sequence[float],
        p2: Sequence[float],
        active: bool = True,
    ) -> None:
        self.idx = int(idx) % len(BASE_FREQS)
        self.p1 = np.array(p1, dtype=float)
        self.p2 = np.array(p2, dtype=float)
        self.active = active
        self.last_pluck_time: float = -10.0
        self.vibrating: float = 0.0
        self.pluck_t: float = 0.5
        self.pluck_dir: float = 1.0
        self.pluck_amplitude: float = 0.0
        self.color = STRING_COLORS[self.idx % len(STRING_COLORS)]

    @property
    def note_name(self) -> str:
        return STRING_NAMES[self.idx % len(STRING_NAMES)]

    @property
    def thickness(self) -> int:
        return STRING_THICKNESS[self.idx % len(STRING_THICKNESS)]

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.p2 - self.p1))

    @property
    def frequency(self) -> float:
        """Compute string pitch (Hz): longer string -> lower frequency."""
        length = max(MIN_STRING_LEN, min(MAX_STRING_LEN, self.length))
        # length == MIN -> 1.8x base frequency, length == MAX -> 0.55x base frequency
        ratio = 1.8 - 1.25 * ((length - MIN_STRING_LEN) / (MAX_STRING_LEN - MIN_STRING_LEN))
        base = BASE_FREQS[self.idx % len(BASE_FREQS)]
        return base * ratio

    def mid_point(self) -> np.ndarray:
        return (self.p1 + self.p2) / 2.0

    def project_point(self, pt: Sequence[float]) -> Tuple[float, float, float]:
        """Project a point onto segment p1-p2.

        Returns `(distance, t_clamped, signed_side)` where `t_clamped` is in `[0, 1]`
        and `signed_side` is `+1.0` or `-1.0` relative to the perpendicular normal.
        """
        p = np.array(pt, dtype=float)
        v = self.p2 - self.p1
        c2 = float(np.dot(v, v))
        if c2 <= 1e-9:
            return float(np.linalg.norm(p - self.p1)), 0.5, 1.0

        w = p - self.p1
        t_raw = float(np.dot(w, v)) / c2
        t_clamped = max(0.0, min(1.0, t_raw))
        closest = self.p1 + t_clamped * v
        diff = p - closest
        dist = float(np.linalg.norm(diff))

        # 2D cross product gives which side of the string normal the point lies on
        cross = float(v[0] * diff[1] - v[1] * diff[0])
        signed_side = 1.0 if cross >= 0.0 else -1.0
        return dist, t_clamped, signed_side

    def distance_to_point(self, pt: Sequence[float]) -> float:
        """Shortest Euclidean distance from a point to line segment p1-p2."""
        dist, _, _ = self.project_point(pt)
        return dist

    def trigger_pluck(
        self,
        now: float,
        pt: Optional[Sequence[float]] = None,
        strength: float = 1.0,
    ) -> None:
        """Excite a standing-wave vibration on the string while keeping anchors fixed."""
        self.last_pluck_time = float(now)
        self.vibrating = 1.0
        if pt is not None:
            _, t_pos, side = self.project_point(pt)
            self.pluck_t = max(0.08, min(0.92, t_pos))
            self.pluck_dir = side
        else:
            self.pluck_t = 0.5
            self.pluck_dir = 1.0

        # Thicker/longer bass strings have slightly wider visual excursion
        gauge_boost = 1.0 + 0.08 * (len(BASE_FREQS) - 1 - self.idx)
        base_amp = min(22.0, max(10.0, 0.042 * self.length))
        self.pluck_amplitude = base_amp * gauge_boost * max(0.55, min(1.25, float(strength)))

    def compute_wave_points(
        self,
        now: float,
        num_segments: int = 36,
        phase_sign: float = 1.0,
    ) -> np.ndarray:
        """Compute polyline coordinates of the vibrating string with strictly fixed endpoints.

        Endpoints `pts[0]` and `pts[-1]` are always pinned to `self.p1` and `self.p2`.
        """
        s = np.linspace(0.0, 1.0, num_segments + 1, dtype=float)
        base_pts = self.p1[None, :] + s[:, None] * (self.p2 - self.p1)[None, :]

        if self.vibrating <= 0.015:
            self.vibrating = 0.0
            return base_pts

        elapsed = max(0.0, float(now) - self.last_pluck_time)
        # Bass strings sustain slightly longer than treble strings
        decay_rate = 2.3 + 0.35 * self.idx
        env = math.exp(-decay_rate * elapsed)
        self.vibrating = env

        if env <= 0.015:
            self.vibrating = 0.0
            return base_pts

        vec = self.p2 - self.p1
        length = float(np.linalg.norm(vec))
        if length <= 1e-6:
            return base_pts

        # Unit normal perpendicular to the string (works at any orientation)
        normal = np.array([-vec[1] / length, vec[0] / length], dtype=float)

        # Visual angular frequency scaled from acoustic pitch
        omega = 30.0 + 0.14 * self.frequency

        # Superposition of 1st, 2nd (excited by off-center pluck), and 3rd standing modes
        # Every mode satisfies sin(k * pi * 0) = sin(k * pi * 1) = 0 -> anchors never move!
        mode1 = np.sin(np.pi * s) * math.cos(omega * elapsed)
        mode2 = (
            0.38
            * math.sin(2.0 * np.pi * self.pluck_t)
            * np.sin(2.0 * np.pi * s)
            * math.cos(2.0 * omega * elapsed)
        )
        mode3 = (
            0.16
            * math.exp(-1.6 * elapsed)
            * np.sin(3.0 * np.pi * s)
            * math.cos(3.0 * omega * elapsed)
        )

        # Slight envelope weighting toward the pluck site during the initial attack
        attack_bias = 1.0 + 0.35 * math.exp(-8.0 * elapsed) * np.exp(-((s - self.pluck_t) / 0.22) ** 2)
        displacement = phase_sign * self.pluck_dir * self.pluck_amplitude * env * attack_bias * (
            mode1 + mode2 + mode3
        )
        displacement[0] = 0.0
        displacement[-1] = 0.0

        pts = base_pts + displacement[:, None] * normal[None, :]
        pts[0] = self.p1
        pts[-1] = self.p2
        return pts

    def pluck_point(self) -> np.ndarray:
        """Exact coordinates along the rest line where the string was last plucked."""
        return self.p1 + self.pluck_t * (self.p2 - self.p1)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "idx": self.idx,
            "p1": self.p1.tolist(),
            "p2": self.p2.tolist(),
            "active": self.active,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GuitarString":
        return cls(
            idx=int(data["idx"]),
            p1=data["p1"],
            p2=data["p2"],
            active=bool(data.get("active", True)),
        )


# Backward-compatible alias
String = GuitarString


def default_strings(
    width: int = 1280,
    height: int = 720,
    num_strings: int = 1,
    panel_width: int = DEFAULT_PANEL_WIDTH,
) -> List[GuitarString]:
    """Create initial default string(s) inside the playable area (left of right panel).

    Defaults to a single centered `E2` string so the user can pick additional string
    types from the right panel and draw them freely.
    """
    if num_strings < 1:
        return []

    playable_w = max(240, width - max(0, panel_width))
    top_y = min(120, height // 6)
    bot_y = max(top_y + MIN_STRING_LEN, height - 100)

    if num_strings == 1:
        x = playable_w / 2.0
        return [GuitarString(0, (x, top_y), (x, bot_y), active=True)]

    margin_x = min(140, playable_w // 6)
    spacing = (playable_w - 2 * margin_x) / max(1, num_strings - 1)
    return [
        GuitarString(i, (margin_x + i * spacing, top_y), (margin_x + i * spacing, bot_y), active=True)
        for i in range(num_strings)
    ]


def save_strings_config(strings: Iterable[GuitarString], path: str | Path) -> Path:
    """Serialize string layout to a JSON file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = [s.to_dict() for s in strings]
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def load_strings_config(path: str | Path) -> List[GuitarString]:
    """Load string layout from a JSON file."""
    source = Path(path)
    data = json.loads(source.read_text(encoding="utf-8"))
    return [GuitarString.from_dict(item) for item in data]
