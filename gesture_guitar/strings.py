"""Virtual guitar string geometry, pitch mapping, and configuration I/O."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

MAX_STRINGS = 6
MIN_STRING_LEN = 80    # pixels — shorter string yields higher pitch
MAX_STRING_LEN = 600   # pixels — longer string yields lower pitch

# Standard guitar open-string frequencies (Hz): E2 A2 D3 G3 B3 E4
BASE_FREQS: List[float] = [82.41, 110.00, 146.83, 196.00, 246.94, 329.63]

# String display colors in BGR format
STRING_COLORS: List[Tuple[int, int, int]] = [
    (0, 200, 255),   # amber
    (0, 255, 180),   # mint green
    (255, 180, 0),   # sky blue
    (255, 100, 255), # pink
    (100, 255, 255), # yellow
    (180, 100, 255), # violet
]


class GuitarString:
    """Represents a single interactive virtual guitar string on screen."""

    def __init__(
        self,
        idx: int,
        p1: Sequence[float],
        p2: Sequence[float],
        active: bool = True,
    ) -> None:
        self.idx = idx
        self.p1 = np.array(p1, dtype=float)
        self.p2 = np.array(p2, dtype=float)
        self.active = active
        self.last_pluck_time = 0.0
        self.vibrating = 0.0
        self.color = STRING_COLORS[idx % len(STRING_COLORS)]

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

    def distance_to_point(self, pt: Sequence[float]) -> float:
        """Shortest Euclidean distance from a point to line segment p1-p2."""
        p = np.array(pt, dtype=float)
        v = self.p2 - self.p1
        w = p - self.p1
        c1 = float(np.dot(w, v))
        if c1 <= 0.0:
            return float(np.linalg.norm(p - self.p1))
        c2 = float(np.dot(v, v))
        if c2 <= c1:
            return float(np.linalg.norm(p - self.p2))
        b = c1 / c2
        pb = self.p1 + b * v
        return float(np.linalg.norm(p - pb))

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
    num_strings: int = MAX_STRINGS,
) -> List[GuitarString]:
    """Create evenly spaced vertical strings across the viewport."""
    if num_strings < 1:
        return []
    margin_x = min(180, width // 6)
    spacing = (width - 2 * margin_x) / max(1, num_strings - 1)
    top_y = min(120, height // 6)
    bot_y = max(top_y + MIN_STRING_LEN, height - 100)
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
