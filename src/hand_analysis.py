"""
Hand landmark analysis: distances, per-finger up/down, gestures, pinch with hysteresis.
Expects MediaPipe Hand Landmarker normalized landmarks (21 points) and optional handedness.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple, Optional, Sequence, Tuple

# Order: thumb, index, middle, ring, pinky
FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")

# Tip / PIP / IP joint indices (MediaPipe hand model)
_THUMB_TIP, _THUMB_IP = 4, 3
_WRIST = 0
_MIDDLE_MCP = 9

# Tip farther from wrist than PIP by this fraction of hand scale → finger "up" (tune 0.025–0.06)
FINGER_EXTEND_SCALE_FRAC = 0.03

# Pinch: thumb tip–index tip distance / hand scale (on < off for hysteresis; tune with HUD ratio)
PINCH_RATIO_ON = 0.12
PINCH_RATIO_OFF = 0.17


def distance_xy(
    a: Any, b: Any, *, use_z: bool = False
) -> float:
    """Euclidean distance between two landmarks with .x, .y [, .z]."""
    dx = a.x - b.x
    dy = a.y - b.y
    if use_z:
        dz = getattr(a, "z", 0.0) - getattr(b, "z", 0.0)
        return math.sqrt(dx * dx + dy * dy + dz * dz)
    return math.hypot(dx, dy)


def hand_scale(landmarks: Sequence[Any]) -> float:
    """Reference size: wrist to middle MCP (normalized space)."""
    return max(distance_xy(landmarks[_WRIST], landmarks[_MIDDLE_MCP]), 1e-6)


def _normalize_hand_name(name: str) -> str:
    low = name.lower()
    if low == "left":
        return "Left"
    if low == "right":
        return "Right"
    return name


def _hand_label(handedness: Any) -> Optional[str]:
    """
    Normalize handedness to 'Left' | 'Right' | None.
    Accepts str, MediaPipe Category (category_name on object), .categories containers,
    or a list/tuple of Category (Tasks API: result.handedness[i] is [top_category, ...]).
    """
    if handedness is None:
        return None
    if isinstance(handedness, str):
        s = handedness.strip()
        if not s:
            return None
        return _normalize_hand_name(s)

    # Single Category: attributes live on the object, not under .categories
    for attr in ("category_name", "display_name"):
        raw = getattr(handedness, attr, None)
        if isinstance(raw, str) and raw.strip():
            return _normalize_hand_name(raw.strip())

    cats = getattr(handedness, "categories", None)
    if cats:
        name = getattr(cats[0], "category_name", None) or getattr(cats[0], "display_name", None)
        if isinstance(name, str) and name:
            return _normalize_hand_name(name)

    if isinstance(handedness, (list, tuple)) and handedness:
        return _hand_label(handedness[0])
    return None


def _thumb_extended(
    landmarks: Sequence[Any],
    handedness: Any,
    *,
    mirror_horizontal: bool = False,
) -> bool:
    tip, ip = landmarks[_THUMB_TIP], landmarks[_THUMB_IP]
    label = _hand_label(handedness)
    if mirror_horizontal and label in ("Left", "Right"):
        label = "Right" if label == "Left" else "Left"

    # Compare tip vs IP in x; side depends on labeled hand (after mirror swap if needed).
    if label == "Right":
        return tip.x > ip.x
    if label == "Left":
        return tip.x < ip.x

    # No handedness: distance heuristic vs index MCP (weaker)
    scale = hand_scale(landmarks)
    idx_mcp = landmarks[5]
    return distance_xy(tip, idx_mcp) > distance_xy(ip, idx_mcp) + FINGER_EXTEND_SCALE_FRAC * scale


def _finger_extended_from_wrist(
    landmarks: Sequence[Any], tip_idx: int, pip_idx: int, scale: float
) -> bool:
    wrist = landmarks[_WRIST]
    tip, pip = landmarks[tip_idx], landmarks[pip_idx]
    d_tip = distance_xy(wrist, tip)
    d_pip = distance_xy(wrist, pip)
    margin = FINGER_EXTEND_SCALE_FRAC * scale
    return d_tip > d_pip + margin


def handedness_display(handedness: Any) -> str:
    """Short label for HUD: 'Left', 'Right', or '?'."""
    label = _hand_label(handedness)
    return label if label else "?"


def finger_states(
    landmarks: Sequence[Any],
    handedness: Any = None,
    *,
    mirror_horizontal: bool = False,
) -> Tuple[bool, bool, bool, bool, bool]:
    """
    Return (thumb, index, middle, ring, pinky) extended flags.
    `handedness`: optional 'Left'/'Right' str, or Tasks API classification object.
    Set mirror_horizontal=True when the video frame is flipped with cv2.flip(..., 1).
    """
    scale = hand_scale(landmarks)
    thumb = _thumb_extended(landmarks, handedness, mirror_horizontal=mirror_horizontal)
    index = _finger_extended_from_wrist(landmarks, 8, 6, scale)
    middle = _finger_extended_from_wrist(landmarks, 12, 10, scale)
    ring = _finger_extended_from_wrist(landmarks, 16, 14, scale)
    pinky = _finger_extended_from_wrist(landmarks, 20, 18, scale)
    return (thumb, index, middle, ring, pinky)


def gesture_from_fingers(
    fingers: Sequence[bool],
) -> Optional[str]:
    """
    Rule-based gesture from 5 booleans (thumb..pinky). First match wins.
    Returns None if no known gesture.
    """
    if len(fingers) != 5:
        return None
    t, i, m, r, p = fingers

    if not (t or i or m or r or p):
        return "Fist"
    if t and i and m and r and p:
        return "Open"
    if (not t) and i and m and (not r) and (not p):
        return "Peace"
    if (not t) and i and (not m) and (not r) and p:
        return "Rock"

    return None


# Non-thumb fingertips for thumb–finger pinch (MediaPipe indices)
_PINCH_TIP_PAIRS: Tuple[Tuple[int, str], ...] = (
    (8, "index"),
    (12, "middle"),
    (16, "ring"),
    (20, "pinky"),
)


class ThumbPinchInfo(NamedTuple):
    """Smallest normalized thumb-tip to fingertip distance and which finger achieved it."""

    min_ratio: float
    closest_tip_index: int
    finger_name: str


def thumb_pinch_info(landmarks: Sequence[Any]) -> ThumbPinchInfo:
    """
    Normalized distances from thumb tip to each of index/middle/ring/pinky tips.
    Returns the minimum ratio (smaller = closer), that fingertip index, and its name.
    """
    scale = hand_scale(landmarks)
    thumb = landmarks[_THUMB_TIP]
    best_ratio = float("inf")
    best_idx = _PINCH_TIP_PAIRS[0][0]
    best_name = _PINCH_TIP_PAIRS[0][1]
    for tip_idx, name in _PINCH_TIP_PAIRS:
        r = distance_xy(thumb, landmarks[tip_idx]) / scale
        if r < best_ratio:
            best_ratio = r
            best_idx = tip_idx
            best_name = name
    return ThumbPinchInfo(best_ratio, best_idx, best_name)


def pinch_ratio(landmarks: Sequence[Any]) -> float:
    """Minimum normalized thumb-to-fingertip ratio (any of index..pinky)."""
    return thumb_pinch_info(landmarks).min_ratio


class PinchHysteresis:
    """Stable pinch on/off using ratio thresholds."""

    __slots__ = ("_active", "on_threshold", "off_threshold")

    def __init__(
        self,
        on_threshold: float = PINCH_RATIO_ON,
        off_threshold: float = PINCH_RATIO_OFF,
    ) -> None:
        if off_threshold <= on_threshold:
            raise ValueError("off_threshold must be greater than on_threshold")
        self.on_threshold = on_threshold
        self.off_threshold = off_threshold
        self._active = False

    @property
    def active(self) -> bool:
        return self._active

    def update(self, ratio: float) -> bool:
        """Update internal state from current pinch ratio; return whether pinch is active."""
        if not self._active:
            if ratio < self.on_threshold:
                self._active = True
        else:
            if ratio > self.off_threshold:
                self._active = False
        return self._active

    def reset(self) -> None:
        self._active = False
