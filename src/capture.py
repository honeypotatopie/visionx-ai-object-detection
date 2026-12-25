"""OpenCV metadata shared by file, upload and local camera readers."""

import math
from typing import Any

import cv2


def capture_fps(capture: Any) -> float | None:
    """Read optional FPS without inventing a rate when a driver cannot report one."""
    try:
        value = capture.get(cv2.CAP_PROP_FPS)
    except Exception:
        # Some OpenCV backends raise when a property is unsupported.
        return None
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        return None
    return float(value) if math.isfinite(value) and value > 0 else None
