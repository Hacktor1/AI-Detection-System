"""Drawing utilities for annotated output."""

from __future__ import annotations

import cv2
import numpy as np

from .detector import Detection

_COLORS = {
    "person": (0, 255, 0),
    "car": (0, 165, 255),
    "bicycle": (255, 0, 255),
    "dog": (255, 0, 0),
    "other_vehicle": (0, 255, 255),
}
_DEFAULT_COLOR = (255, 255, 255)


def _color(label: str) -> tuple[int, int, int]:
    return _COLORS.get(label.lower(), _DEFAULT_COLOR)


def draw_detections(
    frame: np.ndarray,
    detections: list[Detection],
    *,
    show_conf: bool = True,
    footer: str | None = None,
) -> np.ndarray:
    """Return a copy of ``frame`` with bounding boxes and labels."""
    vis = frame.copy()
    height, width = vis.shape[:2]

    for det in detections:
        color = _color(det.label)
        x2 = min(max(det.x + det.w, 0), width)
        y2 = min(max(det.y + det.h, 0), height)
        x1 = max(min(det.x, width - 1), 0)
        y1 = max(min(det.y, height - 1), 0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

        text = f"{det.label} {det.conf:.2f}" if show_conf else det.label
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(y1 - th - 4, 0)
        cv2.rectangle(vis, (x1, ty), (x1 + tw + 4, y1), color, -1)
        cv2.putText(vis, text, (x1 + 2, ty + th - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 0), 1, cv2.LINE_AA)

    if footer:
        cv2.putText(vis, footer, (10, height - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return vis
