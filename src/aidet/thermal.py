"""Thermal image handling.

The system's input is thermal (LWIR) imagery. Most thermal cameras deliver a
single-channel (grayscale) radiometric or pseudo-coloured image, so helpers
here make sure frames reach the detector as 3-channel 8-bit BGR without
silently treating RGB data as thermal input.
"""

from __future__ import annotations

import cv2
import numpy as np


def is_grayscale(image: np.ndarray, max_channel_diff: float = 2.0) -> bool:
    """Return True if ``image`` is essentially a single channel stored as 3."""
    if image.ndim == 2:
        return True
    if image.ndim != 3 or image.shape[2] != 3:
        return False
    diff = max(
        float(np.abs(image[..., 0].astype(np.int16) - image[..., 1].astype(np.int16)).mean()),
        float(np.abs(image[..., 1].astype(np.int16) - image[..., 2].astype(np.int16)).mean()),
    )
    return diff <= max_channel_diff


def ensure_bgr(image: np.ndarray) -> np.ndarray:
    """Return an 8-bit 3-channel BGR image.

    Grayscale input is replicated across channels (YOLO expects three
    channels); already-BGR input is returned as a contiguous array.
    """
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.shape[2] == 3:
        return np.ascontiguousarray(image)
    raise ValueError(f"Unsupported image shape: {image.shape}")


def to_8bit(image: np.ndarray) -> np.ndarray:
    """Normalise an integer/float image to 8-bit without clipping data.

    Float inputs are assumed to be in 0..1; other integer types are cast with
    saturation.
    """
    if image.dtype == np.uint8:
        return image
    if np.issubdtype(image.dtype, np.floating):
        frac = float(image.max()) > 1.5
        if frac:
            return np.clip(image, 0, 255).astype(np.uint8)
        return np.clip(image * 255.0, 0, 255).astype(np.uint8)
    info = np.iinfo(image.dtype)
    if info.max <= 255:
        return image.astype(np.uint8)
    return np.clip(image * (255.0 / info.max), 0, 255).astype(np.uint8)


def load_thermal_image(path: str) -> np.ndarray:
    """Load an image file and return it as 8-bit BGR.

    The function does not attempt to infer whether the source is thermal; it
    only normalises the format. Callers that require thermal input should
    check :func:`is_thermal_source` first.
    """
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return ensure_bgr(to_8bit(image))


def is_thermal_source(path: str, max_channel_diff: float = 2.0) -> bool:
    """Heuristically check whether an image looks like single-channel thermal.

    This is a heuristic for documentation/tests, not a guarantee: colourised
    thermal (ironbow) is correctly treated as non-grayscale, while a colour
    visible-light image can also be nearly grey. The authoritative signal is
    the dataset provenance documented in ``data/DATASETS.md``.
    """
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return False
    return is_grayscale(image, max_channel_diff=max_channel_diff)


def normalize_for_display(image: np.ndarray) -> np.ndarray:
    """Apply a simple contrast stretch so thermal details are visible in output."""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    gray = to_8bit(gray)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2BGR)
