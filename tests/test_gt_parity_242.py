"""Regression tests for PHASE 2.4.2 ground-truth parity.

The old torchvision evaluation path read GT from the letterboxed dataset target
and clamped it back to image bounds with `_inverse_boxes`.  That changed boxes
for partially out-of-frame persons.  These tests lock in the corrected behavior:
GT is read from the original annotations and is not clipped.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from evaluate_model import _read_original_targets, _test_split_phase_allowed  # noqa: E402


def _write_person_label(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def test_read_original_targets_preserves_partially_out_of_bounds_boxes(tmp_path: Path):
    img_path = tmp_path / "img.jpg"
    Image.new("RGB", (100, 80), color=(0, 0, 0)).save(img_path)
    label_path = tmp_path / "img.txt"
    _write_person_label(label_path, "0 0.25 0.25 1.0 1.0\n")

    boxes, labels = _read_original_targets(label_path, img_path)

    assert boxes.shape == (1, 4)
    assert boxes[0].tolist() == pytest.approx([-25.0, -20.0, 75.0, 60.0], abs=1e-6)
    assert labels.tolist() == [1]


def test_read_original_targets_skips_non_person_classes(tmp_path: Path):
    img_path = tmp_path / "img.jpg"
    Image.new("RGB", (100, 80), color=(0, 0, 0)).save(img_path)
    label_path = tmp_path / "img.txt"
    _write_person_label(
        label_path,
        "1 0.5 0.5 0.2 0.2\n0 0.5 0.5 1.0 1.0\n",
    )

    boxes, labels = _read_original_targets(label_path, img_path)

    assert boxes.shape == (1, 4)
    assert boxes[0].tolist() == pytest.approx([0.0, 0.0, 100.0, 80.0], abs=1e-6)
    assert labels.tolist() == [1]


@pytest.mark.parametrize(
    ("phase", "expected"),
    [
        ("2.4.1", True),
        ("2.4.2", True),
        ("2.4", False),
        ("2.5", False),
    ],
)
def test_test_split_phase_guard(phase: str, expected: bool):
    assert _test_split_phase_allowed(phase) is expected