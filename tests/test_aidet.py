"""Tests for the Phase 1 AI Detection System base.

Run with:  python -m pytest -q
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from aidet.benchmark import benchmark_models
from aidet.config import model_config, pipeline_config
from aidet.datasets import scan_dataset, _label_issues
from aidet.detector import Detector
from aidet.pipeline import run_inference
from aidet.thermal import ensure_bgr, is_grayscale, to_8bit

REPO = Path(__file__).resolve().parents[1]
COMBINED = REPO / "data" / "datasets" / "processed" / "combined"
COMBINED_TEST = REPO / "data" / "datasets" / "processed" / "combined_test"
LLVIP = REPO / "data" / "datasets" / "processed" / "llvip"
YOLOV8N = REPO / "models" / "yolov8n.pt"


def _thermal_image(size: int = 320) -> np.ndarray:
    """Create a synthetic single-channel thermal-like image."""
    rng = np.random.default_rng(42)
    base = rng.normal(128, 40, (size, size))
    base = np.clip(base, 0, 255).astype(np.uint8)
    return cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)


def _write_video(path: Path, frames: int = 3) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (160, 160))
    assert writer.isOpened()
    for _ in range(frames):
        writer.write(_thermal_image(160))
    writer.release()
    return path


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def test_configs_load():
    mc = model_config()
    assert mc.imgsz > 0
    assert 0 < mc.conf <= 1
    pc = pipeline_config()
    assert pc.imgsz > 0


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

def test_combined_dataset_is_valid():
    info = scan_dataset("combined")
    assert info.ok, info.issues
    # 13,244 images are assigned to the canonical splits; 8 exact duplicates
    # from the source are intentionally not in any split.
    assert info.total_images == 13244
    assert info.split_images == {"train": 9494, "val": 1596, "test": 2154}


def test_person_combined_yaml_path_is_scanned():
    """--dataset must accept a dataset.yaml path, not only a processed name."""
    info = scan_dataset("data/datasets/derived/person_combined/dataset.yaml")
    assert info.total_images == 13244
    assert info.split_images == {"train": 9494, "val": 1596, "test": 2154}
    # Empty labels are legitimate FLIR/TPD background frames, not missing data.
    # The validator samples the first 500 label paths; the full set has 1,484.
    assert info.issues
    assert all("empty label file" in issue for issue in info.issues)
    assert len(info.issues) <= 500


def test_non_thermal_datasets_are_separated():
    """LLVIP and combined_test are visible-light data and stay outside processed/."""
    non_thermal = REPO / "data" / "datasets" / "non_thermal"
    assert (non_thermal / "llvip").is_dir()
    assert (non_thermal / "combined_test").is_dir()
    assert not (REPO / "data" / "datasets" / "processed" / "llvip").exists()

    llvip = scan_dataset("llvip", non_thermal / "llvip")
    assert llvip.total_images == 15486
    assert not llvip.ok  # documented 5 degenerate boxes

    combined_test = scan_dataset("combined_test", non_thermal / "combined_test")
    assert combined_test.total_images == 160


def test_flir_and_tpd_datasets_are_valid():
    for name in ("flir_adas", "thermal_person_detector"):
        info = scan_dataset(name)
        assert info.ok, info.issues
        assert info.total_images > 1000


def test_llvip_has_documented_degenerate_boxes():
    """LLVIP contains 5 zero-width boxes out of ~15.5k images (known issue)."""
    non_thermal = REPO / "data" / "datasets" / "non_thermal"
    info = scan_dataset("llvip", non_thermal / "llvip")
    assert not info.ok
    degenerate = [i for i in info.issues if "empty box" in i]
    assert len(degenerate) == 5
    assert info.total_images == 15486


def test_label_validation_catches_malformed_labels(tmp_path: Path):
    labels = tmp_path / "labels"
    labels.mkdir()
    (labels / "good.txt").write_text("0 0.5 0.5 0.2 0.3\n")
    (labels / "bad_count.txt").write_text("0 0.5 0.5 0.2\n")
    (labels / "bad_class.txt").write_text("7 0.5 0.5 0.2 0.3\n")
    (labels / "bad_coords.txt").write_text("0 1.5 0.5 0.2 0.3\n")
    (labels / "empty_box.txt").write_text("0 0.5 0.5 0 0.3\n")

    issues = _label_issues(sorted(labels.glob("*.txt")), num_classes=5)
    text = "\n".join(issues)
    assert "expected 5 values" in text
    assert "class 7 outside" in text
    assert "coords outside 0..1" in text
    assert "empty box" in text


# ---------------------------------------------------------------------------
# Thermal helpers
# ---------------------------------------------------------------------------

def test_thermal_helpers_normalize_inputs():
    gray = np.random.default_rng(0).integers(0, 256, (64, 64), dtype=np.uint8)
    bgr = ensure_bgr(gray)
    assert bgr.shape == (64, 64, 3)
    assert is_grayscale(bgr)

    color = np.random.default_rng(1).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    assert not is_grayscale(color)

    float_img = np.linspace(0, 1, 64 * 64, dtype=np.float32).reshape(64, 64)
    assert to_8bit(float_img).dtype == np.uint8
    assert to_8bit(float_img).max() <= 255


# ---------------------------------------------------------------------------
# Model loading and inference
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def detector():
    return Detector(YOLOV8N, conf=0.25, imgsz=320)


def test_detector_loads_and_returns_detections(detector):
    assert 0 in detector.names or len(detector.names) > 0
    dets = detector.predict(_thermal_image(320))
    assert isinstance(dets, list)
    for det in dets:
        assert det.conf >= 0.25
        assert det.w > 0 and det.h > 0
        assert det.label in detector.names.values()


def test_detector_rejects_unsupported_engine(tmp_path: Path):
    engine = tmp_path / "model.engine"
    engine.write_bytes(b"dummy")
    with pytest.raises(ValueError, match="Unsupported model format"):
        Detector(engine)


def test_detector_missing_model_raises():
    with pytest.raises(FileNotFoundError):
        Detector(REPO / "models" / "does_not_exist.pt")


def test_pipeline_on_image(tmp_path: Path):
    src = tmp_path / "thermal.png"
    cv2.imwrite(str(src), _thermal_image(320))
    result = run_inference(str(src), str(YOLOV8N), imgsz=320, max_frames=1)
    assert result.error is None, result.error
    assert result.frames_processed == 1


def test_pipeline_writes_video_and_csv(tmp_path: Path):
    src = _write_video(tmp_path / "input.mp4", frames=3)
    out = tmp_path / "out.mp4"
    result = run_inference(
        str(src), str(YOLOV8N), output=str(out), imgsz=320,
        max_frames=3, save_csv=True,
    )
    assert result.error is None, result.error
    assert result.frames_processed == 3
    assert result.frames_written == 3
    assert out.is_file() and out.stat().st_size > 0
    csv_path = out.with_suffix(".detections.csv")
    assert csv_path.is_file()
    lines = csv_path.read_text().strip().splitlines()
    assert lines[0].startswith("frame,class_id,label")


def test_pipeline_invalid_source_reports_error(tmp_path: Path):
    result = run_inference(str(tmp_path / "missing.mp4"), str(YOLOV8N))
    assert result.error is not None


# ---------------------------------------------------------------------------
# Benchmarking
# ---------------------------------------------------------------------------

def test_benchmark_synthetic_is_labeled_as_synthetic():
    summary = benchmark_models(
        [str(YOLOV8N)],
        source="ignored",
        frames=3,
        input_kind="synthetic",
        imgsz=320,
        warmup=1,
    )
    assert summary["input_kind"] == "synthetic"
    assert "synthetic" in summary["note"].lower()
    assert len(summary["results"]) == 1
    row = summary["results"][0]
    assert row["frames"] == 2  # 3 frames minus 1 warmup
    assert row["avg_inference_ms"] > 0


def test_benchmark_real_requires_source(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        benchmark_models([str(YOLOV8N)], source=str(tmp_path / "nope.mp4"),
                         frames=2, input_kind="real")


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def test_export_onnx_and_reload(tmp_path: Path):
    from aidet.export import export_onnx

    out = export_onnx(YOLOV8N, tmp_path, imgsz=160)
    assert out.is_file() and out.stat().st_size > 0
    detector = Detector(out, conf=0.5, imgsz=160)
    assert isinstance(detector.predict(_thermal_image(160)), list)


# ---------------------------------------------------------------------------
# CLI smoke tests
# ---------------------------------------------------------------------------

def test_cli_validate_combined():
    from aidet.cli import main

    assert main(["validate-data", "--dataset", "combined"]) == 0


def test_cli_predict_json(tmp_path: Path):
    from aidet.cli import main

    src = tmp_path / "thermal.png"
    cv2.imwrite(str(src), _thermal_image(320))
    out_json = tmp_path / "result.json"
    code = main([
        "predict", "--source", str(src), "--model", str(YOLOV8N),
        "--imgsz", "320", "--json", str(out_json),
    ])
    assert code == 0
    data = json.loads(out_json.read_text())
    assert data["frames_processed"] == 1
    assert "detections_per_class" in data
