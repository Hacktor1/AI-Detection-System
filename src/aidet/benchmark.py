"""Inference speed benchmarking.

Measures latency/FPS of one or more YOLO models on a fixed set of frames.
This is a *speed* measurement only — it says nothing about detection
accuracy. Frames can come from a real video file (``--input real``) or be
generated synthetically (``--input synthetic``); the result JSON records which
one was used so synthetic numbers are never presented as thermal accuracy.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .detector import Detector
from .paths import RESULTS_DIR
from .pipeline import IMAGE_SUFFIXES, VIDEO_SUFFIXES, _open_source


@dataclass
class BenchmarkRow:
    model: str
    backend: str
    frames: int
    avg_inference_ms: float
    fps: float
    detections: int
    load_s: float


def _read_frames(source: str, max_frames: int) -> list[np.ndarray]:
    kind, handle = _open_source(source)
    if kind == "error":
        raise FileNotFoundError(f"Cannot open benchmark source: {source}")

    if kind == "directory":
        files = sorted(p for p in handle.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        frames = []
        for path in files[:max_frames]:
            import cv2

            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is not None:
                frames.append(img)
        return frames

    if kind == "image":
        import cv2

        img = cv2.imread(str(handle), cv2.IMREAD_COLOR)
        return [img] if img is not None else []

    # video or camera
    import cv2

    frames = []
    idx = 0
    while len(frames) < max_frames:
        ok, frame = handle.read()
        if not ok:
            break
        frames.append(frame)
        idx += 1
    if hasattr(handle, "release"):
        handle.release()
    return frames


def _synthetic_frames(count: int, size: int = 640) -> list[np.ndarray]:
    rng = random.Random(0)
    return [
        np.random.default_rng(i).integers(0, 256, (size, size, 3), dtype=np.uint8)
        for i in range(count)
    ]


def benchmark_one(
    model_path: str,
    frames: Sequence[np.ndarray],
    *,
    conf: float = 0.25,
    iou: float = 0.5,
    imgsz: int = 640,
    warmup: int = 2,
) -> BenchmarkRow:
    """Benchmark one model on the supplied frames."""
    import numpy as np

    started = time.perf_counter()
    detector = Detector(model_path, conf=conf, iou=iou, imgsz=imgsz)
    load_s = time.perf_counter() - started

    times: list[float] = []
    total_detections = 0
    for idx, frame in enumerate(list(frames)[: warmup + len(frames)]):
        if idx < warmup:
            detector.predict(frame)
            continue
        t0 = time.perf_counter()
        detections = detector.predict(frame)
        times.append(time.perf_counter() - t0)
        total_detections += len(detections)

    measured = times
    avg_ms = float(np.mean(measured) * 1000) if measured else 0.0
    fps = len(measured) / (sum(measured) if measured else 1e-9)
    return BenchmarkRow(
        model=model_path,
        backend="PyTorch/ONNX (Ultralytics)",
        frames=len(measured),
        avg_inference_ms=round(avg_ms, 2),
        fps=round(float(fps), 2),
        detections=total_detections,
        load_s=round(load_s, 3),
    )


def benchmark_models(
    models: Iterable[str],
    source: str,
    *,
    frames: int = 30,
    input_kind: str = "real",
    imgsz: int = 640,
    conf: float = 0.25,
    iou: float = 0.5,
    warmup: int = 2,
) -> dict:
    """Benchmark several models and return a JSON-serialisable summary."""
    models = list(models)
    if input_kind not in {"real", "synthetic"}:
        raise ValueError("input_kind must be 'real' or 'synthetic'")

    if input_kind == "real":
        frame_list = _read_frames(source, frames)
        if not frame_list:
            raise FileNotFoundError(f"No frames read from {source}")
        used_source = source
    else:
        frame_list = _synthetic_frames(frames)
        used_source = "<synthetic>"

    rows = [
        benchmark_one(
            m,
            frame_list,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            warmup=warmup,
        )
        for m in models
    ]

    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "input_kind": input_kind,
        "source": used_source,
        "frames": len(frame_list),
        "imgsz": imgsz,
        "conf": conf,
        "iou": iou,
        "note": (
            "Speed measurement on real thermal frames. Does not measure accuracy."
            if input_kind == "real"
            else "Speed measurement on synthetic random frames. No accuracy claim."
        ),
        "results": [asdict(r) for r in rows],
    }


def save_benchmark(summary: dict, out_dir: str | Path | None = None) -> Path:
    """Write a benchmark summary JSON and return its path."""
    out_dir = Path(out_dir or RESULTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"benchmark_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return path
