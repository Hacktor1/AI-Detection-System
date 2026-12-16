"""End-to-end inference over images, directories or video files."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .detector import Detection, Detector
from .thermal import ensure_bgr
from .viz import draw_detections

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}


@dataclass
class PipelineResult:
    """Outcome of one inference run."""

    source: str
    output: str
    frames_processed: int = 0
    frames_written: int = 0
    detections: int = 0
    detections_per_class: dict[str, int] = field(default_factory=dict)
    elapsed_s: float = 0.0
    avg_fps: float = 0.0
    avg_inference_ms: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_SUFFIXES


def _is_video(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_SUFFIXES


def _open_source(source: str):
    """Return ``(kind, handle)`` where kind is 'image', 'video', 'directory' or 'error'."""
    if str(source).isdigit():
        cap = cv2.VideoCapture(int(source))
        if not cap.isOpened():
            return "error", None
        return "video", cap

    path = Path(source).expanduser()
    if not path.exists():
        return "error", None
    if path.is_dir():
        return "directory", path
    if _is_image(path):
        return "image", path
    if _is_video(path):
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return "error", None
        return "video", cap
    return "error", None


def _frames(source: str, max_frames: int = 0):
    """Yield ``(index, bgr_frame)`` for an image, directory or video source."""
    kind, handle = _open_source(source)
    if kind == "error":
        raise FileNotFoundError(f"Cannot open source: {source}")

    if kind == "image":
        frame = cv2.imread(str(handle), cv2.IMREAD_COLOR)
        if frame is None:
            raise FileNotFoundError(f"Cannot read image: {handle}")
        yield 0, frame
        return

    if kind == "directory":
        files = sorted(p for p in handle.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        for idx, path in enumerate(files):
            if max_frames and idx >= max_frames:
                return
            frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            yield idx, frame
        return

    # video
    idx = 0
    while True:
        if max_frames and idx >= max_frames:
            return
        ok, frame = handle.read()
        if not ok:
            break
        yield idx, frame
        idx += 1


def _writer_for(output: Path, frame: np.ndarray, fps: float):
    output.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output), fourcc, fps if fps > 0 else 25.0,
                            (frame.shape[1], frame.shape[0]))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open video writer: {output}")
    return writer


def run_inference(
    source: str,
    model: str,
    output: str | Path | None = None,
    conf: float = 0.25,
    iou: float = 0.5,
    imgsz: int = 640,
    max_frames: int = 0,
    save_txt: bool = False,
    save_csv: bool = False,
    display: bool = False,
    classes: list[int] | None = None,
    device: str = "",
    footer: str | None = None,
) -> PipelineResult:
    """Run detection on ``source`` and optionally write annotated output.

    ``output`` may be a video file (``.mp4``/``.avi``) or an image file. When
    the source is a directory and an output directory is given, annotated
    images are written there. If ``output`` is empty, nothing is written.
    """
    output_path = Path(output).expanduser() if output else None
    detector = Detector(model, conf=conf, iou=iou, imgsz=imgsz,
                       classes=classes, device=device)

    result = PipelineResult(source=str(source), output=str(output_path) if output_path else "")
    writer = None
    txt_dir = None
    csv_rows: list[list[object]] = []
    per_class: dict[str, int] = {}
    inference_times: list[float] = []
    started = time.perf_counter()
    written_idx = 0

    try:
        for idx, frame in _frames(source, max_frames=max_frames):
            frame = ensure_bgr(frame)
            t0 = time.perf_counter()
            detections = detector.predict(frame)
            inference_times.append(time.perf_counter() - t0)

            result.frames_processed += 1
            result.detections += len(detections)
            for det in detections:
                per_class[det.label] = per_class.get(det.label, 0) + 1
                if save_txt:
                    txt_dir = txt_dir or _make_txt_dir(output_path, source)
                    label_path = txt_dir / f"{Path(_source_name(source)).stem}_{idx:06d}.txt"
                    label_path.parent.mkdir(parents=True, exist_ok=True)
                    label_path.write_text(
                        f"{det.class_id} {det.conf:.6f} "
                        f"{(det.x + det.w / 2) / frame.shape[1]:.6f} "
                        f"{(det.y + det.h / 2) / frame.shape[0]:.6f} "
                        f"{det.w / frame.shape[1]:.6f} {det.h / frame.shape[0]:.6f}\n",
                        encoding="utf-8",
                    )
                csv_rows.append([idx, det.class_id, det.label, f"{det.conf:.6f}",
                                det.x, det.y, det.w, det.h])

            if output_path is not None:
                vis = draw_detections(frame, detections, footer=footer)
                if output_path.suffix.lower() in VIDEO_SUFFIXES:
                    if writer is None:
                        fps = _video_fps(source)
                        writer = _writer_for(output_path, vis, fps)
                    writer.write(vis)
                    result.frames_written += 1
                elif output_path.suffix.lower() in IMAGE_SUFFIXES:
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(output_path), vis)
                    result.frames_written += 1
                    break
                elif output_path.is_dir() or output_path.suffix == "":
                    output_path.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(output_path / f"frame_{idx:06d}.jpg"), vis)
                    result.frames_written += 1

            if display:
                cv2.imshow("AI Detection — thermal", draw_detections(frame, detections, footer=footer))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if idx % 50 == 0:
                print(f"  frame {idx}: {len(detections)} detections", flush=True)
    except Exception as exc:  # noqa: BLE001 — report a usable error result
        result.error = f"{type(exc).__name__}: {exc}"
    finally:
        if writer is not None:
            writer.release()
        if save_csv:
            if output_path is None:
                csv_path = Path("detections.csv")
            elif output_path.is_dir() or output_path.suffix == "":
                csv_path = output_path / "detections.csv"
            else:
                csv_path = output_path.with_suffix(".detections.csv")
            _write_csv(csv_path, csv_rows)

    result.detections_per_class = per_class
    result.elapsed_s = round(time.perf_counter() - started, 3)
    if result.elapsed_s > 0:
        result.avg_fps = round(result.frames_processed / result.elapsed_s, 2)
    if inference_times:
        result.avg_inference_ms = round(float(np.mean(inference_times)) * 1000, 2)
    return result


def _source_name(source: str) -> str:
    path = Path(source)
    return path.name if path.exists() else str(source)


def _make_txt_dir(output: Path | None, source: str) -> Path:
    if output is not None:
        return output if output.is_dir() else output.parent / "labels"
    return Path("labels") / Path(source).stem


def _video_fps(source: str) -> float:
    kind, handle = _open_source(source)
    if kind != "video":
        return 25.0
    try:
        fps = float(handle.get(cv2.CAP_PROP_FPS) or 0)
    finally:
        if kind == "video" and hasattr(handle, "release"):
            handle.release()
    return fps if fps > 1 else 25.0


def _write_csv(path: Path, rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["frame", "class_id", "label", "confidence", "x", "y", "w", "h"])
        writer.writerows(rows)


def save_result_json(result: PipelineResult, path: str | Path) -> Path:
    """Write a :class:`PipelineResult` to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return path
