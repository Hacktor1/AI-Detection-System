"""Export PyTorch weights to ONNX.

Only ``.pt`` → ONNX export is kept; TensorRT conversion (Jetson-specific) was
removed in Phase 1. The exported model can be used with the standard
Ultralytics/ONNX runtime on any Linux machine.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path


def export_onnx(
    weights: str | Path,
    output: str | Path | None = None,
    *,
    half: bool = False,
    dynamic: bool = False,
    simplify: bool = True,
    opset: int = 17,
    imgsz: int = 640,
) -> Path:
    """Export a YOLO ``.pt`` model to ONNX and return the output path."""
    from ultralytics import YOLO

    weights = Path(weights).expanduser()
    if not weights.is_file():
        raise FileNotFoundError(f"Weights not found: {weights}")

    output = Path(output).expanduser() if output else weights.with_suffix("")
    output.mkdir(parents=True, exist_ok=True)

    # Export from a copy in a temp directory: Ultralytics writes the ONNX
    # next to the weights, which must not add files to the source tree.
    with tempfile.TemporaryDirectory(prefix="aidet_export_") as tmp:
        local_weights = Path(tmp) / f"{weights.stem}.pt"
        shutil.copy2(weights, local_weights)
        model = YOLO(str(local_weights))
        exported = Path(model.export(
            format="onnx",
            imgsz=imgsz,
            half=half,
            dynamic=dynamic,
            opset=opset,
            simplify=simplify,
        ))
        if not exported.is_file():
            raise RuntimeError(f"ONNX export did not produce a file: {exported}")
        destination = output / exported.name
        shutil.move(str(exported), destination)

    if destination.stat().st_size == 0:
        raise RuntimeError(f"Exported ONNX is empty: {destination}")
    return destination


def export_onnx_cli(
    weights: str,
    output: str | None = None,
    half: bool = False,
    dynamic: bool = False,
    simplify: bool = True,
    opset: int = 17,
    imgsz: int = 640,
) -> Path:
    """CLI wrapper returning the output path for :mod:`aidet.cli`."""
    return export_onnx(
        weights,
        output,
        half=half,
        dynamic=dynamic,
        simplify=simplify,
        opset=opset,
        imgsz=imgsz,
    )
