"""Model loading and inference.

The detector wraps Ultralytics YOLO and accepts PyTorch (``.pt``) and ONNX
(``.onnx``) weights. TensorRT/``.engine`` files and all other hardware-specific
backends were removed with the Jetson deployment code in Phase 1.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = {".pt", ".onnx"}


@dataclass
class Detection:
    """A single detection in pixel coordinates (top-left corner + size)."""

    x: int
    y: int
    w: int
    h: int
    conf: float
    class_id: int
    label: str

    @property
    def xyxy(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.x + self.w, self.y + self.h)


class Detector:
    """YOLO detector for thermal imagery.

    Parameters
    ----------
    model_path:
        Path to a ``.pt`` or ``.onnx`` model.
    conf, iou:
        Confidence and NMS thresholds.
    imgsz:
        Inference resolution (square).
    classes:
        Optional list of class ids to keep (e.g. ``[0]`` for persons only).
    device:
        Torch device string (``"cpu"``, ``"0"``). Empty means auto.
    """

    def __init__(
        self,
        model_path: str | Path,
        conf: float = 0.25,
        iou: float = 0.5,
        imgsz: int = 640,
        classes: list[int] | None = None,
        device: str = "",
        verbose: bool = False,
    ) -> None:
        self.model_path = Path(model_path).expanduser()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        if self.model_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported model format '{self.model_path.suffix}'. "
                f"Phase 1 supports {sorted(SUPPORTED_EXTENSIONS)} "
                f"(TensorRT/Jetson engines were removed)."
            )

        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.classes = classes
        self.device = device or os.environ.get("AIDET_DEVICE", "")
        self.verbose = verbose

        from ultralytics import YOLO  # imported lazily: heavy dependency

        self.model = YOLO(str(self.model_path))
        self._names = {int(k): str(v) for k, v in self.model.names.items()}

    @property
    def names(self) -> dict[int, str]:
        return self._names

    def _label(self, class_id: int) -> str:
        return self._names.get(class_id, f"class_{class_id}")

    def predict(self, frame: np.ndarray) -> list[Detection]:
        """Run inference on one BGR frame and return detections."""
        import numpy as np

        if frame is None:
            return []
        if frame.ndim == 2:
            frame = np.repeat(frame[:, :, None], 3, axis=2)

        results = self.model.predict(
            source=frame,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            classes=self.classes,
            device=self.device or None,
            verbose=self.verbose,
        )[0]

        detections: list[Detection] = []
        boxes = results.boxes
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), conf, cls in zip(xyxy, confs, clss):
            detections.append(
                Detection(
                    x=int(round(x1)),
                    y=int(round(y1)),
                    w=int(round(x2 - x1)),
                    h=int(round(y2 - y1)),
                    conf=float(conf),
                    class_id=int(cls),
                    label=self._label(int(cls)),
                )
            )
        return detections

    def count_parameters(self) -> int:
        """Return the number of trainable parameters."""
        try:
            return int(sum(p.numel() for p in self.model.model.parameters()))
        except Exception:
            return -1
