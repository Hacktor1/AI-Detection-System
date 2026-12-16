"""Training entry point (Ultralytics YOLO).

Reads the ``training`` section of ``configs/model.yaml`` and runs a training
job. No hardware-specific code: CUDA is used automatically when available,
otherwise training falls back to CPU (slow).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from .paths import RESULTS_DIR


@dataclass
class TrainingConfig:
    model: str = "yolov8n.pt"
    data: str = "data/datasets/processed/combined/dataset.yaml"
    epochs: int = 100
    imgsz: int = 640
    batch: int = 16
    patience: int = 20
    project: str = "runs"
    name: str = "thermal_v1"
    device: str = ""
    optimizer: str = "auto"
    seed: int = 0
    augmentation: dict[str, Any] | None = None

    TRAIN_KEYS = {
        "data", "epochs", "imgsz", "batch", "patience", "project", "name",
        "device", "optimizer", "seed",
    }

    def to_train_kwargs(self) -> dict[str, Any]:
        """Build keyword arguments for ``YOLO.train``.

        The augmentation block is merged last, but any key that is also a
        training argument raises ``ValueError`` instead of silently shadowing
        the explicit value (the previous implementation passed those twice and
        Python raised ``TypeError: got multiple values for keyword argument``).
        """
        kwargs = {k: getattr(self, k) for k in self.TRAIN_KEYS}
        kwargs["device"] = self.device or None
        augmentation = dict(self.augmentation or {})
        duplicates = sorted(set(augmentation) & set(kwargs))
        if duplicates:
            raise ValueError(
                "Duplicate training arguments: "
                + ", ".join(duplicates)
                + " - remove them from the `augmentation` section"
            )
        kwargs.update(augmentation)
        return kwargs


def load_training_config(path: str | Path | None = None) -> TrainingConfig:
    """Load ``configs/model.yaml`` and return its ``training`` section."""
    path = Path(path or "configs/model.yaml")
    if not path.is_file():
        raise FileNotFoundError(f"Training config not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    section = raw.get("training", raw)
    known = set(TrainingConfig.__dataclass_fields__)  # type: ignore[attr-defined]
    kwargs = {k: v for k, v in section.items() if k in known}
    aug = section.get("augmentation")
    if aug is not None:
        kwargs["augmentation"] = dict(aug)
    return TrainingConfig(**kwargs)


def train_model(cfg: TrainingConfig, *, project_root: Path | None = None) -> dict:
    """Run training and return a small summary dictionary."""
    from ultralytics import YOLO

    root = project_root or Path.cwd()
    data_path = (root / cfg.data).resolve() if not Path(cfg.data).is_absolute() else Path(cfg.data)
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset config not found: {data_path}")

    kwargs = cfg.to_train_kwargs()
    # Resolve paths at runtime so configs stay repo-relative and work from any CWD.
    kwargs["data"] = str(data_path)
    if not Path(cfg.project).is_absolute():
        kwargs["project"] = str((root / cfg.project).resolve())

    print(f"Training {cfg.model} for {cfg.epochs} epochs on {data_path}")
    started = time.perf_counter()
    # Dataset YAMLs use paths relative to the repo root; run Ultralytics there
    # so the config works from any working directory (and after a fresh clone).
    previous_cwd = Path.cwd()
    os.chdir(root)
    try:
        model = YOLO(cfg.model)
        model.train(**kwargs)
    finally:
        os.chdir(previous_cwd)
    elapsed = round(time.perf_counter() - started, 2)

    best = Path(kwargs["project"]) / cfg.name / "weights" / "best.pt"
    summary = {
        "model": cfg.model,
        "data": str(data_path),
        "epochs": cfg.epochs,
        "best_weights": str(best) if best.exists() else None,
        "elapsed_s": elapsed,
        "finished": best.exists(),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"train_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done in {elapsed}s. Best weights: {summary['best_weights']}")
    print(f"Summary: {out}")
    return summary


def train_from_config(path: str | Path | None = None, **overrides: Any) -> dict:
    """Load the training config, apply CLI overrides and run training."""
    cfg = load_training_config(path)
    for key, value in overrides.items():
        if value is not None and hasattr(cfg, key):
            setattr(cfg, key, value)
    return train_model(cfg)
