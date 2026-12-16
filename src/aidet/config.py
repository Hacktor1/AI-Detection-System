"""Configuration loading.

The project keeps all tunables in YAML files under ``configs/``. CLI flags
override the values from the config files, which in turn override defaults.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .paths import (
    CONFIGS_DIR,
    DEFAULT_MODEL_YAML,
    DEFAULT_PIPELINE_YAML,
    PROJECT_ROOT,
)


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and return it as a dictionary."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must contain a mapping at the top level")
    return data


@dataclass
class ModelConfig:
    """Inference settings for a detector."""

    weights: str = ""
    imgsz: int = 640
    conf: float = 0.25
    iou: float = 0.5
    device: str = ""
    classes: list[int] | None = None
    half: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "ModelConfig":
        data = data or {}
        classes = data.get("classes")
        if classes is not None:
            classes = [int(c) for c in classes]
        return cls(
            weights=str(data.get("weights", "")),
            imgsz=int(data.get("imgsz", 640)),
            conf=float(data.get("conf", 0.25)),
            iou=float(data.get("iou", 0.5)),
            device=str(data.get("device", "")),
            classes=classes,
            half=bool(data.get("half", False)),
        )

    def resolved(self, default_weights: str | Path | None = None) -> "ModelConfig":
        """Fill in an empty ``weights`` value (used by the CLI)."""
        if not self.weights and default_weights is not None:
            return ModelConfig(**{**self.__dict__, "weights": str(default_weights)})
        return self


@dataclass
class PipelineConfig:
    """End-to-end inference settings."""

    source: str = ""
    model: str = ""
    output: str = ""
    conf: float = 0.25
    iou: float = 0.5
    imgsz: int = 640
    max_frames: int = 0
    save_txt: bool = False
    save_csv: bool = False
    display: bool = False
    classes: list[int] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "PipelineConfig":
        data = data or {}
        classes = data.get("classes")
        if classes is not None:
            classes = [int(c) for c in classes]
        return cls(
            source=str(data.get("source", "")),
            model=str(data.get("model", "")),
            output=str(data.get("output", "")),
            conf=float(data.get("conf", 0.25)),
            iou=float(data.get("iou", 0.5)),
            imgsz=int(data.get("imgsz", 640)),
            max_frames=int(data.get("max_frames", 0)),
            save_txt=bool(data.get("save_txt", False)),
            save_csv=bool(data.get("save_csv", False)),
            display=bool(data.get("display", False)),
            classes=classes,
        )


def model_config(path: str | Path | None = None) -> ModelConfig:
    """Load ``model.yaml`` and return a :class:`ModelConfig`."""
    path = Path(path or DEFAULT_MODEL_YAML)
    raw = load_yaml(path)
    return ModelConfig.from_dict(raw.get("model", raw))


def pipeline_config(path: str | Path | None = None) -> PipelineConfig:
    """Load ``pipeline.yaml`` and return a :class:`PipelineConfig`."""
    path = Path(path or DEFAULT_PIPELINE_YAML)
    raw = load_yaml(path)
    return PipelineConfig.from_dict(raw.get("pipeline", raw))


def repo_path(value: str | Path) -> Path:
    """Resolve a config path relative to the repository root.

    Absolute paths and paths that already exist are returned unchanged.
    Relative paths are resolved against the project root so configs stay
    portable.
    """
    p = Path(value).expanduser()
    if p.is_absolute() or p.exists():
        return p
    return PROJECT_ROOT / p


def ensure_config_dirs() -> None:
    """Make sure the configuration directory exists."""
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
