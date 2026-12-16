"""Dataset discovery, listing and validation.

Supports both YOLO directory layouts (``images/<split>`` + ``labels/<split>``)
and Ultralytics path-list datasets (``train.txt`` / ``val.txt`` with one image
path per line).

Validation checks that every label file matches an image, that every row has
five values, that class ids are in range and that boxes are normalised and
non-degenerate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import yaml

from .paths import COMBINED_DIR, PROCESSED_DIR


@dataclass
class DatasetInfo:
    """Verified description of a dataset."""

    name: str
    root: Path
    split_images: dict[str, int] = field(default_factory=dict)
    num_classes: int = 0
    class_names: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)

    @property
    def total_images(self) -> int:
        return sum(self.split_images.values())

    @property
    def ok(self) -> bool:
        return not self.issues and self.total_images > 0


def _read_text_list(path: Path) -> list[Path]:
    """Read a ``.txt`` file containing one image path per line."""
    if not path.is_file():
        return []
    return [Path(line.strip()) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _split_from_list(paths: Iterable[Path]) -> dict[str, int]:
    """Count images grouped by ``train``/``val``/``test`` based on a path list."""
    counts = {"train": 0, "val": 0, "test": 0}
    for p in paths:
        parts = p.parts
        if "train" in parts:
            counts["train"] += 1
        elif "val" in parts or "valid" in parts:
            counts["val"] += 1
        elif "test" in parts:
            counts["test"] += 1
    return counts


def _dir_split_counts(images_root: Path, labels_root: Path) -> tuple[dict[str, int], list[str]]:
    """Count image/label pairs per split in a standard YOLO directory layout."""
    counts: dict[str, int] = {}
    issues: list[str] = []
    if not images_root.is_dir():
        return counts, [f"Missing image directory: {images_root}"]
    for split_dir in sorted(images_root.iterdir()):
        if not split_dir.is_dir():
            continue
        split = split_dir.name
        images = {f.stem for f in split_dir.iterdir()
                  if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}}
        label_dir = labels_root / split
        labels = {f.stem for f in label_dir.glob("*.txt")} if label_dir.is_dir() else set()
        counts[split] = len(images)
        if not label_dir.is_dir():
            issues.append(f"{split}: missing label directory {label_dir}")
            continue
        missing = images - labels
        orphaned = labels - images
        if missing:
            issues.append(f"{split}: {len(missing)} images without labels")
        if orphaned:
            issues.append(f"{split}: {len(orphaned)} labels without images")
    return counts, issues


def _label_issues(labels: Iterable[Path], num_classes: int) -> list[str]:
    """Check YOLO label files (class x y w h, normalised)."""
    issues: list[str] = []
    for label in labels:
        try:
            lines = [ln for ln in label.read_text(encoding="utf-8").splitlines() if ln.strip()]
        except OSError as exc:
            issues.append(f"{label.name}: unreadable ({exc})")
            continue
        if not lines:
            issues.append(f"{label.name}: empty label file")
            continue
        for lineno, line in enumerate(lines, start=1):
            parts = line.split()
            if len(parts) != 5:
                issues.append(f"{label.name}:{lineno}: expected 5 values, got {len(parts)}")
                continue
            try:
                cls = int(float(parts[0]))
                x, y, w, h = (float(v) for v in parts[1:])
            except ValueError:
                issues.append(f"{label.name}:{lineno}: non-numeric values")
                continue
            if not 0 <= cls < num_classes:
                issues.append(f"{label.name}:{lineno}: class {cls} outside 0..{num_classes - 1}")
            if not all(0.0 <= v <= 1.0 for v in (x, y, w, h)):
                issues.append(f"{label.name}:{lineno}: coords outside 0..1")
            if w <= 0 or h <= 0:
                issues.append(f"{label.name}:{lineno}: empty box (w/h <= 0)")
    return issues


def _dataset_from_yolo_dir(name: str, root: Path) -> DatasetInfo:
    """Inspect a standard YOLO dataset directory."""
    images_root = root / "images"
    labels_root = root / "labels"
    cfg_path = root / "dataset.yaml"

    num_classes, names = 0, []
    if cfg_path.is_file():
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        num_classes = int(cfg.get("nc", 0) or 0)
        raw_names = cfg.get("names", [])
        if isinstance(raw_names, dict):
            names = [raw_names[i] for i in sorted(raw_names)]
        else:
            names = [str(n) for n in raw_names]
        if not num_classes and names:
            num_classes = len(names)

    counts, issues = _dir_split_counts(images_root, labels_root)
    total = sum(counts.values())

    # Validate a sample (or all) of the label files when the layout is known.
    label_files = sorted(labels_root.glob("*/*.txt")) if labels_root.is_dir() else []
    if label_files and num_classes:
        issues.extend(_label_issues(label_files, num_classes))

    if not cfg_path.is_file():
        issues.append(f"missing dataset.yaml in {root}")
    if total == 0:
        issues.append("no images found")

    return DatasetInfo(name=name, root=root, split_images=counts,
                      num_classes=num_classes, class_names=names, issues=issues)


def _dataset_from_pathlist(name: str, root: Path) -> DatasetInfo:
    """Inspect a dataset described by ``train.txt`` / ``val.txt`` path lists."""
    cfg_path = root / "dataset.yaml"
    if not cfg_path.is_file():
        return DatasetInfo(name=name, root=root, issues=["missing dataset.yaml"])

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    num_classes = int(cfg.get("nc", 0) or 0)
    raw_names = cfg.get("names", [])
    if isinstance(raw_names, dict):
        names = [raw_names[i] for i in sorted(raw_names)]
    else:
        names = [str(n) for n in raw_names]
    if not num_classes and names:
        num_classes = len(names)

    base = Path(cfg.get("path", root))
    train_list = base / cfg.get("train", "train.txt")
    val_list = base / cfg.get("val", "val.txt")
    train_paths = _read_text_list(train_list)
    val_paths = _read_text_list(val_list)

    issues: list[str] = []
    missing = [p for p in train_paths + val_paths if not p.is_file()]
    if missing:
        issues.append(f"{len(missing)} referenced images do not exist "
                      f"(first: {missing[0]})")

    counts = _split_from_list(train_paths + val_paths)
    if counts["train"] == 0 and counts["val"] == 0:
        issues.append("path lists are empty")

    # Label files for path-list datasets live inside the source datasets, not
    # next to the images, so label validation is delegated to them.
    return DatasetInfo(name=name, root=root, split_images=counts,
                      num_classes=num_classes, class_names=names, issues=issues)


def scan_dataset(name: str, root: Path | None = None) -> DatasetInfo:
    """Scan one dataset by name (looks in ``data/datasets/processed``)."""
    root = Path(root) if root else PROCESSED_DIR / name
    if not root.is_dir():
        return DatasetInfo(name=name, root=root, issues=[f"dataset directory not found: {root}"])

    has_lists = (root / "train.txt").is_file() or (root / "val.txt").is_file()
    if has_lists and (root / "images").is_dir() is False:
        return _dataset_from_pathlist(name, root)
    return _dataset_from_yolo_dir(name, root)


def list_datasets() -> list[DatasetInfo]:
    """Scan every dataset found under ``data/datasets/processed``."""
    if not PROCESSED_DIR.is_dir():
        return []
    return [scan_dataset(d.name, d) for d in sorted(PROCESSED_DIR.iterdir()) if d.is_dir()]


def combined_path_lists() -> tuple[list[Path], list[Path]]:
    """Return the ``(train, val)`` path lists of the combined dataset."""
    cfg = yaml.safe_load((COMBINED_DIR / "dataset.yaml").read_text(encoding="utf-8")) or {}
    base = Path(cfg.get("path", COMBINED_DIR.parent))
    train = base / cfg.get("train", "combined/train.txt")
    val = base / cfg.get("val", "combined/val.txt")
    return _read_text_list(train), _read_text_list(val)


def class_names_from_dataset(name: str = "combined") -> list[str]:
    """Return class names for a processed dataset."""
    info = scan_dataset(name)
    return info.class_names


def write_combined_lists(output_dir: Path, datasets: Sequence[tuple[str, Path]]) -> tuple[int, int]:
    """Rebuild combined train/val path lists from processed dataset folders.

    ``datasets`` is a sequence of ``(split, dataset_dir)`` pairs; files are
    appended in sorted order. Returns ``(train_count, val_count)``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    lines: dict[str, list[str]] = {"train": [], "val": []}
    for split, dataset_dir in datasets:
        images_dir = Path(dataset_dir) / "images" / split
        if not images_dir.is_dir():
            continue
        for img in sorted(images_dir.iterdir()):
            if img.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}:
                lines[split].append(str(img.resolve()))
    train_count = len(lines["train"])
    val_count = len(lines["val"])
    (output_dir / "train.txt").write_text("\n".join(lines["train"]) + "\n", encoding="utf-8")
    (output_dir / "val.txt").write_text("\n".join(lines["val"]) + "\n", encoding="utf-8")
    return train_count, val_count
