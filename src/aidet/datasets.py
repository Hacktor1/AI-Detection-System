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
        # An empty YOLO label file is a valid background/negative image, not a
        # missing annotation. Keep the file; only malformed non-empty labels are
        # reported.
        if not lines:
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


REPO_ROOT = Path(__file__).resolve().parents[2]


def _base_for(root: Path, cfg: dict) -> Path:
    raw = Path(cfg.get("path", "."))
    if raw.is_absolute():
        return raw
    for candidate in (root / raw, REPO_ROOT / raw):
        if candidate.exists():
            return candidate
    return root


def _is_list_config(cfg: dict, root: Path) -> bool:
    """True when train/val/test are .txt path lists rather than image dirs."""
    base = _base_for(root, cfg)
    found_list = False
    for key in ("train", "val", "test"):
        value = cfg.get(key)
        if not value:
            continue
        target = base / value
        if target.is_file() and target.suffix == ".txt":
            found_list = True
        elif (base / "images" / value).is_dir():
            return False
    return found_list


def _label_path(image: Path) -> Path:
    parts = list(image.parts)
    for index in range(len(parts) - 1, -1, -1):
        if parts[index] == "images":
            parts[index] = "labels"
            return Path(*parts).with_suffix(".txt")
    return image.with_suffix(".txt")


def _resolve_entry(base: Path, entry: Path | str) -> Path:
    """Resolve a list entry, falling back to the repo root.

    Canonical split lists are repo-relative (``data/datasets/...``) so Ultralytics
    can resolve them from the repository root; older datasets use paths relative
    to the dataset root. Accept both forms.
    """
    path = Path(entry)
    if path.is_absolute():
        return path
    candidate = base / path
    if candidate.exists():
        return candidate
    repo_candidate = REPO_ROOT / path
    if repo_candidate.exists():
        return repo_candidate
    return candidate


def _dataset_from_pathlist(name: str, root: Path, cfg: dict | None = None) -> DatasetInfo:
    """Inspect a dataset described by ``train.txt`` / ``val.txt`` / ``test.txt`` lists."""
    cfg_path = root / "dataset.yaml"
    if cfg_path.is_file():
        cfg = cfg or (yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {})
    else:
        cfg = cfg or {}

    num_classes = int(cfg.get("nc", 0) or 0)
    raw_names = cfg.get("names", [])
    if isinstance(raw_names, dict):
        names = [raw_names[i] for i in sorted(raw_names)]
    else:
        names = [str(n) for n in raw_names]
    if not num_classes and names:
        num_classes = len(names)

    base = _base_for(root, cfg)
    entries: dict[str, list[Path]] = {}
    for key in ("train", "val", "test"):
        value = cfg.get(key)
        if value:
            list_path = base / value
            entries[key] = _read_text_list(list_path) if list_path.is_file() else []

    all_entries = [entry for values in entries.values() for entry in values]
    issues: list[str] = []
    resolved_entries = [_resolve_entry(base, entry) for entry in all_entries]
    missing = [entry for entry, image in zip(all_entries, resolved_entries) if not image.is_file()]
    if missing:
        issues.append(f"{len(missing)} referenced images do not exist (first: {missing[0]})")
    counts = {key: len(values) for key, values in entries.items()}
    if not any(counts.values()):
        issues.append("path lists are empty")

    missing_labels = []
    for entry, image in zip(all_entries, resolved_entries):
        if not _label_path(image).is_file():
            missing_labels.append(entry)
    if missing_labels:
        issues.append(f"{len(missing_labels)} images without labels (first: {missing_labels[0]})")

    # Content-check a sample of labels; every label's existence is checked above.
    if num_classes:
        sample = [_label_path(image) for image in resolved_entries[:500]]
        issues.extend(_label_issues(sample, num_classes))

    return DatasetInfo(name=name, root=root, split_images=counts,
                      num_classes=num_classes, class_names=names, issues=issues)


def scan_dataset(name: str, root: Path | None = None) -> DatasetInfo:
    """Scan one dataset by name or by dataset directory/YAML path.

    A bare name is looked up under ``data/datasets/processed``; an existing
    directory or ``dataset.yaml`` path is used directly (useful for derived
    datasets that live outside the processed tree).
    """
    explicit_cfg: Path | None = None
    if root is None:
        candidate = Path(name)
        if candidate.is_dir():
            root = candidate
        elif candidate.is_file() and candidate.suffix == ".yaml":
            root = candidate.parent
            explicit_cfg = candidate
        else:
            root = PROCESSED_DIR / name
    else:
        root = Path(root)
    if not root.is_dir():
        return DatasetInfo(name=name, root=root, issues=[f"dataset directory not found: {root}"])

    cfg_path = explicit_cfg or root / "dataset.yaml"
    if cfg_path.is_file():
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        if _is_list_config(cfg, root):
            return _dataset_from_pathlist(name, root, cfg)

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
    train_entries = _read_text_list(train)
    val_entries = _read_text_list(val)
    return ([_resolve_entry(base, entry) for entry in train_entries],
            [_resolve_entry(base, entry) for entry in val_entries])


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
