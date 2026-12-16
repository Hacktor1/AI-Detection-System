#!/usr/bin/env python3
"""Build deterministic train/val/test splits for the thermal datasets.

The original images, labels and metadata are never modified. This script only
writes text lists and derived person-only labels under ``data/datasets/``.

Rules
-----
* FLIR ADAS: the original train/val directories are kept; a deterministic test
  split (10 %) is carved out of the original train. The processed FLIR set has
  one unique FLIR_<number> per image and no sequence metadata, so the split is
  random with a fixed seed (see SPLITS.md for the limitation).
* Thermal Person Detector: the original test is kept. Validation is carved out
  of train, grouping video frames by their video id so no video spans splits.
  Exact duplicate images (same SHA-256) are removed from the split and recorded.
* Combined: concatenation of the two per-dataset splits, checked for duplicates.

Usage: python scripts/prepare/make_splits.py
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROCESSED = REPO / "data" / "datasets" / "processed"
SPLITS_DIR = REPO / "data" / "datasets" / "splits"
LISTS = SPLITS_DIR / "lists"
DERIVED = REPO / "data" / "datasets" / "derived" / "person_combined"

SEED = 42
TEST_FRACTION = 0.10
VAL_FRACTION = 0.10
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
FLIR_NAMES = {0: "person", 1: "car", 2: "bicycle", 3: "dog", 4: "other_vehicle"}
TPD_NAMES = {0: "person"}
COMBINED_NAMES = {0: "person", 1: "car", 2: "bicycle", 3: "dog", 4: "other_vehicle"}


def images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rel(path: Path, base: Path) -> str:
    return path.relative_to(base).as_posix()


def video_id(stem: str) -> str | None:
    match = re.search(r"video-(.*)-frame-\d+", stem)
    return match.group(1) if match else None


def write_list(path: Path, entries: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(entries) + ("\n" if entries else ""), encoding="utf-8")


def split_flir() -> tuple[list[Path], list[Path], list[Path]]:
    train_source = images(PROCESSED / "flir_adas" / "images" / "train")
    val = images(PROCESSED / "flir_adas" / "images" / "val")
    if not train_source or not val:
        raise SystemExit("FLIR ADAS: missing images/train or images/val")
    rng = random.Random(SEED)
    test_count = max(1, round(len(train_source) * TEST_FRACTION))
    test = sorted(rng.sample(train_source, test_count))
    test_names = {p.name for p in test}
    train = sorted(p for p in train_source if p.name not in test_names)
    return train, val, test


def split_tpd() -> tuple[list[Path], list[Path], list[Path], list[dict]]:
    train_source = images(PROCESSED / "thermal_person_detector" / "images" / "train")
    test = images(PROCESSED / "thermal_person_detector" / "images" / "test")
    if not train_source or not test:
        raise SystemExit("TPD: missing images/train or images/test")

    # Remove exact duplicate images, keeping the first (sorted) occurrence.
    seen: dict[str, Path] = {}
    unique: list[Path] = []
    removed: list[dict] = []
    for path in sorted(train_source):
        digest = sha256(path)
        if digest in seen:
            removed.append({"kept": seen[digest].name, "duplicate": path.name})
        else:
            seen[digest] = path
            unique.append(path)

    videos: dict[str, list[Path]] = defaultdict(list)
    numbered: list[Path] = []
    for path in unique:
        vid = video_id(path.stem)
        (videos[vid].append(path) if vid else numbered.append(path))

    rng = random.Random(SEED)
    video_ids = sorted(videos)
    rng.shuffle(video_ids)
    val_video_count = max(1, round(len(video_ids) * VAL_FRACTION))
    val = [path for vid in video_ids[:val_video_count] for path in videos[vid]]
    val_count_numbered = max(1, round(len(numbered) * VAL_FRACTION))
    val.extend(sorted(rng.sample(numbered, val_count_numbered)))

    val_names = {p.name for p in val}
    train = sorted(p for p in unique if p.name not in val_names)
    test_names = {p.name for p in test}
    overlap = val_names & test_names
    if overlap:
        raise SystemExit(f"TPD: validation/test overlap: {sorted(overlap)[:5]}")
    return train, sorted(val), sorted(test), removed


def split_combined(
    flir: dict[str, list[Path]],
    tpd: dict[str, list[Path]],
) -> dict[str, list[str]]:
    combined: dict[str, list[str]] = {}
    for split in ("train", "val", "test"):
        entries = [f"flir_adas/{rel(p, PROCESSED / 'flir_adas')}" for p in flir[split]]
        entries += [
            f"thermal_person_detector/{rel(p, PROCESSED / 'thermal_person_detector')}"
            for p in tpd[split]
        ]
        combined[split] = entries

    # No path may appear in two splits.
    seen_paths: dict[str, str] = {}
    for split, entries in combined.items():
        for entry in entries:
            if entry in seen_paths:
                raise SystemExit(f"Combined: {entry} in both {seen_paths[entry]} and {split}")
            seen_paths[entry] = split

    # No image content may appear in two splits (catches cross-dataset copies).
    hashes: dict[str, str] = {}
    for split, entries in combined.items():
        for entry in entries:
            digest = sha256(PROCESSED / entry)
            if digest in hashes and hashes[digest] != split:
                raise SystemExit(f"Combined: duplicate content {entry} also in {hashes[digest]}")
            hashes[digest] = split
    return combined


def write_canonical_yaml(
    target: Path,
    path_value: str,
    lists_prefix: str,
    names: dict[int, str],
    comment: str,
) -> Path:
    """Write a dataset YAML with repo-relative paths and 3-way split lists."""
    target.parent.mkdir(parents=True, exist_ok=True)
    body = [
        f"# {comment}",
        f"path: {path_value}",
        f"train: {lists_prefix}/train.txt",
        f"val: {lists_prefix}/val.txt",
        f"test: {lists_prefix}/test.txt",
        "",
        f"nc: {len(names)}",
        "names:",
    ]
    body += [f"  {key}: {value}" for key, value in names.items()]
    target.write_text("\n".join(body) + "\n", encoding="utf-8")
    return target


def build_person(combined: dict[str, list[str]], flir, tpd) -> dict:
    """Create a derived single-class (person) dataset with symlinks + filtered labels."""
    if DERIVED.exists():
        shutil.rmtree(DERIVED)
    for split in ("train", "val", "test"):
        (DERIVED / "images" / split).mkdir(parents=True, exist_ok=True)
        (DERIVED / "labels" / split).mkdir(parents=True, exist_ok=True)

    sources = {
        "flir_adas": (PROCESSED / "flir_adas", flir),
        "thermal_person_detector": (PROCESSED / "thermal_person_detector", tpd),
    }
    stats = {"images": 0, "boxes": 0, "person_boxes": 0, "dropped_non_person_boxes": 0, "empty_labels": 0}
    per_split = {split: {"images": 0, "person_boxes": 0} for split in ("train", "val", "test")}

    for dataset_name, (root, splits) in sources.items():
        for split in ("train", "val", "test"):
            for image in splits[split]:
                label = root / "labels" / split / f"{image.stem}.txt"
                lines = label.read_text(encoding="utf-8").splitlines() if label.is_file() else []
                person_lines = []
                for line in lines:
                    parts = line.split()
                    if not parts:
                        continue
                    if int(parts[0]) == 0:
                        person_lines.append(line)
                    else:
                        stats["dropped_non_person_boxes"] += 1
                link_name = f"{dataset_name}__{image.name}"
                link = DERIVED / "images" / split / link_name
                link.symlink_to(os.path.relpath(image, link.parent))
                out_label = DERIVED / "labels" / split / f"{dataset_name}__{image.stem}.txt"
                out_label.write_text("".join(line + "\n" for line in person_lines), encoding="utf-8")
                if not person_lines:
                    stats["empty_labels"] += 1
                stats["images"] += 1
                stats["boxes"] += len(lines)
                stats["person_boxes"] += len(person_lines)
                per_split[split]["images"] += 1
                per_split[split]["person_boxes"] += len(person_lines)

    # Verify: only class 0 may exist in the derived labels.
    leftovers = []
    for label in DERIVED.rglob("*.txt"):
        for line in label.read_text(encoding="utf-8").splitlines():
            if line and int(line.split()[0]) != 0:
                leftovers.append(str(label.relative_to(DERIVED)))
                break
    if leftovers:
        raise SystemExit(f"Person dataset: non-person classes found: {leftovers[:5]}")

    return {
        "root": str(DERIVED.relative_to(REPO)),
        "images": stats["images"],
        "boxes": stats["boxes"],
        "person_boxes": stats["person_boxes"],
        "dropped_non_person_boxes": stats["dropped_non_person_boxes"],
        "empty_labels": stats["empty_labels"],
        "per_split": per_split,
        "non_person_classes_leak": leftovers,
    }


def main() -> int:
    flir = split_flir()
    tpd = split_tpd()
    flir_splits = {"train": flir[0], "val": flir[1], "test": flir[2]}
    tpd_splits = {"train": tpd[0], "val": tpd[1], "test": tpd[2]}
    combined = split_combined(flir_splits, tpd_splits)

    # Lists for the individual datasets (paths relative to each dataset root).
    for name, splits, root in (
        ("flir_adas", flir_splits, PROCESSED / "flir_adas"),
        ("thermal_person_detector", tpd_splits, PROCESSED / "thermal_person_detector"),
    ):
        for split in ("train", "val", "test"):
            write_list(LISTS / name / f"{split}.txt", [rel(p, root) for p in splits[split]])

    # Combined lists (paths relative to data/datasets/processed).
    for split in ("train", "val", "test"):
        write_list(LISTS / "combined" / f"{split}.txt", combined[split])

    # Person-only derived dataset.
    person = build_person(combined, flir_splits, tpd_splits)
    for split in ("train", "val", "test"):
        entries = [
            f"images/{split}/{name}"
            for name in sorted(p.name for p in (DERIVED / "images" / split).iterdir())
        ]
        write_list(LISTS / "person_combined" / f"{split}.txt", entries)

    # Canonical configs: 3-way splits, repo-relative paths, originals untouched.
    write_canonical_yaml(
        PROCESSED / "flir_adas" / "dataset.yaml",
        "data/datasets/processed/flir_adas",
        "../../splits/lists/flir_adas",
        FLIR_NAMES,
        "FLIR ADAS thermal dataset - derived 3-way split (see SPLITS.md).",
    )
    write_canonical_yaml(
        PROCESSED / "thermal_person_detector" / "dataset.yaml",
        "data/datasets/processed/thermal_person_detector",
        "../../splits/lists/thermal_person_detector",
        TPD_NAMES,
        "Thermal Person Detector - derived 3-way split (see SPLITS.md).",
    )
    write_canonical_yaml(
        PROCESSED / "combined" / "dataset.yaml",
        "data/datasets/processed",
        "../splits/lists/combined",
        COMBINED_NAMES,
        "Thermal-only combined dataset (FLIR + TPD) - derived 3-way split.",
    )
    write_canonical_yaml(
        DERIVED / "dataset.yaml",
        "data/datasets/derived/person_combined",
        "../../splits/lists/person_combined",
        {0: "person"},
        "Unified single-class person dataset derived from FLIR + TPD.",
    )

    report = {
        "seed": SEED,
        "fractions": {"test": TEST_FRACTION, "val": VAL_FRACTION},
        "flir_adas": {"train": len(flir[0]), "val": len(flir[1]), "test": len(flir[2])},
        "thermal_person_detector": {
            "train": len(tpd[0]),
            "val": len(tpd[1]),
            "test": len(tpd[2]),
            "duplicates_removed_from_train": len(tpd[3]),
            "duplicates": tpd[3],
        },
        "combined": {split: len(items) for split, items in combined.items()},
        "person_combined": person,
        "notes": [
            "FLIR processed images have no sequence metadata (unique FLIR_<n> per image); "
            "the test split is a deterministic random carve-out of the original train.",
            "TPD validation groups video frames by video id; original test is kept as test.",
            "Original images, labels and metadata are not modified.",
        ],
    }
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    (SPLITS_DIR / "SPLIT_REPORT.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    print(json.dumps({k: report[k] for k in ("flir_adas", "combined", "person_combined")}, indent=2))
    print(f"\nLists: {LISTS}")
    print(f"Yamls: {SPLITS_DIR / '*.yaml'}")
    print(f"Report: {SPLITS_DIR / 'SPLIT_REPORT.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
