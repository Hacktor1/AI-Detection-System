#!/usr/bin/env python3
"""Build deterministic train/val/test splits for the thermal datasets.

The original images, labels and metadata are never modified. This script only
writes text lists and derived person-only labels under ``data/datasets/``.

Rules
-----
* FLIR ADAS: frames are grouped by consecutive FLIR_<n> ids (899 groups) and
  whole groups are assigned deterministically to the canonical counts
  3,716/1,013/413, so no contiguous frame run spans splits. FLIR ids are frame
  indices, not original sequence ids; gaps can separate frames from one
  sequence, so this is a temporal-adjacency proxy (see SPLITS.md).
* Thermal Person Detector: the original test is kept. Validation is carved out
  of train, grouping video frames by their video id so no video spans splits.
  Exact duplicate images (same SHA-256) are removed from the split and recorded.
* Combined: concatenation of the two per-dataset splits, checked for duplicates.
* person_combined/combined: rebuilt by ``scripts/prepare/make_person_combined_split.py``,
  which clusters FLIR/TPD content (consecutive ids, video/scene ids, pHash <= 4)
  and assigns whole clusters to the exact 9,494/1,596/2,154 counts. This is the
  canonical leakage-safe split; the source-wise lists are provenance only.

Usage: python scripts/prepare/make_splits.py
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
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
# Canonical Phase 1/2 FLIR counts. Frames are assigned as whole contiguous-id
# groups, so the exact totals are preserved while adjacent frames stay together.
FLIR_SPLIT_TARGETS = {"train": 3716, "val": 1013, "test": 413}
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


def flir_frame_id(path: Path) -> int:
    match = re.search(r"FLIR_(\d+)_", path.name)
    if not match:
        raise SystemExit(f"FLIR: cannot parse frame id from {path.name}")
    return int(match.group(1))


def consecutive_frame_groups(paths: list[Path]) -> list[tuple[int, int]]:
    """Group FLIR frames whose numeric ids are consecutive (temporal adjacency)."""
    ids = sorted(flir_frame_id(path) for path in paths)
    if not ids:
        return []
    groups: list[tuple[int, int]] = []
    start = previous = ids[0]
    for frame_id in ids[1:]:
        if frame_id == previous + 1:
            previous = frame_id
        else:
            groups.append((start, previous))
            start = previous = frame_id
    groups.append((start, previous))
    return groups


def _subset_sum(items: list[tuple[int, int]], target: int) -> set[int] | None:
    """Return indices of items summing to target, or None if impossible."""
    reachable = [False] * (target + 1)
    previous = [-1] * (target + 1)
    chosen = [-1] * (target + 1)
    reachable[0] = True
    for index, (start, end) in enumerate(items):
        size = end - start + 1
        if size > target:
            continue
        for total in range(target, size - 1, -1):
            if not reachable[total] and reachable[total - size]:
                reachable[total] = True
                previous[total] = total - size
                chosen[total] = index
    if not reachable[target]:
        return None
    indices: set[int] = set()
    total = target
    while total > 0:
        index = chosen[total]
        indices.add(index)
        total = previous[total]
    return indices


def assign_flir_groups(
    groups: list[tuple[int, int]],
    targets: dict[str, int],
    seed: int = SEED,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
    """Assign whole frame groups to splits, preserving exact target counts."""
    rng = random.Random(seed)
    order = list(range(len(groups)))
    rng.shuffle(order)
    items = [groups[index] for index in order]

    test_indices = _subset_sum(items, targets["test"])
    if test_indices is None:
        raise SystemExit("FLIR: no subset of contiguous frame groups sums to the test target")
    remaining = [item for index, item in enumerate(items) if index not in test_indices]
    val_indices = _subset_sum(remaining, targets["val"])
    if val_indices is None:
        raise SystemExit("FLIR: no subset of remaining groups sums to the val target")

    test_groups = {items[index] for index in test_indices}
    val_groups = {remaining[index] for index in val_indices}
    train_groups = [item for item in items if item not in test_groups and item not in val_groups]

    counts = {
        "train": sum(end - start + 1 for start, end in train_groups),
        "val": sum(end - start + 1 for start, end in val_groups),
        "test": sum(end - start + 1 for start, end in test_groups),
    }
    if counts != targets:
        raise SystemExit(f"FLIR: group assignment counts {counts} != targets {targets}")
    return train_groups, sorted(val_groups), sorted(test_groups)


def write_list(path: Path, entries: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(entries) + ("\n" if entries else ""), encoding="utf-8")


def split_flir() -> tuple[list[Path], list[Path], list[Path]]:
    train_source = images(PROCESSED / "flir_adas" / "images" / "train")
    val_source = images(PROCESSED / "flir_adas" / "images" / "val")
    if not train_source or not val_source:
        raise SystemExit("FLIR ADAS: missing images/train or images/val")

    all_images = sorted(train_source + val_source)
    id_to_path: dict[int, Path] = {}
    for path in all_images:
        frame_id = flir_frame_id(path)
        if frame_id in id_to_path:
            raise SystemExit(
                f"FLIR: duplicate frame id {frame_id} "
                f"({id_to_path[frame_id].name}, {path.name})"
            )
        id_to_path[frame_id] = path

    groups = consecutive_frame_groups(all_images)
    train_groups, val_groups, test_groups = assign_flir_groups(groups, FLIR_SPLIT_TARGETS)

    def expand(group_list: list[tuple[int, int]]) -> list[Path]:
        return sorted(
            id_to_path[frame_id]
            for start, end in group_list
            for frame_id in range(start, end + 1)
        )

    train, val, test = expand(train_groups), expand(val_groups), expand(test_groups)
    if len(train) + len(val) + len(test) != len(all_images):
        raise SystemExit("FLIR: group assignment did not cover every image exactly once")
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
        entries = [f"data/datasets/processed/flir_adas/{rel(p, PROCESSED / 'flir_adas')}" for p in flir[split]]
        entries += [
            f"data/datasets/processed/thermal_person_detector/{rel(p, PROCESSED / 'thermal_person_detector')}"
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
            digest = sha256(REPO / entry)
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


def find_label(root: Path, image: Path) -> Path | None:
    """Find an image label in any source split (splits may be regrouped)."""
    for split in ("train", "val", "test"):
        candidate = root / "labels" / split / f"{image.stem}.txt"
        if candidate.is_file():
            return candidate
    return None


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
                label = find_label(root, image)
                lines = label.read_text(encoding="utf-8").splitlines() if label is not None else []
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

    # person_combined/combined use content clusters, not source-wise concatenation.
    # The helper rebuilds DERIVED, the lists and the report from the lists above.
    subprocess.run(
        [sys.executable, str(REPO / "scripts/prepare/make_person_combined_split.py")],
        check=True,
    )

    print(json.dumps({
        "flir_adas": {"train": len(flir[0]), "val": len(flir[1]), "test": len(flir[2])},
        "thermal_person_detector": {
            "train": len(tpd[0]),
            "val": len(tpd[1]),
            "test": len(tpd[2]),
        },
    }, indent=2))
    print(f"\nLists: {LISTS}")
    print(f"Yamls: {SPLITS_DIR / '*.yaml'}")
    print(f"Report: {SPLITS_DIR / 'SPLIT_REPORT.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
