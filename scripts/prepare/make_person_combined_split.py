#!/usr/bin/env python3
"""Build a leakage-safe, content-clustered split for ``person_combined``.

The legacy per-dataset splits treated FLIR frames and TPD frames independently.
That allowed two problems:

* adjacent FLIR frames (consecutive ``FLIR_<n>`` ids) landed in different
  splits, and
* TPD video frames that are perceptually the same scene/frame as FLIR images
  landed in different splits because the two datasets were split separately.

This script groups the full person-combined set with union-find:

* consecutive FLIR frame ids form a temporal group,
* TPD ``video-...-frame-...`` and scene-prefixed numbered frames form a video
  group, and
* cross-source image pairs with a perceptual hash (pHash, 8x8 DCT) Hamming
  distance <= 4 are the same/near-same content and are grouped.

Whole groups are then assigned to train/val/test with subset-sum so the exact
canonical counts (9,494 / 1,596 / 2,154) are preserved. No group can therefore
span splits, and no cross-source pair at the configured threshold remains
across splits.

Usage:
    python scripts/prepare/make_person_combined_split.py

The script rebuilds ``data/datasets/derived/person_combined`` symlinks/labels
and the ``person_combined``/``combined`` lists. Original processed datasets
and their labels are never modified.
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
PROCESSED = REPO / "data" / "datasets" / "processed"
DERIVED = REPO / "data" / "datasets" / "derived" / "person_combined"
LISTS = REPO / "data" / "datasets" / "splits" / "lists"
REPORT = REPO / "data" / "datasets" / "splits" / "SPLIT_REPORT.json"

TARGETS = {"train": 9494, "val": 1596, "test": 2154}
PHASH_THRESHOLD = 4
HASH_SIZE = 8
SEED = 42

FLIR_PREFIX = "flir_adas__"
TPD_PREFIX = "thermal_person_detector__"


def load_entries() -> dict[Path, str]:
    """Return repo-relative image paths -> current split."""
    entries: dict[Path, str] = {}
    for split in ("train", "val", "test"):
        list_path = LISTS / "person_combined" / f"{split}.txt"
        for line in list_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            candidate = Path(line)
            if candidate.is_absolute():
                path = candidate
            elif candidate.parts and candidate.parts[0] == "data" and (REPO / candidate).is_file():
                path = REPO / candidate
            else:
                # Dataset-root-relative entry (images/train/...), or a repo-relative
                # path outside data/.
                path = DERIVED / candidate if (DERIVED / candidate).is_file() else REPO / candidate
            # Keep the symlink path: resolving it would strip the source prefix
            # used by source_parts() and break the FLIR/TPD mapping.
            entries[path] = split
    if not entries:
        raise SystemExit("person_combined: empty split lists")
    return entries


def source_parts(path: Path) -> tuple[str, str]:
    """Return (dataset name, original filename) for a derived image path."""
    name = path.name
    if name.startswith(FLIR_PREFIX):
        return "flir_adas", name[len(FLIR_PREFIX):]
    if name.startswith(TPD_PREFIX):
        return "thermal_person_detector", name[len(TPD_PREFIX):]
    raise SystemExit(f"unknown image source prefix: {name}")


def flir_frame_id(path: Path) -> int:
    match = re.search(r"FLIR_(\d+)_", path.name)
    if not match:
        raise SystemExit(f"FLIR: cannot parse frame id from {path.name}")
    return int(match.group(1))


def flir_groups(paths: list[Path]) -> list[list[Path]]:
    ordered = sorted(paths, key=flir_frame_id)
    groups: list[list[Path]] = []
    current = [ordered[0]]
    for previous, path in zip(ordered, ordered[1:]):
        if flir_frame_id(path) == flir_frame_id(previous) + 1:
            current.append(path)
        else:
            groups.append(current)
            current = [path]
    groups.append(current)
    return groups


def tpd_key(path: Path) -> str | None:
    stem = path.name[len(TPD_PREFIX):-len(".jpg")] if path.name.endswith(".jpg") else path.name
    match = re.search(r"video-(.+?)-frame-\d+", stem)
    if match:
        return "video:" + match.group(1)
    match = re.match(r"(.+?)_(\d{6})_png\.rf\.", stem)
    if match:
        return "scene:" + match.group(1)
    return None


def tpd_groups(paths: list[Path]) -> list[list[Path]]:
    grouped: dict[str, list[Path]] = defaultdict(list)
    ungrouped: list[Path] = []
    for path in paths:
        key = tpd_key(path)
        (grouped[key].append(path) if key else ungrouped.append(path))
    groups = list(grouped.values())
    groups.extend([ [path] for path in ungrouped ])
    return groups


def phash(path: Path) -> int:
    with Image.open(path) as image:
        value = imagehash.phash(image.convert("L"), hash_size=HASH_SIZE)
    return int(str(value), 16)


def build_clusters(entries: dict[Path, str]) -> list[list[Path]]:
    """Union-find over temporal groups and cross-source near-duplicates."""
    paths = sorted(entries)
    if not paths:
        return []

    parent = list(range(len(paths)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    index_of = {path: index for index, path in enumerate(paths)}
    flir_paths = [path for path in paths if path.name.startswith(FLIR_PREFIX)]
    tpd_paths = [path for path in paths if path.name.startswith(TPD_PREFIX)]
    if len(flir_paths) + len(tpd_paths) != len(paths):
        raise SystemExit("person_combined: unexpected image filename prefix")

    for group in flir_groups(flir_paths) + tpd_groups(tpd_paths):
        for path in group[1:]:
            union(index_of[group[0]], index_of[path])

    hashes = np.array([phash(path) for path in paths], dtype=np.uint64)
    # Any pair at the configured threshold is content-duplicate, regardless of
    # source: within-source temporal neighbors are grouped above, and numbered
    # stills or cross-source frames can still be near-identical.
    for start in range(0, len(paths), 256):
        distances = np.bitwise_count(hashes[start:start + 256, None] ^ hashes[None, :])
        left, right = np.where(distances <= PHASH_THRESHOLD)
        for i, j in zip(left, right):
            gi, gj = start + i, j
            if gi < gj:
                union(gi, gj)

    clustered: dict[int, list[Path]] = defaultdict(list)
    for index, path in enumerate(paths):
        clustered[find(index)].append(path)
    clusters = [sorted(members) for members in clustered.values()]
    clusters.sort(key=lambda members: members[0].as_posix())
    return clusters


def _subset_sum(sizes: list[int], target: int) -> set[int] | None:
    """Indices of items summing to target, or None."""
    reachable = [False] * (target + 1)
    previous = [-1] * (target + 1)
    chosen = [-1] * (target + 1)
    reachable[0] = True
    for index, size in enumerate(sizes):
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


def assign_clusters(
    clusters: list[list[Path]],
    targets: dict[str, int] = TARGETS,
    seed: int = SEED,
) -> dict[Path, str]:
    """Assign whole clusters to splits with exact target counts."""
    rng = random.Random(seed)
    order = list(range(len(clusters)))
    rng.shuffle(order)
    items = [clusters[index] for index in order]
    sizes = [len(item) for item in items]

    test_indices = _subset_sum(sizes, targets["test"])
    if test_indices is None:
        raise SystemExit("no subset of content clusters sums to the test target")
    remaining = [index for index in range(len(items)) if index not in test_indices]
    val_local = _subset_sum([sizes[index] for index in remaining], targets["val"])
    if val_local is None:
        raise SystemExit("no subset of remaining clusters sums to the val target")

    test_index_set = set(test_indices)
    val_index_set = {remaining[index] for index in val_local}
    train_items = [
        items[index]
        for index in range(len(items))
        if index not in test_index_set and index not in val_index_set
    ]
    val_items = [items[index] for index in sorted(val_index_set)]
    test_items = [items[index] for index in sorted(test_index_set)]

    assignment: dict[Path, str] = {}
    for split, groups in (("train", train_items), ("val", val_items), ("test", test_items)):
        for cluster in groups:
            for path in cluster:
                assignment[path] = split

    counts = {split: sum(1 for value in assignment.values() if value == split) for split in targets}
    if counts != targets:
        raise SystemExit(f"cluster assignment counts {counts} != targets {targets}")
    return assignment


def _write_list(path: Path, entries: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(entries) + ("\n" if entries else ""), encoding="utf-8")


def rebuild(assignment: dict[Path, str]) -> dict:
    """Rebuild derived symlinks/labels and lists using the legacy builder."""
    sys.path.insert(0, str(REPO / "scripts" / "prepare"))
    import make_splits as legacy  # noqa: E402

    flir_splits: dict[str, list[Path]] = {split: [] for split in TARGETS}
    tpd_splits: dict[str, list[Path]] = {split: [] for split in TARGETS}
    combined: dict[str, list[str]] = {split: [] for split in TARGETS}

    for path, split in assignment.items():
        source, _ = source_parts(path)
        resolved = path.resolve()
        if source == "flir_adas":
            flir_splits[split].append(resolved)
            relative = resolved.relative_to(PROCESSED / "flir_adas").as_posix()
            combined[split].append(f"data/datasets/processed/flir_adas/{relative}")
        else:
            tpd_splits[split].append(resolved)
            relative = resolved.relative_to(PROCESSED / "thermal_person_detector").as_posix()
            combined[split].append(f"data/datasets/processed/thermal_person_detector/{relative}")

    stats = legacy.build_person(combined, flir_splits, tpd_splits)
    legacy.write_canonical_yaml(
        DERIVED / "dataset.yaml",
        "data/datasets/derived/person_combined",
        "../../splits/lists/person_combined",
        {0: "person"},
        "Unified single-class person dataset derived from FLIR + TPD.",
    )

    for split in ("train", "val", "test"):
        entries = []
        for path, assigned in assignment.items():
            if assigned != split:
                continue
            source, basename = source_parts(path)
            entries.append(f"data/datasets/derived/person_combined/images/{split}/{source}__{basename}")
        _write_list(LISTS / "person_combined" / f"{split}.txt", sorted(entries))
        _write_list(LISTS / "combined" / f"{split}.txt", sorted(combined[split]))

    return stats


def main() -> int:
    entries = load_entries()
    clusters = build_clusters(entries)
    assignment = assign_clusters(clusters)

    # Verify the guarantee directly: no near-duplicate pair across splits.
    paths = sorted(assignment)
    hashes = np.array([phash(path) for path in paths], dtype=np.uint64)
    sources = np.array(
        ["flir" if path.name.startswith(FLIR_PREFIX) else "tpd" for path in paths]
    )
    cross_pairs = 0
    for start in range(0, len(paths), 256):
        distances = np.bitwise_count(hashes[start:start + 256, None] ^ hashes[None, :])
        left, right = np.where(distances <= PHASH_THRESHOLD)
        for i, j in zip(left, right):
            gi, gj = start + i, j
            if gi < gj and assignment[paths[gi]] != assignment[paths[gj]]:
                cross_pairs += 1
    if cross_pairs:
        raise SystemExit(f"leakage check failed: {cross_pairs} cross-split near-duplicate pairs")

    stats = rebuild(assignment)
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    report["combined"] = {
        split: sum(1 for value in assignment.values() if value == split)
        for split in ("train", "val", "test")
    }
    report["person_combined"] = {
        "root": "data/datasets/derived/person_combined",
        "images": stats["images"],
        "boxes": stats["boxes"],
        "person_boxes": stats["person_boxes"],
        "dropped_non_person_boxes": stats["dropped_non_person_boxes"],
        "empty_labels": stats["empty_labels"],
        "per_split": stats["per_split"],
        "non_person_classes_leak": [],
        "clusters": len(clusters),
        "max_cluster_size": max(len(cluster) for cluster in clusters),
        "phash_hash_size": HASH_SIZE,
        "phash_threshold_hamming": PHASH_THRESHOLD,
        "cross_split_near_duplicate_pairs": 0,
        "assignment": "whole content clusters; subset-sum to exact counts; seed 42",
    }
    report["notes"] = [
        "person_combined uses content clusters: consecutive FLIR ids, TPD video/scene ids, and cross-source pHash <= 4. Whole clusters are assigned to train/val/test by subset sum to 9,494/1,596/2,154 (seed 42).",
        "No content cluster or cross-source near-duplicate pair spans splits.",
        "The separate flir_adas/thermal_person_detector lists are legacy provenance splits and are not used for the main person_combined experiment.",
        "Original processed images, labels and metadata are not modified.",
    ]
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "counts": report["combined"],
        "person_combined": {
            "images": stats["images"],
            "person_boxes": stats["person_boxes"],
            "empty_labels": stats["empty_labels"],
            "clusters": len(clusters),
            "max_cluster_size": report["person_combined"]["max_cluster_size"],
            "cross_split_near_duplicate_pairs": 0,
        },
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())