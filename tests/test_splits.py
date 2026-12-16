"""Dataset split integrity: three-way splits, no leakage, class mapping, paths."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
SPLITS = REPO / "data/datasets/splits"


def _resolve_entry(base: Path, entry: str) -> Path:
    """Resolve a list entry that is either dataset-root- or repo-relative."""
    path = Path(entry)
    if path.is_absolute():
        return path
    candidate = base / path
    if candidate.exists():
        return candidate
    return REPO / path
CANONICAL = {
    "flir_adas": REPO / "data/datasets/processed/flir_adas",
    "thermal_person_detector": REPO / "data/datasets/processed/thermal_person_detector",
    "combined": REPO / "data/datasets/processed/combined",
    "person_combined": REPO / "data/datasets/derived/person_combined",
}


def load_split(dataset_dir: Path) -> tuple[dict, Path, dict[str, list[str]]]:
    cfg = yaml.safe_load((dataset_dir / "dataset.yaml").read_text(encoding="utf-8"))
    base = Path(cfg["path"])
    if not base.is_absolute():
        base = REPO / base
    splits = {}
    for key in ("train", "val", "test"):
        list_path = base / cfg[key]
        splits[key] = [line for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return cfg, base, splits


def test_canonical_datasets_are_three_way_and_disjoint():
    for name, dataset_dir in CANONICAL.items():
        cfg, base, splits = load_split(dataset_dir)
        assert all(splits.values()), name
        assert len(set(splits["train"])) == len(splits["train"])
        assert len(set(splits["val"])) == len(splits["val"])
        assert len(set(splits["test"])) == len(splits["test"])
        assert not set(splits["train"]) & set(splits["val"]), name
        assert not set(splits["train"]) & set(splits["test"]), name
        assert not set(splits["val"]) & set(splits["test"]), name
        for split, entries in splits.items():
            assert all(_resolve_entry(base, entry).is_file() for entry in entries), f"{name}:{split}"


def test_counts_match_split_report():
    report = json.loads((SPLITS / "SPLIT_REPORT.json").read_text(encoding="utf-8"))
    for name in ("flir_adas", "thermal_person_detector", "combined"):
        dataset_dir = CANONICAL[name]
        _, _, splits = load_split(dataset_dir)
        expected = report[name]
        assert len(splits["train"]) == expected["train"], name
        assert len(splits["val"]) == expected["val"], name
        assert len(splits["test"]) == expected["test"], name
    person = report["person_combined"]["per_split"]
    _, _, splits = load_split(CANONICAL["person_combined"])
    assert len(splits["train"]) == person["train"]["images"]
    assert len(splits["val"]) == person["val"]["images"]
    assert len(splits["test"]) == person["test"]["images"]


def test_tpd_test_is_original_test_and_train_val_come_from_original_train():
    dataset_dir = CANONICAL["thermal_person_detector"]
    _, base, splits = load_split(dataset_dir)
    original_train = {f"images/train/{p.name}" for p in (dataset_dir / "images/train").glob("*")}
    original_test = {f"images/test/{p.name}" for p in (dataset_dir / "images/test").glob("*")}
    assert set(splits["test"]) == original_test
    assert set(splits["train"]) | set(splits["val"]) <= original_train
    assert len(splits["train"]) + len(splits["val"]) == len(original_train) - 8


def test_tpd_duplicates_are_the_only_unassigned_images():
    report = json.loads((SPLITS / "SPLIT_REPORT.json").read_text(encoding="utf-8"))
    _, base, splits = load_split(CANONICAL["thermal_person_detector"])
    all_entries = set(splits["train"]) | set(splits["val"]) | set(splits["test"])
    # 8 duplicate images were removed from the original train; everything else is assigned.
    assert len(all_entries) == 8110 - 8
    duplicates = {item["duplicate"] for item in report["thermal_person_detector"]["duplicates"]}
    assert len(duplicates) == 8


def test_person_dataset_is_single_class_and_has_no_non_person_boxes():
    _, _, splits = load_split(CANONICAL["person_combined"])
    report = json.loads((SPLITS / "SPLIT_REPORT.json").read_text(encoding="utf-8"))["person_combined"]
    total_boxes = 0
    for split, entries in splits.items():
        label_dir = CANONICAL["person_combined"] / "labels" / split
        for entry in entries:
            label_path = label_dir / (Path(entry).stem + ".txt")
            assert label_path.is_file(), entry
            for line in label_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    assert line.split()[0] == "0", f"non-person class in {label_path}: {line}"
                    total_boxes += 1
    assert total_boxes == report["person_boxes"]
    assert report["non_person_classes_leak"] == []


def test_no_absolute_paths_in_dataset_yaml_or_configs():
    patterns = (
        "configs/*.yaml",
        "data/datasets/**/dataset.yaml",
        "data/datasets/splits/*.yaml",
    )
    files = []
    for pattern in patterns:
        files.extend(REPO.glob(pattern))
    for path in sorted(set(files)):
        text = path.read_text(encoding="utf-8")
        assert "/home/hacktor" not in text, path
        assert "C:\\\\" not in text, path
        assert "file://" not in text, path


def test_combined_has_five_classes_with_person_first():
    cfg = yaml.safe_load((CANONICAL["combined"] / "dataset.yaml").read_text(encoding="utf-8"))
    names = list(cfg["names"].values()) if isinstance(cfg["names"], dict) else cfg["names"]
    assert names[0] == "person"
    assert len(names) == 5


def test_person_combined_has_one_class():
    cfg = yaml.safe_load((CANONICAL["person_combined"] / "dataset.yaml").read_text(encoding="utf-8"))
    names = list(cfg["names"].values()) if isinstance(cfg["names"], dict) else cfg["names"]
    assert names == ["person"]
    assert cfg["nc"] == 1


def test_person_combined_content_clusters_do_not_span_splits():
    """Whole content clusters (FLIR ids, TPD videos, pHash <= 4) stay together."""
    import importlib.util

    script = REPO / "scripts/prepare/make_person_combined_split.py"
    spec = importlib.util.spec_from_file_location("make_person_combined_split", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    clusters = module.build_clusters(module.load_entries())
    assignment = module.assign_clusters(clusters)

    for cluster in clusters:
        splits = {assignment[path] for path in cluster}
        assert len(splits) == 1, f"content cluster spans splits: {cluster[0].name} {splits}"

    counts = {
        split: sum(1 for value in assignment.values() if value == split)
        for split in module.TARGETS
    }
    assert counts == module.TARGETS
