"""Config-only tests that run in CI without datasets or model weights.

These tests cover the default training dataset, the single-class person YAML,
absence of absolute paths, and the manifest's Git/licence semantics. They do
not read images, annotations, or weights.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def _load(relative: str) -> dict:
    return yaml.safe_load((REPO / relative).read_text(encoding="utf-8")) or {}


def test_default_training_config_uses_person_dataset():
    cfg = _load("configs/model.yaml")
    data_path = cfg["training"]["data"]
    assert data_path == "data/datasets/derived/person_combined/dataset.yaml"
    assert (REPO / data_path).is_file()


def test_person_yaml_is_single_class_with_canonical_lists():
    cfg = _load("data/datasets/derived/person_combined/dataset.yaml")
    assert cfg["nc"] == 1
    assert list(cfg["names"].values()) == ["person"]
    base = (REPO / cfg["path"]).resolve()
    expected = {"train": 9494, "val": 1596, "test": 2154}
    for split, count in expected.items():
        list_path = base / cfg[split]
        assert list_path.is_file(), split
        lines = [line for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(lines) == count, split


def test_configs_have_no_absolute_paths():
    for path in sorted((REPO / "configs").glob("*.yaml")):
        text = path.read_text(encoding="utf-8")
        assert "/home/" not in text, path
        assert "C:\\" not in text, path


def test_manifest_git_semantics_and_licenses():
    data = json.loads((REPO / "data/ASSET_MANIFEST.json").read_text(encoding="utf-8"))
    datasets = [asset for asset in data["assets"] if asset["type"] == "dataset"]
    assert data["summary"]["datasets_content_in_git"] == 0
    assert data["summary"]["datasets_metadata_only_in_git"] == len(datasets)
    assert all(
        asset["in_git"] is False
        and asset["content_in_git"] is False
        and asset["metadata_in_git"] is True
        and asset["images_in_git"] is False
        and asset["labels_in_git"] is False
        for asset in datasets
    )
    assert data["summary"]["models_weights_in_git"] == 2
    for asset in datasets:
        if asset["license_status"] == "unverified":
            assert asset["license_warning"], asset["path"]
        if asset["license_status"] == "verified":
            assert asset["license_source"], asset["path"]