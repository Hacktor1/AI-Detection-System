"""The committed asset manifest must be valid and cover the canonical datasets."""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO / "data/ASSET_MANIFEST.json"

CANONICAL = {
    "data/datasets/processed/flir_adas",
    "data/datasets/processed/thermal_person_detector",
    "data/datasets/derived/person_combined",
}


def load_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def test_manifest_structure_and_hashes():
    data = load_manifest()
    assert data["summary"]["dataset_count"] == 6
    assert data["summary"]["model_count"] == 7
    for asset in data["assets"]:
        for key in ("path", "name", "size_bytes", "sha256", "origin", "license", "in_git", "verification"):
            assert key in asset, asset["path"]
        assert len(asset["sha256"]) == 64, asset["path"]
        assert asset["size_bytes"] >= 0


def test_canonical_datasets_have_verified_three_way_splits():
    data = load_manifest()
    datasets = {asset["path"]: asset for asset in data["assets"] if asset["type"] == "dataset"}
    for path in CANONICAL:
        verification = datasets[path]["verification"]
        assert verification["yaml_ok"], path
        assert verification["has_test"], path
        if path.endswith("thermal_person_detector"):
            # 8 exact duplicates were removed from the original train by make_splits.py.
            assert verification["unassigned_images"] == 8, path
            assert verification["images_match_splits"] is False, path
        else:
            assert verification["images_match_splits"], path


def test_combined_container_is_metadata_only_but_consistent():
    data = load_manifest()
    datasets = {asset["path"]: asset for asset in data["assets"] if asset["type"] == "dataset"}
    verification = datasets["data/datasets/processed/combined"]["verification"]
    assert verification["metadata_only"]
    assert verification["images_match_splits"]
