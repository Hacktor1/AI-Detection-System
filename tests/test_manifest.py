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
        for key in (
            "path",
            "name",
            "size_bytes",
            "sha256",
            "origin",
            "license",
            "license_status",
            "in_git",
            "content_in_git",
            "metadata_in_git",
            "verification",
        ):
            assert key in asset, asset["path"]
        assert len(asset["sha256"]) == 64, asset["path"]
        assert asset["size_bytes"] >= 0


def test_datasets_are_metadata_only_in_git():
    data = load_manifest()
    datasets = [asset for asset in data["assets"] if asset["type"] == "dataset"]
    assert data["summary"]["datasets_content_in_git"] == 0
    assert data["summary"]["datasets_metadata_only_in_git"] == len(datasets)
    for asset in datasets:
        # YAML/lists may be committed, but never images/labels as dataset content.
        assert asset["in_git"] is False, asset["path"]
        assert asset["content_in_git"] is False, asset["path"]
        assert asset["metadata_in_git"] is True, asset["path"]
        assert asset["images_in_git"] is False, asset["path"]
        assert asset["labels_in_git"] is False, asset["path"]
        assert isinstance(asset["split_lists_in_git"], bool), asset["path"]


def test_model_and_sample_tracking_is_explicit():
    data = load_manifest()
    models = {asset["path"]: asset for asset in data["assets"] if asset["type"] == "model"}
    tracked = {path for path, asset in models.items() if asset["weights_in_git"]}
    assert tracked == {"models/yolov8s.pt", "models/yolov8s.onnx"}
    assert data["summary"]["models_weights_in_git"] == 2
    sample = next(a for a in data["assets"] if a["type"] == "sample")
    assert sample["media_in_git"] is True
    assert sample["in_git"] is True


def test_license_status_and_warnings_are_explicit():
    data = load_manifest()
    for asset in data["assets"]:
        status = asset["license_status"]
        assert status in {"verified", "unverified", "derived", "unknown"}, asset["path"]
        if status == "unverified":
            assert asset["license_warning"], asset["path"]
        if status == "verified":
            assert asset["license_source"], asset["path"]
        if status in {"derived", "unknown"}:
            assert asset["license_warning"] or status == "unknown", asset["path"]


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
