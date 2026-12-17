"""Schema/evidence checks for the Phase 2.3 audit and figures.

These tests do not require weights or datasets in CI. Checkpoint integrity is
checked locally when the run directories are present, and skipped in CI.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
AUDIT = REPO / "experiments" / "results" / "phase23_audit.json"


@pytest.fixture(scope="module")
def audit() -> dict:
    assert AUDIT.is_file(), "phase23_audit.json is missing"
    return json.loads(AUDIT.read_text(encoding="utf-8"))


def test_audit_schema_and_dataset_counts(audit):
    assert audit["project"] == "AI-Detection-System"
    assert audit["phase"] == "PHASE 2.3 final audit"
    assert audit["dataset"]["images"] == 13244
    assert audit["dataset"]["person_boxes"] == 31759
    assert audit["dataset"]["empty_valid_negative_labels"] == 1484
    assert audit["dataset"]["splits"] == {"train": 9494, "val": 1596, "test": 2154}
    assert audit["dataset"]["test_split_used"] is False
    assert audit["methodology"]["score_threshold"] == 0.25
    assert audit["methodology"]["iou_threshold"] == 0.5


def test_audit_model_roles_and_finalists(audit):
    models = {m["id"]: m for m in audit["models"]}
    assert len(audit["models"]) == 9
    assert {"P001", "P002", "P003", "P004", "P005", "P006", "CF001", "CF002", "CF003"} == set(models)
    assert models["CF001"]["selection_role"] == "finalist"
    assert models["CF003"]["selection_role"] == "finalist"
    assert models["CF002"]["selection_role"] == "architecture_control_not_finalist"
    assert models["P001"]["selection_role"] == "pilot_not_finalist"
    assert models["P002"]["selection_role"] == "pilot_not_finalist"
    assert models["P003"]["selection_role"] == "pilot_not_finalist"
    assert models["P006"]["selection_role"] == "not_candidate"
    assert {f["id"] for f in audit["finalists"]} == {"CF001", "CF003"}
    assert {n["id"] for n in audit["not_finalists"]} >= {"CF002", "P004", "P005", "P006"}


def test_p004_old_nan_is_not_success(audit):
    old = next(m for m in audit["legacy_pilots"] if m["id"] == "P004-old")
    assert old["selection_role"] == "legacy_unusable_nan_metrics"
    final = old["training"]["final_metrics"]
    assert final["precision"] is None
    assert final["recall"] is None
    assert final["f1"] is None
    assert final["mAP50"] is not None


def test_checkpoint_integrity_summary(audit):
    summary = audit["checkpoint_integrity_summary"]
    # In CI the checkpoints are not installed; only check the structural claim.
    if not any(
        (REPO / "runs" / "experiments" / "cf001_yolo26n" / "weights" / "best.pt").exists()
        for _ in [0]
    ):
        pytest.skip("run checkpoints not installed in this environment")
    assert summary["all_models_have_verified_checkpoints"] is True
    for entry in summary["models"]:
        assert entry["verified"] is True, entry["id"]
        assert entry["files"]


def test_figures_and_visualization_manifest(audit):
    for name in (
        "01_map_precision_recall.png",
        "02_training_time.png",
        "03_latency_fps.png",
        "04_vram_checkpoint.png",
        "05_pilot_vs_confirmation.png",
        "06_training_curves.png",
        "phase23_metrics.csv",
    ):
        assert (REPO / "docs" / "research" / "figures" / name).is_file(), name
    manifest = json.loads(
        (REPO / "experiments" / "visualizations" / "visualizations_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(manifest["visualizations"]) == 10
    assert all(v.get("contact_sheet") and (REPO / v["contact_sheet"]).is_file() for v in manifest["visualizations"])
    official = [v for v in manifest["visualizations"] if v.get("official")]
    assert len(official) == 9
    assert not [v for v in manifest["visualizations"] if v["run"] == "cf003_last_check"][0]["official"]


def test_readme_counts_are_current():
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert "31 759" in readme
    assert "1 484" in readme
    assert "13 244" in readme
    assert "29 582" not in readme
    assert "PHASE 2.3" in readme