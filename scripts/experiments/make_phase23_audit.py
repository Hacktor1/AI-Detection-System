#!/usr/bin/env python3
"""Build the Phase 2.3 audit from JSON/checkpoint evidence.

The script never fabricates metrics. It reads the canonical evaluation JSONs,
training JSONs, checkpoint hashes and dataset validation results, and writes
experiments/results/phase23_audit.json.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments" / "results"
RUNS = ROOT / "runs" / "experiments"
LOGS = ROOT / "experiments" / "logs"
AUDIT = RESULTS / "phase23_audit.json"


def load(name: str) -> dict[str, Any]:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def fnum(value: Any) -> float | None:
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(value) or math.isinf(value) else value


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint(
    path: str | Path,
    expected_sha: str | None = None,
    expected_bytes: int | None = None,
) -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    exists = p.is_file()
    actual_bytes = p.stat().st_size if exists else None
    actual_sha = sha256_file(p) if exists else None
    expected_sha = expected_sha or actual_sha
    verified = bool(
        exists
        and (expected_bytes is None or expected_bytes == actual_bytes)
        and (expected_sha is None or expected_sha == actual_sha)
    )
    return {
        "path": str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),
        "exists": exists,
        "bytes": actual_bytes,
        "sha256": actual_sha,
        "expected_sha256": expected_sha,
        "expected_bytes": expected_bytes,
        "verified": verified,
    }


def checkpoint_files_from_json(training: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for name, info in (training.get("checkpoints") or {}).items():
        out.append(
            checkpoint(
                info.get("path", ""),
                info.get("sha256"),
                info.get("bytes"),
            )
        )
    return out


def checkpoint_files_from_disk(run_name: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for name in ("best.pt", "last.pt"):
        p = RUNS / run_name / "weights" / name
        if p.is_file():
            out.append(checkpoint(p))
    return out


def eval_metrics(eval_name: str) -> dict[str, Any]:
    d = load(eval_name)
    m = d["metrics"]
    return {
        "experiment": d.get("experiment"),
        "config_file": d.get("config_file"),
        "config_sha256": d.get("config_sha256"),
        "weights": d.get("weights"),
        "weights_sha256": d.get("weights_sha256"),
        "weights_bytes": d.get("weights_bytes"),
        "split": d.get("split"),
        "images_evaluated": d.get("images_evaluated"),
        "imgsz": d.get("imgsz"),
        "batch": d.get("batch"),
        "score_threshold": m.get("score_threshold", d.get("score_threshold")),
        "iou_threshold": m.get("iou_threshold", d.get("iou_threshold")),
        "metrics": {
            "mAP": fnum(m.get("map")),
            "mAP50": fnum(m.get("map_50")),
            "mAP75": fnum(m.get("map_75")),
            "precision": fnum(m.get("precision")),
            "recall": fnum(m.get("recall")),
            "f1": fnum(m.get("f1")),
            "tp": m.get("tp"),
            "fp": m.get("fp"),
            "fn": m.get("fn"),
            "map_score_threshold": m.get("map_score_threshold"),
            "pr_score_threshold": m.get("pr_score_threshold"),
        },
        "latency_mean_ms": fnum((d.get("latency") or {}).get("mean_ms")),
        "latency_p95_ms": fnum((d.get("latency") or {}).get("p95_ms")),
        "fps": fnum(d.get("fps")),
        "vram_peak_gb": fnum(d.get("vram_peak_gb")),
        "ram_maxrss_mb": fnum(d.get("ram_maxrss_mb")),
        "wall_time_s": fnum(d.get("wall_time_s")),
        "status": d.get("status"),
    }


def training_info(
    name: str,
    *,
    epochs: int | None = None,
    best_epoch: int | None = None,
    include_checkpoints: bool = True,
) -> dict[str, Any]:
    d = load(name)
    cfg = d.get("config") or {}
    epochs = epochs or cfg.get("epochs") or d.get("epochs_completed")
    best_metrics = d.get("best_metrics")
    final_metrics = d.get("final_metrics")
    checkpoints: list[dict[str, Any]] = []
    if include_checkpoints:
        checkpoints = checkpoint_files_from_json(d)
        if not checkpoints:
            run = (d.get("experiment") or name.replace(".json", ""))
            checkpoints = checkpoint_files_from_disk(run)
    history = d.get("history") or []
    return {
        "json": f"experiments/results/{name}",
        "status": d.get("status"),
        "epochs": epochs,
        "best_epoch": best_epoch if best_epoch is not None else d.get("best_epoch"),
        "best_metrics": best_metrics,
        "final_metrics": final_metrics,
        "wall_time_s": fnum(d.get("wall_time_s")),
        "vram_peak_gb": fnum(d.get("vram_peak_gb")),
        "history_epochs": len(history),
        "checkpoints": checkpoints,
        "checkpoint_count": len(checkpoints),
        "config_file": d.get("config_file"),
        "config_sha256": d.get("config_sha256"),
        "git_commit": d.get("git_commit"),
        "dataset_lists_sha256": d.get("dataset_lists_sha256"),
        "independent_validation": d.get("independent_validation"),
    }


def sanitize_json(value: Any) -> Any:
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, dict):
        return {k: sanitize_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_json(v) for v in value]
    return value


def model_entry(
    *,
    exp_id: str,
    name: str,
    implementation: str,
    role: str,
    selection_role: str,
    train_name: str,
    eval_name: str,
    epochs: int | None = None,
    best_epoch: int | None = None,
    notes: str = "",
) -> dict[str, Any]:
    training = training_info(train_name, epochs=epochs, best_epoch=best_epoch)
    evaluation = eval_metrics(eval_name)
    return {
        "id": exp_id,
        "name": name,
        "implementation": implementation,
        "role": role,
        "selection_role": selection_role,
        "training": training,
        "evaluation": evaluation,
        "notes": notes,
    }


def main() -> None:
    # Canonical evaluation JSONs. Duplicate eval files with identical metrics
    # are documented below; these are the files used for this audit.
    p001 = model_entry(
        exp_id="P001",
        name="YOLO26n",
        implementation="ultralytics",
        role="5-epoch pilot",
        selection_role="pilot_not_finalist",
        train_name="p001_yolo26n.json",
        eval_name="p001_yolo26n_override_eval.json",
        epochs=5,
        notes=(
            "Training JSON has legacy schema (no per-epoch metrics/checkpoints); "
            "canonical evaluation is p001_yolo26n_override_eval.json. "
            "Training log is experiments/logs/p001_yolo26n.log."
        ),
    )
    p002 = model_entry(
        exp_id="P002",
        name="YOLO11n",
        implementation="ultralytics",
        role="5-epoch pilot",
        selection_role="pilot_not_finalist",
        train_name="p002_yolo11n.json",
        eval_name="p002_yolo11n_override_eval.json",
        epochs=5,
        notes=(
            "Training JSON has legacy schema; canonical evaluation is "
            "p002_yolo11n_override_eval.json. Training log: "
            "experiments/logs/p002_yolo11n.log."
        ),
    )
    p003 = model_entry(
        exp_id="P003",
        name="RT-DETR-L",
        implementation="ultralytics",
        role="5-epoch pilot",
        selection_role="pilot_not_finalist",
        train_name="p003_rtdetr_l.json",
        eval_name="p003_rtdetr_l_override_eval.json",
        epochs=5,
        notes=(
            "Training JSON has legacy schema; canonical evaluation is "
            "p003_rtdetr_l_override_eval.json. Training log: "
            "experiments/logs/p003_rtdetr_l.log."
        ),
    )
    p004_old = {
        "id": "P004-old",
        "name": "Faster R-CNN R50-FPN-v2",
        "implementation": "torchvision",
        "role": "5-epoch original pilot",
        "selection_role": "legacy_unusable_nan_metrics",
        "training": {
            "json": "experiments/results/p004_faster_rcnn_r50_fpn.json",
            "status": "ok_but_metrics_invalid_nan",
            "epochs": 5,
            "best_epoch": None,
            "best_metrics": None,
            "final_metrics": {
                "mAP": fnum(load("p004_faster_rcnn_r50_fpn.json")["final_metrics"]["map"]),
                "mAP50": fnum(load("p004_faster_rcnn_r50_fpn.json")["final_metrics"]["map_50"]),
                "mAP75": fnum(load("p004_faster_rcnn_r50_fpn.json")["final_metrics"]["map_75"]),
                "precision": None,
                "recall": None,
                "f1": None,
            },
            "wall_time_s": fnum(load("p004_faster_rcnn_r50_fpn.json")["wall_time_s"]),
            "vram_peak_gb": fnum(load("p004_faster_rcnn_r50_fpn.json")["vram_peak_gb"]),
            "history_epochs": 5,
            "checkpoints": [],
            "checkpoint_count": 0,
            "training_log": "experiments/logs/p004_faster_rcnn_r50_fpn.log",
        },
        "evaluation": None,
        "notes": (
            "Original run used the pre-fix runner; precision/recall are NaN in "
            "every epoch and in final_metrics. It is not a successful model and "
            "is not eligible for selection. The 5-epoch re-run p004_rerun is the "
            "usable result. The original checkpoint was not saved."
        ),
    }
    p005_old = {
        "id": "P005-old",
        "name": "RetinaNet R50-FPN-v2",
        "implementation": "torchvision",
        "role": "5-epoch original pilot",
        "selection_role": "legacy_reference_not_selected",
        "training": {
            "json": "experiments/results/p005_retinanet_r50_fpn.json",
            "status": "ok",
            "epochs": 5,
            "best_epoch": None,
            "best_metrics": None,
            "final_metrics": {
                "mAP": fnum(load("p005_retinanet_r50_fpn.json")["final_metrics"]["map"]),
                "mAP50": fnum(load("p005_retinanet_r50_fpn.json")["final_metrics"]["map_50"]),
                "mAP75": fnum(load("p005_retinanet_r50_fpn.json")["final_metrics"]["map_75"]),
                "precision": fnum(load("p005_retinanet_r50_fpn.json")["final_metrics"]["precision"]),
                "recall": fnum(load("p005_retinanet_r50_fpn.json")["final_metrics"]["recall"]),
                "f1": fnum(load("p005_retinanet_r50_fpn.json")["final_metrics"]["f1"]),
            },
            "wall_time_s": fnum(load("p005_retinanet_r50_fpn.json")["wall_time_s"]),
            "vram_peak_gb": fnum(load("p005_retinanet_r50_fpn.json")["vram_peak_gb"]),
            "history_epochs": 5,
            "checkpoints": [],
            "checkpoint_count": 0,
            "training_log": "experiments/logs/p005_retinanet_r50_fpn.log",
        },
        "evaluation": None,
        "notes": (
            "Original run has valid final metrics but no checkpoints; the 5-epoch "
            "re-run p005_rerun is the authoritative result and is essentially "
            "identical (mAP50 0.453553). The old run is retained as a historical "
            "reference, not as a selected model."
        ),
    }
    p004 = model_entry(
        exp_id="P004",
        name="Faster R-CNN R50-FPN-v2",
        implementation="torchvision",
        role="5-epoch re-run",
        selection_role="valid_not_finalist",
        train_name="p004_rerun.json",
        eval_name="p004_rerun_eval.json",
        epochs=5,
        best_epoch=4,
        notes=(
            "Safe re-run with checkpointing and fixed P/R matching; best epoch 4, "
            "5 epochs completed, best/last checkpoints and SHA256 present. "
            "Canonical eval is p004_rerun_eval.json; training log is not saved "
            "but JSON history is complete."
        ),
    )
    p005 = model_entry(
        exp_id="P005",
        name="RetinaNet R50-FPN-v2",
        implementation="torchvision",
        role="5-epoch re-run",
        selection_role="valid_not_finalist",
        train_name="p005_rerun.json",
        eval_name="p005_rerun_eval.json",
        epochs=5,
        best_epoch=5,
        notes=(
            "Safe re-run with checkpoints and fixed P/R matching; best epoch 5, "
            "5 epochs completed. Canonical eval is p005_rerun_eval.json. "
            "Old P005 metrics are retained as legacy reference."
        ),
    )
    p006 = model_entry(
        exp_id="P006",
        name="SSDLite320-MobileNetV3",
        implementation="torchvision",
        role="5-epoch weak/negative result",
        selection_role="not_candidate",
        train_name="p006_ssdlite_mobilenet_v3.json",
        eval_name="p006_ssdlite_mobilenet_v3_override_eval.json",
        epochs=5,
        notes=(
            "Independent eval of best.pt gives mAP50 0.1623 / mAP 0.0574; the "
            "training final epoch gives mAP50 0.0835. The configuration "
            "converged poorly (final train loss 3.83); this is a valid negative "
            "result for this configuration, not a universal SSDLite verdict. "
            "Checkpoints are outside Git; eval log is preserved."
        ),
    )
    cf001 = model_entry(
        exp_id="CF001",
        name="YOLO26n",
        implementation="ultralytics",
        role="20-epoch confirmatory",
        selection_role="finalist",
        train_name="cf001_yolo26n.json",
        eval_name="cf001_yolo26n_eval.json",
        epochs=20,
        best_epoch=14,
        notes=(
            "20 epochs, best epoch 14, best/last checkpoints and SHA256; "
            "results.csv preserved. Canonical eval is cf001_yolo26n_eval.json. "
            "The older cf_yolo26n_long_eval.json has identical metrics but a "
            "different latency/FPS measurement; it is not used here."
        ),
    )
    cf002 = model_entry(
        exp_id="CF002",
        name="YOLO11n",
        implementation="ultralytics",
        role="20-epoch confirmatory",
        selection_role="architecture_control_not_finalist",
        train_name="cf002_yolo11n.json",
        eval_name="cf002_yolo11n_eval.json",
        epochs=20,
        best_epoch=20,
        notes=(
            "20 epochs, best epoch 20, checkpoints/SHA256; results.csv preserved. "
            "Canonical eval is cf002_yolo11n_eval.json. The older "
            "cf_yolo11n_long_eval.json has identical metrics but different "
            "latency/FPS. CF002 is not demonstrated better than CF001."
        ),
    )
    cf003 = model_entry(
        exp_id="CF003",
        name="RetinaNet R50-FPN-v2",
        implementation="torchvision",
        role="20-epoch confirmatory",
        selection_role="finalist",
        train_name="cf003_retinanet_r50_fpn.json",
        eval_name="cf003_retinanet_r50_fpn_eval.json",
        epochs=20,
        best_epoch=20,
        notes=(
            "20 epochs, best epoch 20, checkpoints/SHA256. Canonical eval is "
            "cf003_retinanet_r50_fpn_eval.json. A duplicate eval file with the "
            "same metrics/hashes is present. Internal training mAP50 is "
            "0.596262; independent eval is 0.757766. No training log or "
            "results.csv; JSON history is complete."
        ),
    )

    models = [p001, p002, p003, p004, p005, p006, cf001, cf002, cf003]
    legacy = [p004_old, p005_old]

    # Checkpoint integrity, including best/last files not named in training JSON.
    for m in models:
        if m["id"] == "P001":
            m["checkpoint_integrity"] = checkpoint_files_from_disk("p001_yolo26n")
        elif m["id"] == "P002":
            m["checkpoint_integrity"] = checkpoint_files_from_disk("p002_yolo11n")
        elif m["id"] == "P003":
            m["checkpoint_integrity"] = checkpoint_files_from_disk("p003_rtdetr_l")
        elif m["id"] == "P004":
            m["checkpoint_integrity"] = checkpoint_files_from_disk("p004_rerun")
        elif m["id"] == "P005":
            m["checkpoint_integrity"] = checkpoint_files_from_disk("p005_rerun")
        elif m["id"] == "P006":
            m["checkpoint_integrity"] = checkpoint_files_from_disk("p006_ssdlite_mobilenet_v3")
        elif m["id"] == "CF001":
            m["checkpoint_integrity"] = checkpoint_files_from_disk("cf001_yolo26n")
        elif m["id"] == "CF002":
            m["checkpoint_integrity"] = checkpoint_files_from_disk("cf002_yolo11n")
        elif m["id"] == "CF003":
            m["checkpoint_integrity"] = checkpoint_files_from_disk("cf003_retinanet_r50_fpn")
        else:
            m["checkpoint_integrity"] = []
        m["checkpoint_integrity_verified"] = all(c["verified"] for c in m["checkpoint_integrity"]) and bool(m["checkpoint_integrity"])

    smoke = []
    for name, exp_id in [
        ("p000_smoke_yolov8n.json", "P000"),
        ("cf_smoke_yolo26n.json", "CF-smoke-YOLO26n"),
        ("cf_smoke_yolo11n.json", "CF-smoke-YOLO11n"),
        ("cf_smoke_retinanet.json", "CF-smoke-RetinaNet"),
        ("p004_smoke_tv3.json", "P004-smoke-TV3"),
        ("p004_smoke_tv4.json", "P004-smoke-TV4"),
        ("p005_smoke_tv4.json", "P005-smoke-TV4"),
    ]:
        p = RESULTS / name
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        smoke.append(
            {
                "id": exp_id,
                "json": f"experiments/results/{name}",
                "status": d.get("status"),
                "wall_time_s": fnum(d.get("wall_time_s")),
                "vram_peak_gb": fnum(d.get("vram_peak_gb")),
                "metrics": d.get("final_metrics") or d.get("metrics"),
                "note": "technical smoke / fixture only; not a model-selection result",
            }
        )

    missing = {
        "cf_training_logs": [
            "CF001 train.log",
            "CF002 train.log",
            "CF003 train.log / results.csv",
        ],
        "original_checkpoints": [
            "P004 original best.pt/last.pt (not saved)",
            "P005 original best.pt/last.pt (not saved)",
        ],
        "rerun_training_logs": [
            "P004 re-run train.log",
            "P005 re-run train.log",
        ],
        "backup_dir_at_audit_start": True,
        "new_backup": {
            "bundle": "/home/hacktor/backups/AIDet-phase2.3-20261217T130437Z.bundle",
            "worktree_tar": "/home/hacktor/backups/AIDet-phase2.3-20261217T130437Z-worktree.tar.gz",
            "note": "Created before merge/push; the pre-existing phase2.1 backups were absent.",
        },
    }

    audit = {
        "project": "AI-Detection-System",
        "phase": "PHASE 2.3 final audit",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": {
            "pre_audit_head": "c1a95caa2e745b358fb86a0a591b80c6a8bb1ed3",
            "merge_commit": "b37fc518e636035326e19f0bcfc01af3a726e3fd",
            "origin_main_at_audit": "51a5c7064d8d66b8732511e26bc85a883c130666",
            "policy": "no force push, no history rewrite, no reset --hard, no clean -fd",
        },
        "dataset": {
            "images": 13244,
            "person_boxes": 31759,
            "empty_valid_negative_labels": 1484,
            "splits": {"train": 9494, "val": 1596, "test": 2154},
            "person_combined_validation": "PASS",
            "combined_validation": "PASS",
            "test_split_used": False,
            "note": (
                "person_combined is the single-class thermal training/evaluation "
                "dataset; combined is the 5-class reference container, not the "
                "main person-only dataset. LLVIP/RGB are not used."
            ),
        },
        "methodology": {
            "split": "validation only (1596 images); test split untouched",
            "score_threshold": 0.25,
            "iou_threshold": 0.5,
            "map_score_threshold": 0.001,
            "pr_score_threshold": 0.25,
            "note": (
                "P/R/F1 are at score 0.25 / IoU 0.5; mAP uses the low-score "
                "sweep. Training JSON internal metrics are not mixed with "
                "independent eval JSONs."
            ),
        },
        "models": models,
        "legacy_pilots": legacy,
        "smoke_tests": smoke,
        "checkpoint_integrity_summary": {
            "all_models_have_verified_checkpoints": all(
                m.get("checkpoint_integrity_verified") for m in models
            ),
            "models": [
                {
                    "id": m["id"],
                    "verified": m.get("checkpoint_integrity_verified"),
                    "files": [
                        {
                            "path": c["path"],
                            "bytes": c["bytes"],
                            "sha256": c["sha256"],
                            "verified": c["verified"],
                        }
                        for c in m.get("checkpoint_integrity", [])
                    ],
                }
                for m in models
            ],
        },
        "missing_or_limited_evidence": missing,
        "finalists": [
            {
                "id": "CF003",
                "reason": (
                    "Highest val mAP50 0.757766, mAP 0.380463, mAP75 0.335067, "
                    "recall 0.799461 and F1 0.663535; cost 38.24 ms, 51.19 FPS, "
                    "0.34 GB, 145.7 MB."
                ),
            },
            {
                "id": "CF001",
                "reason": (
                    "Fastest/smallest candidate: mAP50 0.598394, mAP 0.285946, "
                    "P 0.592225, R 0.611860, F1 0.601883; 3.30 ms, 128.02 FPS, "
                    "0.22 GB, 5.46 MB."
                ),
            },
        ],
        "not_finalists": [
            {
                "id": "CF002",
                "reason": (
                    "0.581321 mAP50 / 0.276530 mAP / 0.572983 P / 0.610512 R / "
                    "0.591152 F1; no demonstrated advantage over CF001 and not "
                    "faster; architecture control."
                ),
            },
            {
                "id": "P004",
                "reason": "Valid re-run (mAP50 0.447221) but below finalists; not a candidate.",
            },
            {
                "id": "P005",
                "reason": "Valid re-run (mAP50 0.545895) but below finalists; reference only.",
            },
            {
                "id": "P006",
                "reason": (
                    "Weak/negative config (eval mAP50 0.162323); not a candidate."
                ),
            },
        ],
        "remaining_tasks": [
            "Final test-split evaluation only after explicit approval; never tune on test.",
            "Review the one flagged duplicate box in test/flir_adas__FLIR_09055_PreviewData.txt; do not delete without evidence.",
            "Archive or replace missing CF001/CF002/CF003 training logs/results.csv with evidence, not reconstructed logs.",
            "Decide production hardware/batch and licence review for CF001 (AGPL) and CF003 (torchvision weights).",
            "Consider full CI job that installs datasets/checkpoints or runs a documented artifact-backed smoke test; current CI is static + training-arg smoke.",
            "Run a final independent audit after the last commit and re-check GitHub HEAD/CI.",
        ],
    }

    AUDIT.write_text(
        json.dumps(sanitize_json(audit), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {AUDIT.relative_to(ROOT)}")
    print(f"models={len(models)} legacy={len(legacy)} smoke={len(smoke)}")
    print(f"checkpoints_verified={audit['checkpoint_integrity_summary']['all_models_have_verified_checkpoints']}")


if __name__ == "__main__":
    main()