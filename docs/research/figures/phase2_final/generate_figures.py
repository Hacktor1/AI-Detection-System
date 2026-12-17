#!/usr/bin/env python3
"""Generate PHASE 2.5 final figures from the measured CSV files.

Only values read from phase2_final_metrics.csv / legacy_p004_p005_original.csv
are plotted. P000 has training-log metrics and no independent latency/FPS data;
missing values are left out rather than imputed.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
MAIN = HERE / "phase2_final_metrics.csv"
LEGACY = HERE / "legacy_p004_p005_original.csv"
OUT = HERE


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    if value is None or value == "" or value.lower() == "nan":
        return math.nan
    return float(value)


def series(rows: list[dict[str, str]], prefix: str, key: str) -> list[float]:
    return [num(r, f"{prefix}{key}") for r in rows]


def short_label(row: dict[str, str]) -> str:
    best = row.get("best_epoch", "") or "n/a"
    return f"{row['id']}\n{row['name']} | {row['epochs']} ep | best {best}"


def role_color(row: dict[str, str]) -> str:
    role = row.get("selection_role", "")
    if role == "pilot":
        return "#4C78A8"
    if role == "corrected_rerun":
        return "#54A24B"
    if role == "negative_control":
        return "#E45756"
    if role == "finalist":
        return "#B279A2"
    if role == "control":
        return "#F58518"
    return "#9D9D9D"


def grouped_bars(ax, labels: list[str], series: list[tuple[str, list[float], str]], width: float = 0.38):
    x = np.arange(len(labels))
    for i, (name, values, color) in enumerate(series):
        offset = (i - (len(series) - 1) / 2) * width
        ax.bar(x + offset, values, width=width, label=name, color=color, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)


def save(fig, name: str):
    fig.savefig(OUT / name, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def main():
    rows = read_csv(MAIN)
    labels = [short_label(r) for r in rows]
    ids = [r["id"] for r in rows]

    # 1. mAP comparison: validation for all, test for finalists only.
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    axes[0].set_title("Validation mAP by experiment (n = 1,596 images)", fontsize=12)
    grouped_bars(
        axes[0],
        labels,
        [
            ("mAP50:95", series(rows, "val_", "map"), "#4C78A8"),
            ("mAP50", series(rows, "val_", "map50"), "#F58518"),
        ],
    )
    axes[0].set_ylabel("mAP (0–1)")
    axes[0].set_ylim(0, 1)

    test_rows = [r for r in rows if r.get("test_map") not in ("", None)]
    test_labels = [short_label(r) for r in test_rows]
    axes[1].set_title("Final test mAP (PHASE 2.4.2, n = 2,154 images)", fontsize=12)
    grouped_bars(
        axes[1],
        test_labels,
        [
            ("mAP50:95", series(test_rows, "test_", "map"), "#4C78A8"),
            ("mAP50", series(test_rows, "test_", "map50"), "#F58518"),
        ],
    )
    axes[1].set_ylabel("mAP (0–1)")
    axes[1].set_ylim(0, 1)
    fig.suptitle("mAP comparison — validation vs final test", fontsize=14)
    fig.tight_layout()
    save(fig, "01_map_comparison.png")

    # 2. Precision vs recall.
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    axes[0].set_title("Validation precision vs recall (n = 1,596 images)", fontsize=12)
    grouped_bars(
        axes[0],
        labels,
        [
            ("Precision", series(rows, "val_", "precision"), "#E45756"),
            ("Recall", series(rows, "val_", "recall"), "#4C78A8"),
        ],
    )
    axes[0].set_ylabel("Score (0–1)")
    axes[0].set_ylim(0, 1)

    axes[1].set_title("Final test precision vs recall (PHASE 2.4.2, n = 2,154 images)", fontsize=12)
    grouped_bars(
        axes[1],
        test_labels,
        [
            ("Precision", series(test_rows, "test_", "precision"), "#E45756"),
            ("Recall", series(test_rows, "test_", "recall"), "#4C78A8"),
        ],
    )
    axes[1].set_ylabel("Score (0–1)")
    axes[1].set_ylim(0, 1)
    fig.suptitle("Precision–recall — validation vs final test", fontsize=14)
    fig.tight_layout()
    save(fig, "02_precision_recall.png")

    # 3. F1.
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    axes[0].set_title("Validation F1 (n = 1,596 images)", fontsize=12)
    axes[0].bar(labels, series(rows, "val_", "f1"), color=[role_color(r) for r in rows], alpha=0.9)
    axes[0].set_ylabel("F1 (0–1)")
    axes[0].set_ylim(0, 1)
    axes[0].tick_params(axis="x", rotation=55, labelsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].set_title("Final test F1 (PHASE 2.4.2, n = 2,154 images)", fontsize=12)
    axes[1].bar(test_labels, series(test_rows, "test_", "f1"), color=[role_color(r) for r in test_rows], alpha=0.9)
    axes[1].set_ylabel("F1 (0–1)")
    axes[1].set_ylim(0, 1)
    axes[1].tick_params(axis="x", rotation=55, labelsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("F1 — validation vs final test", fontsize=14)
    fig.tight_layout()
    save(fig, "03_f1.png")

    # 4. Latency and FPS.
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))
    axes[0].set_title("Validation latency: mean and p95 (ms)", fontsize=12)
    x = np.arange(len(rows))
    axes[0].bar(x - 0.2, series(rows, "", "latency_mean_ms"), width=0.4, label="mean", color="#4C78A8")
    axes[0].bar(x + 0.2, series(rows, "", "latency_p95_ms"), width=0.4, label="p95", color="#F58518")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(ids, rotation=45, ha="right", fontsize=8)
    axes[0].set_ylabel("Latency (ms)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].set_title("Final test latency: mean and p95 (ms)", fontsize=12)
    x = np.arange(len(test_rows))
    axes[1].bar(x - 0.2, series(test_rows, "test_", "latency_mean_ms"), width=0.4, label="mean", color="#4C78A8")
    axes[1].bar(x + 0.2, series(test_rows, "test_", "latency_p95_ms"), width=0.4, label="p95", color="#F58518")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([r["id"] for r in test_rows], fontsize=9)
    axes[1].set_ylabel("Latency (ms)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)

    axes[2].set_title("FPS (images/s): validation and final test", fontsize=12)
    width = 0.38
    axes[2].bar(np.arange(len(rows)) - width / 2, series(rows, "", "fps"), width=width, label="validation", color="#4C78A8")
    axes[2].bar(np.arange(len(test_rows)) + len(rows) + width / 2, series(test_rows, "test_", "fps"), width=width, label="final test", color="#F58518")
    axes[2].set_xticks(list(np.arange(len(rows))) + list(np.arange(len(rows), len(rows) + len(test_rows))))
    axes[2].set_xticklabels(ids + [r["id"] for r in test_rows], rotation=55, ha="right", fontsize=8)
    axes[2].set_ylabel("FPS (images/s)")
    axes[2].legend()
    axes[2].grid(axis="y", alpha=0.25)
    fig.suptitle("Performance — latency and FPS", fontsize=14)
    fig.tight_layout()
    save(fig, "04_latency_fps.png")

    # 5. VRAM and model size.
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))
    axes[0].set_title("Validation peak VRAM (GB)", fontsize=12)
    axes[0].bar(labels, series(rows, "", "eval_vram_gb"), color=[role_color(r) for r in rows], alpha=0.9)
    axes[0].set_ylabel("VRAM (GB)")
    axes[0].tick_params(axis="x", rotation=55, labelsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].set_title("Checkpoint size (MiB)", fontsize=12)
    sizes_mb = [num(r, "checkpoint_bytes") / (1024 ** 2) for r in rows]
    axes[1].bar(labels, sizes_mb, color=[role_color(r) for r in rows], alpha=0.9)
    axes[1].set_ylabel("Checkpoint size (MiB)")
    axes[1].tick_params(axis="x", rotation=55, labelsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    axes[2].set_title("Parameter count (millions)", fontsize=12)
    axes[2].bar(labels, [num(r, "params") / 1e6 for r in rows], color=[role_color(r) for r in rows], alpha=0.9)
    axes[2].set_ylabel("Parameters (M)")
    axes[2].tick_params(axis="x", rotation=55, labelsize=8)
    axes[2].grid(axis="y", alpha=0.25)
    fig.suptitle("Model size and memory — validation measurements", fontsize=14)
    fig.tight_layout()
    save(fig, "05_vram_model_size.png")

    # 6. Validation vs test for finalists.
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    metric_keys = ["map50", "map", "map75", "precision", "recall", "f1"]
    metric_labels = ["mAP50", "mAP50:95", "mAP75", "Precision", "Recall", "F1"]
    x = np.arange(len(metric_keys))
    width = 0.38
    for ax, model_id in zip(axes, ["CF001", "CF003"]):
        row = next(r for r in rows if r["id"] == model_id)
        val = [num(row, f"val_{k}") for k in metric_keys]
        test = [num(row, f"test_{k}") for k in metric_keys]
        ax.set_title(f"{model_id} — {row['name']}: validation vs test", fontsize=12)
        ax.bar(x - width / 2, val, width=width, label="validation", color="#4C78A8")
        ax.bar(x + width / 2, test, width=width, label="test", color="#F58518")
        ax.set_xticks(x)
        ax.set_xticklabels(metric_labels, rotation=25, ha="right", fontsize=9)
        ax.set_ylabel("Score (0–1)")
        ax.set_ylim(0, 1)
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Validation vs test — finalists only", fontsize=14)
    fig.tight_layout()
    save(fig, "06_validation_vs_test.png")

    # 7. Experiment overview.
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    y = np.arange(len(rows))
    axes[0].barh(y, series(rows, "val_", "map50"), color=[role_color(r) for r in rows], alpha=0.9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(ids, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Validation mAP50 (0–1)")
    axes[0].set_title("Validation mAP50 by experiment", fontsize=12)
    axes[0].grid(axis="x", alpha=0.25)
    from matplotlib.patches import Patch
    handles = [
        Patch(color="#4C78A8", label="pilot"),
        Patch(color="#54A24B", label="corrected rerun"),
        Patch(color="#E45756", label="negative control"),
        Patch(color="#B279A2", label="finalist"),
        Patch(color="#F58518", label="control"),
        Patch(color="#9D9D9D", label="smoke"),
    ]
    axes[0].legend(handles=handles, fontsize=8)

    axes[1].scatter(
        [num(r, "train_wall_s") for r in rows],
        [num(r, "val_map50") for r in rows],
        c=[role_color(r) for r in rows],
        s=70,
        alpha=0.9,
    )
    for r in rows:
        axes[1].annotate(r["id"], (num(r, "train_wall_s"), num(r, "val_map50")), fontsize=8, xytext=(4, 4), textcoords="offset points")
    axes[1].set_xlabel("Training wall time (s)")
    axes[1].set_ylabel("Validation mAP50 (0–1)")
    axes[1].set_title("Training cost vs validation mAP50", fontsize=12)
    axes[1].grid(alpha=0.25)
    fig.suptitle("All experiments — validation mAP50 and training cost", fontsize=14)
    fig.tight_layout()
    save(fig, "07_experiment_overview.png")

    # 8. Detection-level counts (TN is not defined by this protocol).
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, prefix, title in [
        (axes[0], "val_", "Validation TP / FP / FN counts (n = 1,596 images)"),
        (axes[1], "test_", "Final test TP / FP / FN counts (PHASE 2.4.2, n = 2,154 images)"),
    ]:
        subset = rows if prefix == "val_" else test_rows
        labels2 = [r["id"] for r in subset]
        x = np.arange(len(subset))
        width = 0.27
        ax.bar(x - width, series(subset, prefix, "tp"), width=width, label="TP", color="#54A24B")
        ax.bar(x, series(subset, prefix, "fp"), width=width, label="FP", color="#E45756")
        ax.bar(x + width, series(subset, prefix, "fn"), width=width, label="FN", color="#F58518")
        ax.set_xticks(x)
        ax.set_xticklabels(labels2, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Detection-level boxes")
        ax.set_title(title, fontsize=12)
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Detection-level counts — TN is not defined (no negative detection unit)", fontsize=13)
    fig.tight_layout()
    save(fig, "08_confusion_counts.png")


if __name__ == "__main__":
    main()
