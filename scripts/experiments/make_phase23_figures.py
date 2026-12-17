#!/usr/bin/env python3
"""Create Phase 2.3 comparison figures and validation contact sheets.

All metrics come from experiments/results/phase23_audit.json (validation split).
Contact sheets use validation images only; test split is never read.
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "experiments" / "results" / "phase23_audit.json"
FIG_DIR = ROOT / "docs" / "research" / "figures"
VIS = ROOT / "experiments" / "visualizations"
VAL_DIR = ROOT / "data" / "datasets" / "images" / "val"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def fnum(x: Any) -> float | None:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else x


def model_metrics() -> list[dict[str, Any]]:
    a = json.loads(AUDIT.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for m in a["models"]:
        e = m["evaluation"]
        if not e:
            continue
        rows.append(
            {
                "id": m["id"],
                "name": m["name"],
                "role": m["role"],
                "selection_role": m["selection_role"],
                "mAP": e["metrics"]["mAP"],
                "mAP50": e["metrics"]["mAP50"],
                "mAP75": e["metrics"]["mAP75"],
                "precision": e["metrics"]["precision"],
                "recall": e["metrics"]["recall"],
                "f1": e["metrics"]["f1"],
                "tp": e["metrics"]["tp"],
                "fp": e["metrics"]["fp"],
                "fn": e["metrics"]["fn"],
                "latency_mean_ms": e["latency_mean_ms"],
                "fps": e["fps"],
                "vram_peak_gb": e["vram_peak_gb"],
                "ram_maxrss_mb": e["ram_maxrss_mb"],
                "weights_mb": (e["weights_bytes"] or 0) / 1e6,
                "train_wall_s": (m["training"] or {}).get("wall_time_s"),
                "best_epoch": (m["training"] or {}).get("best_epoch"),
            }
        )
    return rows


def save(fig, name: str) -> None:
    fig.savefig(FIG_DIR / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_metrics(rows: list[dict[str, Any]]) -> None:
    ordered = sorted(rows, key=lambda r: (r["mAP50"] or 0), reverse=True)
    ids = [r["id"] for r in ordered]
    labels = [f'{r["id"]}\n{r["name"]}' for r in ordered]
    x = range(len(ids))
    width = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    axes[0].bar([i - width / 2 for i in x], [r["mAP50"] for r in ordered], width, label="mAP50", color="#2b6cb0")
    axes[0].bar([i + width / 2 for i in x], [r["mAP"] for r in ordered], width, label="mAP50:95 (mAP)", color="#c53030")
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(labels, rotation=70, ha="right", fontsize=7)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("score")
    axes[0].set_title("Validation mAP by model (canonical eval JSON)")
    axes[0].legend()
    axes[1].bar([i - width / 2 for i in x], [r["precision"] for r in ordered], width, label="Precision", color="#2f855a")
    axes[1].bar([i + width / 2 for i in x], [r["recall"] for r in ordered], width, label="Recall", color="#b7791f")
    axes[1].bar([i for i in x], [r["f1"] for r in ordered], width * 2, label="F1", color="#4a5568", alpha=0.45)
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(labels, rotation=70, ha="right", fontsize=7)
    axes[1].set_ylim(0, 1)
    axes[1].set_title("P / R / F1 at score 0.25, IoU 0.5")
    axes[1].legend()
    fig.suptitle("AI-Detection-System Phase 2.3 — validation comparison", fontsize=14)
    fig.tight_layout()
    save(fig, "01_map_precision_recall.png")


def plot_training_time(rows: list[dict[str, Any]]) -> None:
    ordered = sorted(rows, key=lambda r: (r["train_wall_s"] or 0), reverse=True)
    labels = [r["id"] for r in ordered]
    vals = [r["train_wall_s"] or 0 for r in ordered]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    bars = ax.barh(labels, vals, color=["#2b6cb0" if r["selection_role"] == "finalist" else "#718096" for r in ordered])
    ax.set_xlabel("wall time (seconds)")
    ax.set_ylabel("model")
    ax.set_title("Training wall time, 5-epoch pilots and 20-epoch confirmations")
    for b, v, r in zip(bars, vals, ordered):
        ax.text(v + max(vals) * 0.01, b.get_y() + b.get_height() / 2, f"{v/3600:.2f} h", va="center", fontsize=8)
    ax.set_xlim(0, max(vals) * 1.15)
    fig.tight_layout()
    save(fig, "02_training_time.png")


def plot_speed(rows: list[dict[str, Any]]) -> None:
    ordered = sorted(rows, key=lambda r: (r["latency_mean_ms"] or 0))
    labels = [r["id"] for r in ordered]
    latency = [r["latency_mean_ms"] or 0 for r in ordered]
    fps = [r["fps"] or 0 for r in ordered]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    axes[0].bar(labels, latency, color="#c53030")
    axes[0].set_ylabel("mean latency (ms)")
    axes[0].set_title("Inference latency (validation, batch 1)")
    axes[0].tick_params(axis="x", rotation=60)
    axes[1].bar(labels, fps, color="#2b6cb0")
    axes[1].set_ylabel("FPS")
    axes[1].set_title("Inference throughput")
    axes[1].tick_params(axis="x", rotation=60)
    fig.suptitle("AI-Detection-System — speed on RTX 3070 Ti", fontsize=14)
    fig.tight_layout()
    save(fig, "03_latency_fps.png")


def plot_resources(rows: list[dict[str, Any]]) -> None:
    ordered = sorted(rows, key=lambda r: (r["vram_peak_gb"] or 0), reverse=True)
    labels = [r["id"] for r in ordered]
    vram = [r["vram_peak_gb"] or 0 for r in ordered]
    ckpt = [r["weights_mb"] or 0 for r in ordered]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    axes[0].bar(labels, vram, color="#2f855a")
    axes[0].set_ylabel("VRAM peak (GB)")
    axes[0].set_title("Training/eval VRAM peak")
    axes[0].tick_params(axis="x", rotation=60)
    axes[1].bar(labels, ckpt, color="#b7791f")
    axes[1].set_ylabel("Checkpoint (MB)")
    axes[1].set_title("best.pt size")
    axes[1].tick_params(axis="x", rotation=60)
    fig.suptitle("AI-Detection-System — resource footprint", fontsize=14)
    fig.tight_layout()
    save(fig, "04_vram_checkpoint.png")


def plot_pilot_confirmation(rows: list[dict[str, Any]]) -> None:
    order = ["P001", "P002", "P003", "P004", "P005", "P006", "CF001", "CF002", "CF003"]
    by_id = {r["id"]: r for r in rows}
    labels = [i for i in order if i in by_id]
    vals = [by_id[i]["mAP50"] for i in labels]
    colors = []
    for i in labels:
        if i in {"CF001", "CF003"}:
            colors.append("#2b6cb0")
        elif i in {"CF002"}:
            colors.append("#718096")
        else:
            colors.append("#dd6b20")
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(labels, vals, color=colors)
    ax.set_ylabel("mAP50")
    ax.set_ylim(0, 1)
    ax.set_title("Pilot (orange) vs confirmatory (blue/gray) validation mAP50")
    for i, v in zip(labels, vals):
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=8)
    ax.text(
        0.99,
        0.98,
        "P004-old/P005-old have no independent eval\nP006 is a weak config, not a model verdict",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        bbox={"facecolor": "white", "edgecolor": "#a0aec0"},
    )
    fig.tight_layout()
    save(fig, "05_pilot_vs_confirmation.png")


def plot_curves() -> None:
    """Plot available per-epoch training curves from JSON histories."""
    specs = [
        ("p004_rerun.json", "P004 re-run"),
        ("p005_rerun.json", "P005 re-run"),
        ("p006_ssdlite_mobilenet_v3.json", "P006"),
        ("cf001_yolo26n.json", "CF001"),
        ("cf002_yolo11n.json", "CF002"),
        ("cf003_retinanet_r50_fpn.json", "CF003"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    for fname, label in specs:
        d = json.loads((ROOT / "experiments" / "results" / fname).read_text(encoding="utf-8"))
        hist = d.get("history") or []
        epochs = [h.get("epoch") for h in hist]
        if not epochs:
            continue
        axes[0].plot(epochs, [h.get("val", {}).get("map_50") for h in hist], marker="o", ms=3, label=label)
        axes[1].plot(epochs, [h.get("train_loss") for h in hist], marker="o", ms=3, label=label)
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("val mAP50")
    axes[0].set_title("Available per-epoch val mAP50")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("train loss")
    axes[1].set_title("Available per-epoch train loss")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    axes[0].text(
        0.99,
        0.02,
        "P001/P002/P003 training JSON has no per-epoch history; their logs/JSON are legacy.",
        transform=axes[0].transAxes,
        ha="right",
        va="bottom",
        fontsize=7,
        bbox={"facecolor": "white", "edgecolor": "#a0aec0"},
    )
    fig.suptitle("AI-Detection-System — training curves where available", fontsize=14)
    fig.tight_layout()
    save(fig, "06_training_curves.png")


def write_metrics_csv(rows: list[dict[str, Any]]) -> None:
    cols = [
        "id", "name", "role", "selection_role", "mAP", "mAP50", "mAP75",
        "precision", "recall", "f1", "tp", "fp", "fn", "latency_mean_ms", "fps",
        "vram_peak_gb", "ram_maxrss_mb", "weights_mb", "train_wall_s", "best_epoch",
    ]
    with (FIG_DIR / "phase23_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c) for c in cols})


def contact_sheet(run_name: str, label: str, meta: dict[str, Any], out_path: Path) -> dict[str, Any]:
    """Build a 6x2 contact sheet for the 12 images per category."""
    run_dir = VIS / run_name
    if not run_dir.is_dir():
        return {"run": run_name, "missing": True}
    # Each category is a subdirectory containing up to 12 validation images.
    groups: dict[str, list[Path]] = {}
    for cat_dir in sorted(p for p in run_dir.iterdir() if p.is_dir()):
        imgs = sorted(cat_dir.glob("*.jpg"))[:2]
        if imgs:
            groups[cat_dir.name] = imgs

    thumbs: list[tuple[str, Image.Image]] = []
    for cat in sorted(groups):
        imgs = groups[cat][:12]
        for p in imgs:
            try:
                im = Image.open(p).convert("RGB")
                im = ImageOps.exif_transpose(im)
                im.thumbnail((320, 240))
                if im.size != (320, 240):
                    bg = Image.new("RGB", (320, 240), "white")
                    bg.paste(im, ((320 - im.width) // 2, (240 - im.height) // 2))
                    im = bg
            except Exception:
                im = Image.new("RGB", (320, 240), "gray")
            thumbs.append((cat, im))

    cols, rows_n = 6, 2
    sheet = Image.new("RGB", (cols * 320, 260 + rows_n * 240), "white")
    draw = ImageDraw.Draw(sheet)
    title = f'{label} | val | conf 0.25 | {meta.get("eval_json", "")}'
    draw.text((10, 8), title, fill="black")
    y0 = 40
    for idx, (cat, im) in enumerate(thumbs[:cols * rows_n]):
        r, c = divmod(idx, cols)
        x, y = c * 320, y0 + r * 240
        sheet.paste(im, (x, y))
        draw.rectangle([x, y, x + 319, y + 239], outline="black")
        draw.text((x + 4, y + 2), cat, fill="black")
    sheet.save(out_path, quality=90)

    return {
        "run": run_name,
        "category_counts": {k: len(v) for k, v in sorted(groups.items())},
        "images_in_contact_sheets": len(thumbs[: cols * rows_n]),
        "contact_sheet": str(out_path.relative_to(ROOT)),
        "missing": False,
    }


def make_visualization_manifest(a: dict[str, Any]) -> None:
    # Include all validation visualization dirs, plus the non-official sanity check.
    dirs = sorted([p for p in VIS.iterdir() if p.is_dir()], key=lambda p: p.name)
    entries = []
    for p in dirs:
        run = p.name
        # metadata comes from the eval JSON if available; otherwise from the folder name.
        eval_json = None
        for cand in sorted((ROOT / "experiments" / "results").glob("*_eval.json")):
            try:
                d = json.loads(cand.read_text(encoding="utf-8"))
            except Exception:
                continue
            if d.get("experiment") in (run, run.lower()):
                eval_json = cand.name
                break
        if eval_json is None:
            # cf003_last_check is a non-official sanity check.
            if run == "cf003_last_check":
                eval_json = "cf003_retinanet_r50_fpn_eval.json"
        out = p / "contact_sheet.jpg"
        entry = contact_sheet(run, run, {"eval_json": eval_json or ""}, out)
        entry.update(
            {
                "model": run,
                "experiment": run,
                "eval_json": eval_json,
                "split": "validation",
                "score_threshold": 0.25,
                "iou_threshold": 0.5,
                "official": run not in {"cf003_last_check"},
                "note": (
                    "Non-official sanity check; superseded by cf003_retinanet_r50_fpn_eval.json."
                    if run == "cf003_last_check"
                    else "Validation-only contact sheet; test split not used."
                ),
            }
        )
        entries.append(entry)

    manifest = {
        "generated_at_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "note": (
            "Every contact sheet is built from validation images only. "
            "cf003_last_check is not used for selection."
        ),
        "visualizations": entries,
        "official_models": [m["id"] for m in a["models"] if m["evaluation"]],
    }
    (VIS / "visualizations_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main() -> None:
    rows = model_metrics()
    plot_metrics(rows)
    plot_training_time(rows)
    plot_speed(rows)
    plot_resources(rows)
    plot_pilot_confirmation(rows)
    plot_curves()
    write_metrics_csv(rows)
    a = json.loads(AUDIT.read_text(encoding="utf-8"))
    make_visualization_manifest(a)
    print(f"figures: {len(list(FIG_DIR.glob('*.png')))} png")
    print(f"metrics csv: {len(rows)} rows")
    print(f"visualization dirs: {len(list(VIS.iterdir()) if VIS.exists() else [])}")


if __name__ == "__main__":
    main()