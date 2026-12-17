"""Run an Ultralytics pilot (YOLO or RT-DETR) and record metrics/VRAM.

The script is deliberately explicit: it does not tune anything on the test split.
It writes a JSON result next to the config in experiments/results/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise SystemExit(f"config is not a mapping: {path}")
    return cfg


def _gpu() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return {"nvidia_smi": out}
    except Exception as exc:  # pragma: no cover - hardware optional
        return {"error": str(exc)}


def _vram_gb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    except Exception:
        pass
    return None


def _metric(payload: dict, key: str, default: float | None = None) -> float | None:
    try:
        value = payload[key]
        return None if value is None else float(value)
    except Exception:
        pass
    try:
        value = getattr(payload, key, None)
        return None if value is None else float(value)
    except Exception:
        return default


def _sha256(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except Exception:
        return None


def _list_checkpoints(save_dir: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for name in ("best.pt", "last.pt"):
        path = save_dir / "weights" / name
        if path.exists():
            out[name] = {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
    return out


def _dataset_lists_sha256() -> str:
    root = ROOT / "data/datasets/splits/lists/person_combined"
    digest = hashlib.sha256()
    for name in ("train.txt", "val.txt", "test.txt"):
        digest.update(name.encode())
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


def _git_head() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def _read_results_csv(path: Path) -> dict[str, float]:
    """Return the last row of Ultralytics results.csv, with numeric values only."""
    import csv

    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {}
    out: dict[str, float] = {}
    for key, value in rows[-1].items():
        try:
            out[key.strip()] = float(value)
        except (TypeError, ValueError):
            continue
    return out


def run(cfg_path: Path) -> dict:
    cfg = _load_config(cfg_path)
    name = cfg.get("name") or cfg_path.stem
    data_value = cfg.get("data", "data/datasets/derived/person_combined/dataset.yaml")
    data = str(Path(data_value).resolve() if not Path(data_value).is_absolute() else Path(data_value))
    model = str(cfg.get("model", "yolov8n.pt"))
    epochs = int(cfg.get("epochs", 5))
    batch = int(cfg.get("batch", 8))
    imgsz = int(cfg.get("imgsz", 640))
    device = cfg.get("device", "0" if _cuda_available() else "cpu")
    seed = int(cfg.get("seed", 42))
    project_value = cfg.get("project", "runs/experiments")
    project = str(Path(project_value).resolve() if not Path(project_value).is_absolute() else Path(project_value))
    workers = int(cfg.get("workers", 8))
    amp = bool(cfg.get("amp", True))
    pretrained = bool(cfg.get("pretrained", True))
    exist_ok = bool(cfg.get("exist_ok", True))

    result = {
        "experiment": name,
        "config_file": str(cfg_path),
        "config": cfg,
        "data": data,
        "config_sha256": _sha256(cfg_path),
        "git_commit": _git_head(),
        "dataset_lists_sha256": _dataset_lists_sha256(),
        "initial_weights": {
            "model": model,
            "pretrained": pretrained,
            "note": "COCO/RGB pretraining is initialization only; final model is trained on thermal data",
        },
        "validation": {
            "split": "val",
            "data_yaml": data,
            "imgsz": imgsz,
            "batch": batch,
            "metric": "Ultralytics validation box metrics (mAP50, mAP50-95)",
        },
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "platform": platform.platform(),
        "gpu_before": _gpu(),
        "vram_peak_gb": None,
        "status": "running",
    }
    started = time.time()
    try:
        import torch
        import ultralytics

        from ultralytics import RTDETR, YOLO

        result["env"] = {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torchvision": getattr(__import__("torchvision"), "__version__", None),
            "ultralytics": ultralytics.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
        # Ultralytics resolves list entries relative to the CWD, so run from the
        # repository root and pass the dataset YAML/entries as repo-relative paths.
        os.chdir(ROOT)
        model_obj = RTDETR(model) if "rtdetr" in model.lower() else YOLO(model)
        train_kwargs = dict(
            data=data,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            seed=seed,
            project=project,
            name=name,
            exist_ok=exist_ok,
            workers=workers,
            amp=amp,
            pretrained=pretrained,
            verbose=True,
        )
        # Optional extras from the config (e.g. mosaic, close_mosaic, optimizer).
        for key in (
            "mosaic",
            "close_mosaic",
            "fliplr",
            "scale",
            "translate",
            "hsv_v",
            "optimizer",
            "lr0",
            "cos_lr",
            "patience",
        ):
            if key in cfg:
                train_kwargs[key] = cfg[key]
        metrics = model_obj.train(**train_kwargs)
        elapsed = time.time() - started
        result["status"] = "ok"
        result["wall_time_s"] = round(elapsed, 1)
        result["vram_peak_gb"] = _vram_gb()
        result["gpu_after"] = _gpu()

        box = getattr(metrics, "box", metrics)
        result["metrics"] = {
            "map50": _metric(box, "map50"),
            "map50_95": _metric(box, "map50_95"),
            "precision": _metric(box, "mp"),
            "recall": _metric(box, "mr"),
            "fitness": _metric(box, "fitness"),
            "best_epoch": getattr(metrics, "best_epoch", None),
        }
        result["save_dir"] = str(getattr(metrics, "save_dir", Path(project) / name))
        result["checkpoint_dir"] = str(Path(result["save_dir"]) / "weights")
        result["checkpoints"] = _list_checkpoints(Path(result["save_dir"]))
        csv = Path(result["save_dir"]) / "results.csv"
        result["results_csv"] = str(csv) if csv.exists() else None
        result["logs"] = str(Path(result["save_dir"]) / "train.log")

        # Ultralytics exposes a DetMetrics object in recent versions, but the
        # final metrics are always in results.csv.  Fill any missing field from
        # that row so the JSON is usable without guessing.
        csv_metrics = _read_results_csv(csv)
        csv_fields = {
            "precision": "metrics/precision(B)",
            "recall": "metrics/recall(B)",
            "map50": "metrics/mAP50(B)",
            "map50_95": "metrics/mAP50-95(B)",
        }
        for field, csv_key in csv_fields.items():
            if result["metrics"].get(field) is None and csv_metrics.get(csv_key) is not None:
                result["metrics"][field] = csv_metrics[csv_key]
        if epochs == 1 and result["metrics"].get("best_epoch") is None:
            result["metrics"]["best_epoch"] = 1
    except Exception as exc:
        elapsed = time.time() - started
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {str(exc)[:2000]}"
        result["wall_time_s"] = round(elapsed, 1)
        full_traceback = _format_exception(exc)
        result["traceback"] = (
            full_traceback[:4000]
            + ("\n\n... [truncated; full traceback available in the process log]" if len(full_traceback) > 4000 else "")
        )

    out_dir = ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}.json"
    with out.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False, default=str)
    summary = {
        "experiment": result["experiment"],
        "status": result["status"],
        "wall_time_s": result.get("wall_time_s"),
        "vram_peak_gb": result.get("vram_peak_gb"),
        "metrics": result.get("metrics"),
        "best_epoch": result.get("metrics", {}).get("best_epoch") if result.get("metrics") else None,
        "save_dir": result.get("save_dir"),
        "results_csv": result.get("results_csv"),
        "error": result.get("error"),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    if result["status"] == "error":
        print(f"Full result JSON: {out}")
    return result


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


def _format_exception(exc: BaseException) -> str:
    import traceback

    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    cfg_path = args.config.resolve()
    cfg = _load_config(cfg_path)
    overrides = {
        "data": str(args.data.resolve()) if args.data else None,
        "epochs": args.epochs,
        "batch": args.batch,
        "device": args.device,
        "imgsz": args.imgsz,
        "name": args.name,
    }
    for key, value in overrides.items():
        if value is not None:
            cfg[key] = value
    if args.name:
        cfg["name"] = args.name
    tmp = cfg_path.with_name(f"{cfg_path.stem}_override.yaml")
    tmp.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    # Keep the override: the result JSON records this exact path, so the
    # effective configuration (including programmatic overrides) is reproducible.
    run(tmp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())