#!/usr/bin/env python3
"""Evaluate a trained detector on the person_combined validation split.

Supports both runners:
  * ultralytics: YOLO checkpoints (YOLO26n/YOLO11n)
  * torchvision: state_dict checkpoints (Faster R-CNN / RetinaNet)

By default the script is validation-only and refuses the test split.  It writes a JSON report with
mAP@0.5/0.5:0.95, P/R/F1 at score 0.25 / IoU 0.5, TP/FP/FN, latency/FPS,
VRAM/RAM and checkpoint metadata, plus annotated visualizations for TP/FP/FN,
small/distant persons, edge/occlusion proxies and difficult thermal backgrounds.

For the separately approved PHASE 2.4.1/2.4.2 final test evaluations, pass
`--allow-test-split --phase 2.4.1` or `--phase 2.4.2`.  With `--save-predictions`
it also writes per-image predictions (operating-threshold and, for YOLO, the
low-confidence mAP pass).  The default behaviour is unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent / "experiments"))

from train_torchvision_detection import (  # noqa: E402
    YOLOImageDataset,
    _collate,
    _dataset_records,
    _precision_recall_at_threshold,
    _sha256,
    build_model,
)


def _load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise SystemExit(f"config is not a mapping: {path}")
    return cfg


def _letterbox_params(w: int, h: int, imgsz: int) -> tuple[float, int, int]:
    scale = min(imgsz / w, imgsz / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    left = (imgsz - nw) // 2
    top = (imgsz - nh) // 2
    return scale, left, top


def _inverse_boxes(boxes: torch.Tensor, w: int, h: int, imgsz: int) -> torch.Tensor:
    if boxes.numel() == 0:
        return boxes
    scale, left, top = _letterbox_params(w, h, imgsz)
    out = boxes.clone()
    out[:, 0::2] = (out[:, 0::2] - left) / scale
    out[:, 1::2] = (out[:, 1::2] - top) / scale
    out[:, 0::2].clamp_(0, w)
    out[:, 1::2].clamp_(0, h)
    return out


def _match_image(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    pred_labels: np.ndarray,
    gt_boxes: np.ndarray,
    gt_labels: np.ndarray,
    iou_threshold: float = 0.5,
    score_threshold: float = 0.25,
):
    """Greedy one-class matching; returns per-pred status and counts."""
    keep = pred_scores >= score_threshold
    boxes = pred_boxes[keep]
    scores = pred_scores[keep]
    labels = pred_labels[keep]
    order = np.argsort(-scores)
    boxes, scores, labels = boxes[order], scores[order], labels[order]
    matched_gt = np.zeros(len(gt_boxes), dtype=bool)
    matched_pred = np.zeros(len(boxes), dtype=bool)
    tp = fp = fn = 0
    for i, (box, label) in enumerate(zip(boxes, labels)):
        best_iou, best_j = 0.0, -1
        for j, (gb, gl) in enumerate(zip(gt_boxes, gt_labels)):
            if gl != 1 or matched_gt[j]:
                continue
            ix1, iy1 = max(box[0], gb[0]), max(box[1], gb[1])
            ix2, iy2 = min(box[2], gb[2]), min(box[3], gb[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area1 = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
            area2 = max(0.0, gb[2] - gb[0]) * max(0.0, gb[3] - gb[1])
            union = area1 + area2 - inter
            iou = inter / union if union > 0 else 0.0
            if iou >= iou_threshold and iou > best_iou:
                best_iou, best_j = iou, j
        if best_j >= 0:
            matched_gt[best_j] = True
            matched_pred[i] = True
            tp += 1
        else:
            fp += 1
    fn = int((~matched_gt).sum())
    return {
        "boxes": boxes,
        "scores": scores,
        "labels": labels,
        "matched_pred": matched_pred,
        "matched_gt": matched_gt,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _metrics(
    preds_map: list[dict],
    targets: list[dict],
    preds_pr: list[dict] | None = None,
    pr_score_threshold: float = 0.25,
) -> dict:
    from torchmetrics.detection import MeanAveragePrecision

    pr = _precision_recall_at_threshold(preds_map if preds_pr is None else preds_pr, targets, 0.5, pr_score_threshold)
    metric = MeanAveragePrecision(iou_type="bbox")
    metric.update(preds_map, targets)
    result = metric.compute()
    return {
        "map": float(result.get("map", float("nan"))),
        "map_50": float(result.get("map_50", float("nan"))),
        "map_75": float(result.get("map_75", float("nan"))),
        **pr,
    }


def _draw_image(img_path: Path, match: dict, out_path: Path, max_side: int = 1400) -> None:
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    if max(max(w, h) > max_side, 1):
        scale = max_side / max(w, h)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
        w, h = img.size
    draw = ImageDraw.Draw(img)
    # GT first (green); unmatched GT is orange (FN proxy).
    for box, is_fn in zip(match["_gt_boxes"], match["_gt_matched"] == False):  # noqa: E712
        color = (255, 140, 0) if is_fn else (0, 220, 0)
        draw.rectangle([box[0], box[1], box[2], box[3]], outline=color, width=3)
        draw.text((box[0] + 4, max(0, box[1] - 14)), "GT", fill=color)
    for box, score, ok in zip(match["boxes"], match["scores"], match["matched_pred"]):
        color = (0, 120, 255) if ok else (255, 0, 0)
        draw.rectangle([box[0], box[1], box[2], box[3]], outline=color, width=2)
        draw.text((box[0] + 3, box[1] + 3), f"p={score:.2f}", fill=color)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, quality=90)


def _visualize(
    records: list[tuple[Path, Path]],
    preds: list[dict],
    targets: list[dict],
    out_dir: Path,
    max_per_category: int = 12,
) -> dict:
    """Save selected TP/FP/FN and hard-case visualizations from val predictions."""
    cats = {
        "tp": [],
        "fp": [],
        "fn": [],
        "small_distant": [],
        "edge_occluded_proxy": [],
        "difficult_thermal_background": [],
    }
    counts = {k: 0 for k in cats}
    meta_rows = []
    for idx, ((img_path, label_path), pred, target) in enumerate(zip(records, preds, targets)):
        gt_boxes = target["boxes"].detach().cpu().numpy()
        gt_labels = target["labels"].detach().cpu().numpy()
        if gt_boxes.ndim == 1:
            gt_boxes = gt_boxes.reshape(1, -1) if gt_boxes.size else np.empty((0, 4), dtype=np.float32)
        if gt_boxes.shape[0] == 0:
            gt_boxes = np.empty((0, 4), dtype=np.float32)
        match = _match_image(
            pred["boxes"].detach().cpu().numpy(),
            pred["scores"].detach().cpu().numpy(),
            pred["labels"].detach().cpu().numpy(),
            gt_boxes,
            gt_labels,
        )
        # Attach GT info needed by _draw_image; keep the public pred/target dicts clean.
        match["_gt_boxes"] = gt_boxes
        match["_gt_matched"] = match["matched_gt"]
        w, h = Image.open(img_path).size
        areas = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
        small = bool(np.any(areas < 0.02 * w * h) or np.any((gt_boxes[:, 2] - gt_boxes[:, 0] < 32) & (gt_boxes[:, 3] - gt_boxes[:, 1] < 32)))
        edge = False
        if gt_boxes.shape[0] > 0:
            touches = (
                (gt_boxes[:, 0] <= 1).astype(int)
                + (gt_boxes[:, 2] >= w - 1).astype(int)
                + (gt_boxes[:, 1] <= 1).astype(int)
                + (gt_boxes[:, 3] >= h - 1).astype(int)
            )
            edge = bool(np.any(touches >= 2))
        # Thermal contrast proxy: low-contrast image is harder to separate from background.
        gray = np.asarray(Image.open(img_path).convert("L"), dtype=np.float32)
        difficult_bg = bool(gray.std() < 18.0)
        candidates = []
        if match["tp"] > 0:
            candidates.append("tp")
        if match["fp"] > 0:
            candidates.append("fp")
        if match["fn"] > 0:
            candidates.append("fn")
        if small:
            candidates.append("small_distant")
        if edge:
            candidates.append("edge_occluded_proxy")
        if difficult_bg and (match["fp"] > 0 or match["fn"] > 0):
            candidates.append("difficult_thermal_background")
        for cat in candidates:
            if counts[cat] >= max_per_category:
                continue
            out_path = out_dir / cat / f"{idx:04d}_{img_path.stem}.jpg"
            _draw_image(img_path, match, out_path)
            counts[cat] += 1
            meta_rows.append({"index": idx, "image": str(img_path), "category": cat, "output": str(out_path)})
        if all(counts[k] >= max_per_category for k in cats):
            break
    summary = {
        "criteria": {
            "tp": "at least one matched GT at IoU 0.5 / score 0.25",
            "fp": "at least one unmatched prediction",
            "fn": "at least one unmatched GT",
            "small_distant": "GT area < 2% of image or both box sides < 32 px",
            "edge_occluded_proxy": "at least two GT boxes touch an image border (proxy; no occlusion mask in data)",
            "difficult_thermal_background": "grayscale std < 18 and at least one FP/FN",
        },
        "max_per_category": max_per_category,
        "counts": counts,
        "images": meta_rows,
    }
    (out_dir / "visualizations_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def _tensor_list(t: torch.Tensor) -> list:
    return t.detach().cpu().tolist()


def _save_predictions(
    path: Path,
    records: list[tuple[Path, Path]],
    preds: list[dict],
    map_preds: list[dict],
    targets: list[dict],
    result: dict,
) -> None:
    """Save per-image predictions/targets as a reproducible JSON artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    score_threshold = float(result.get("score_threshold", 0.25))
    entries = []
    for idx, ((img_path, label_path), pred, map_pred, target) in enumerate(
        zip(records, preds, map_preds, targets)
    ):
        keep = pred["scores"] >= score_threshold
        entry = {
            "index": idx,
            "image": str(img_path),
            "label": str(label_path),
            "predictions": {
                "boxes": _tensor_list(pred["boxes"][keep]),
                "scores": _tensor_list(pred["scores"][keep]),
                "labels": _tensor_list(pred["labels"][keep]),
            },
            "map_predictions": {
                "boxes": _tensor_list(map_pred["boxes"]),
                "scores": _tensor_list(map_pred["scores"]),
                "labels": _tensor_list(map_pred["labels"]),
            },
            "targets": {
                "boxes": _tensor_list(target["boxes"]),
                "labels": _tensor_list(target["labels"]),
            },
        }
        entries.append(entry)
    payload = {
        "meta": {
            "phase": result.get("phase"),
            "split": result.get("split"),
            "images_evaluated": result.get("images_evaluated"),
            "imgsz": result.get("imgsz"),
            "batch": result.get("batch"),
            "score_threshold": result.get("score_threshold"),
            "iou_threshold": result.get("iou_threshold"),
            "map_score_threshold": result.get("metrics", {}).get("map_score_threshold"),
            "map_score_source": result.get("metrics", {}).get("map_score_source"),
            "pr_score_threshold": result.get("metrics", {}).get("pr_score_threshold"),
            "detection_defaults": result.get("detection_defaults"),
            "config_sha256": result.get("config_sha256"),
            "weights_sha256": result.get("weights_sha256"),
        },
        "predictions": entries,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def evaluate(
    impl: str,
    cfg_path: Path,
    weights: Path,
    split: str,
    out_json: Path,
    viz_dir: Path,
    limit: int | None,
    score_threshold: float,
    iou_threshold: float,
    device: str,
    batch: int | None,
    workers: int | None,
    viz: bool,
    phase: str = "2.4",
    allow_test_split: bool = False,
    save_predictions: bool = False,
    predictions_out: Path | None = None,
) -> dict:
    cfg = _load_config(cfg_path)
    imgsz = int(cfg.get("imgsz", 640))
    if batch is None:
        batch = int(cfg.get("batch", 2))
    if workers is None:
        workers = int(cfg.get("workers", 4))
    map_score_threshold = min(0.001, score_threshold)
    if limit is not None:
        # Limit applies after dataset construction, before the loader loop.
        pass

    records = _dataset_records(split, ROOT)
    if limit is not None:
        records = records[:limit]
    if not records:
        raise RuntimeError(f"no records for split {split}")

    detection_defaults: dict = {}
    if impl == "ultralytics":
        from ultralytics import YOLO

        model = YOLO(str(weights))
        model.model.eval()
        args = model.args if isinstance(model.args, dict) else vars(model.args)
        detection_defaults = {
            "max_det": args.get("max_det"),
            "agnostic_nms": args.get("agnostic_nms"),
            "classes": args.get("classes"),
        }
        paths = [str(p) for p, _ in records]
        # Warmup, then timed inference in bounded batches. A generator/list stream
        # with all 1596 paths preallocates a full CUDA batch and OOMs on the 8 GB card.
        warmup_paths = paths[: min(3, len(paths))]
        model.predict(source=warmup_paths, imgsz=imgsz, conf=score_threshold, iou=iou_threshold,
                     device=device, verbose=False, batch=int(batch))
        torch.cuda.reset_peak_memory_stats()
        preds: list[dict] = []
        targets: list[dict] = []
        map_preds: list[dict] = []
        times: list[float] = []
        started = time.time()
        map_score_threshold = min(0.001, score_threshold)
        for start in range(0, len(paths), int(batch)):
            chunk = paths[start:start + int(batch)]
            t0 = time.time()
            results = model.predict(source=chunk, imgsz=imgsz, conf=score_threshold, iou=iou_threshold,
                                    device=device, verbose=False)
            if not isinstance(results, list):
                results = [results]
            elapsed = max(time.time() - t0, 1e-9)
            # Low-confidence pass for mAP: NMS at the operating threshold would
            # suppress low-score boxes and make mAP inconsistent with Ultralytics.
            low_results = model.predict(source=chunk, imgsz=imgsz, conf=map_score_threshold,
                                        iou=iou_threshold, device=device, verbose=False)
            if not isinstance(low_results, list):
                low_results = [low_results]
            for offset, (result, low_result) in enumerate(zip(results, low_results)):
                idx = start + offset
                if idx >= len(paths):
                    break
                times.append(elapsed / len(chunk))
                boxes = result.boxes.xyxy.detach().cpu().numpy() if result.boxes is not None else np.empty((0, 4))
                scores = result.boxes.conf.detach().cpu().numpy() if result.boxes is not None else np.empty((0,))
                labels = result.boxes.cls.detach().cpu().numpy() if result.boxes is not None else np.empty((0,))
                # Ultralytics uses class 0 for person in this one-class dataset.
                if len(labels):
                    labels = (labels + 1).astype(np.int64)
                preds.append({"boxes": torch.from_numpy(boxes), "scores": torch.from_numpy(scores),
                              "labels": torch.from_numpy(labels)})
                lboxes = low_result.boxes.xyxy.detach().cpu().numpy() if low_result.boxes is not None else np.empty((0, 4))
                lscores = low_result.boxes.conf.detach().cpu().numpy() if low_result.boxes is not None else np.empty((0,))
                llabels = low_result.boxes.cls.detach().cpu().numpy() if low_result.boxes is not None else np.empty((0,))
                if len(llabels):
                    llabels = (llabels + 1).astype(np.int64)
                map_preds.append({"boxes": torch.from_numpy(lboxes), "scores": torch.from_numpy(lscores),
                                 "labels": torch.from_numpy(llabels)})
                img_path, label_path = records[idx]
                gt_boxes, gt_labels = _read_original_targets(label_path, img_path)
                targets.append({"boxes": torch.from_numpy(gt_boxes), "labels": torch.from_numpy(gt_labels)})
        wall = time.time() - started
        latency = {"mean_ms": round(1000 * float(np.mean(times)), 2), "p95_ms": round(1000 * float(np.percentile(times, 95)), 2),
                   "min_ms": round(1000 * float(np.min(times)), 2)}
        fps = round(len(preds) / wall, 2) if wall > 0 else None
        vram = round(torch.cuda.max_memory_allocated() / 1024**3, 2) if torch.cuda.is_available() else None
    elif impl == "torchvision":
        model = build_model(str(cfg.get("model", "fasterrcnn_resnet50_fpn_v2")), int(cfg.get("num_classes", 2)))
        payload = torch.load(weights, map_location="cpu")
        state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
        model.load_state_dict(state)
        device_arg = str(device).lower()
        # "0" is a valid Ultralytics device string but not a torch.device string.
        if device_arg in {"0", "cuda", "gpu"} and torch.cuda.is_available():
            device_obj = torch.device("cuda:0")
        elif device_arg == "0":
            device_obj = torch.device("cpu")
        else:
            device_obj = torch.device(
                "cpu" if device_arg == "cpu" or not torch.cuda.is_available() else device_arg
            )
        model.to(device_obj).eval()
        detection_defaults = {
            "score_thresh": float(getattr(model, "score_thresh", 0.05)),
            "detections_per_img": int(getattr(model, "detections_per_img", 300)),
            "nms_thresh": float(getattr(model, "nms_thresh", 0.5)),
        }
        ds = YOLOImageDataset(split, imgsz=imgsz, augment=False)
        ds.records = records
        preds: list[dict] = []
        targets: list[dict] = []
        times: list[float] = []
        started = time.time()
        torch.cuda.reset_peak_memory_stats()
        use_amp = device_obj.type == "cuda"
        preds, targets, times = _torchvision_eval_aligned(
            model, ds, records, device_obj, use_amp, batch, workers, imgsz
        )
        map_preds = preds
        wall = time.time() - started
        # Re-time only inference after data loading, using the aligned helper's timings.
        latency = {"mean_ms": round(1000 * float(np.mean(times)), 2) if times else None,
                   "p95_ms": round(1000 * float(np.percentile(times, 95)), 2) if times else None,
                   "min_ms": round(1000 * float(np.min(times)), 2) if times else None}
        fps = round(len(preds) / wall, 2) if wall > 0 else None
        vram = round(torch.cuda.max_memory_allocated() / 1024**3, 2) if torch.cuda.is_available() else None
    else:
        raise SystemExit(f"unsupported impl: {impl}")

    metrics = _metrics(map_preds, targets, preds, score_threshold)
    # mAP source differs by runner: YOLO gets an explicit 0.001 low-confidence
    # pass; torchvision uses the model's native score/detection defaults.
    if impl == "ultralytics":
        metrics["map_score_threshold"] = 0.001
        metrics["map_score_source"] = "low_confidence_pass"
    else:
        metrics["map_score_threshold"] = 0.05
        metrics["map_score_source"] = "model_default"
    metrics["pr_score_threshold"] = score_threshold
    result = {
        "experiment": cfg.get("name") or cfg_path.stem,
        "impl": impl,
        "config_file": str(cfg_path),
        "config_sha256": _sha256(cfg_path),
        "weights": str(weights),
        "weights_sha256": _sha256(weights),
        "weights_bytes": weights.stat().st_size,
        "split": split,
        "images_evaluated": len(preds),
        "imgsz": imgsz,
        "batch": batch,
        "score_threshold": score_threshold,
        "iou_threshold": iou_threshold,
        "metrics": metrics,
        "latency": latency,
        "fps": fps,
        "vram_peak_gb": vram,
        "ram_maxrss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "wall_time_s": round(wall, 1),
        "phase": phase,
        "allow_test_split": allow_test_split,
        "detection_defaults": detection_defaults,
        "visualizations": str(viz_dir) if viz else None,
        "status": "ok",
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    if save_predictions:
        if predictions_out is None:
            predictions_out = out_json.with_suffix(".predictions.json")
        _save_predictions(predictions_out, records, preds, map_preds, targets, result)
        result["predictions_file"] = str(predictions_out)
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    if viz:
        summary = _visualize(records, preds, targets, viz_dir)
        result["visualizations_summary"] = summary
        out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def _read_original_targets(label_path: Path, img_path: Path) -> tuple[np.ndarray, np.ndarray]:
    boxes, labels = [], []
    if not label_path.exists():
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.int64)
    with Image.open(img_path) as im:
        w, h = im.size
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cls = int(float(parts[0]))
            cx, cy, bw, bh = (float(x) for x in parts[1:5])
        except ValueError:
            continue
        if cls != 0:
            continue
        # YOLO labels are normalized cx,cy,w,h; convert to absolute xyxy.
        x1 = (cx - bw / 2) * w
        y1 = (cy - bh / 2) * h
        x2 = (cx + bw / 2) * w
        y2 = (cy + bh / 2) * h
        boxes.append([x1, y1, x2, y2])
        labels.append(1)
    return np.asarray(boxes, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def _torchvision_eval_aligned(model, ds, records, device, use_amp, batch, workers, imgsz):
    """Aligned torchvision eval with original-coordinate boxes and timings."""
    from PIL import Image

    preds: list[dict] = []
    targets: list[dict] = []
    times: list[float] = []
    loader = torch.utils.data.DataLoader(
        ds, batch_size=batch, shuffle=False, num_workers=max(1, workers // 2),
        collate_fn=_collate, pin_memory=device.type == "cuda",
    )
    started = time.time()
    with torch.no_grad():
        for batch_idx, (images, targets_batch) in enumerate(loader):
            t0 = time.time()
            images = [image.to(device, non_blocking=True) for image in images]
            with torch.amp.autocast(device.type, enabled=use_amp):
                outputs = model(images)
            times.append(time.time() - t0)
            start = batch_idx * batch
            for output, _, k in zip(outputs, targets_batch, range(len(images))):
                img_path, label_path = records[start + k]
                with Image.open(img_path) as im:
                    w, h = im.size
                # Predictions are inverse-letterboxed and clipped to image bounds.
                pb = _inverse_boxes(output["boxes"].detach().cpu(), w, h, imgsz)
                # GT must come from the original annotations, not the letterboxed
                # dataset target.  The old path clamped GT with _inverse_boxes,
                # which changed boxes for partially out-of-frame persons.
                gt_boxes, gt_labels = _read_original_targets(label_path, img_path)
                preds.append({
                    "boxes": pb,
                    "scores": output["scores"].detach().cpu(),
                    "labels": output["labels"].detach().cpu(),
                })
                targets.append({
                    "boxes": torch.from_numpy(gt_boxes),
                    "labels": torch.from_numpy(gt_labels),
                })
    wall = time.time() - started
    # Return timings per image for reporting; the caller only needs a list.
    return preds, targets, times


def _test_split_phase_allowed(phase: str) -> bool:
    """Test split is authorized only for the approved finalist phases."""
    return phase in {"2.4.1", "2.4.2"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--impl", required=True, choices=["ultralytics", "torchvision"])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--allow-test-split", action="store_true")
    parser.add_argument("--phase", default="2.4")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--viz-dir", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--score-threshold", type=float, default=0.25)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--no-viz", action="store_true")
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--predictions-out", type=Path, default=None)
    args = parser.parse_args()
    if args.split == "test":
        if not args.allow_test_split or not _test_split_phase_allowed(args.phase):
            raise SystemExit(
                "test split is allowed only for PHASE 2.4.1/2.4.2 with --allow-test-split"
            )
    name = args.config.stem
    out = args.out or (ROOT / "experiments/results" / f"{name}_eval.json")
    viz = args.viz_dir or (ROOT / "experiments/visualizations" / name)
    evaluate(
        args.impl, args.config, args.weights, args.split, out, viz, args.limit,
        args.score_threshold, args.iou_threshold, args.device, args.batch, args.workers,
        not args.no_viz,
        args.phase,
        args.allow_test_split,
        args.save_predictions,
        args.predictions_out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())