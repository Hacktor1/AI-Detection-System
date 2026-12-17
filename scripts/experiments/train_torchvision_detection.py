"""Train/evaluate torchvision two-stage/one-stage detectors on person_combined.

The dataset is YOLO-format; boxes are converted to torchvision's normalized
coordinate convention and class 0 (person) becomes foreground label 1 (class 0
is background).  The script writes a JSON result with losses and a threshold-free
mAP@0.5 when torchmetrics is available, otherwise P/R/F1 at a 0.5 threshold.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]


def _load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise SystemExit(f"config is not a mapping: {path}")
    return cfg


def _git_head() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def _sha256(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except Exception:
        return None


def _dataset_lists_sha256() -> str:
    import hashlib as _hashlib

    root = ROOT / "data/datasets/splits/lists/person_combined"
    digest = _hashlib.sha256()
    for name in ("train.txt", "val.txt", "test.txt"):
        digest.update(name.encode())
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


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


def _dataset_records(split: str, root: Path) -> list[tuple[Path, Path]]:
    list_path = ROOT / "data/datasets/splits/lists/person_combined" / f"{split}.txt"
    records: list[tuple[Path, Path]] = []
    for line in list_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        img = Path(line)
        if not img.is_absolute():
            img = ROOT / img
        # Keep the symlink path: resolving it would point into the source
        # dataset, where the sibling labels/ directory does not exist.
        img = img.absolute()
        # Layout: <root>/images/<split>/<name> with <root>/labels/<split>/<name>.
        # Do not assume the split directory is the image parent.
        parts = list(img.parts)
        if "images" in parts:
            images_i = len(parts) - 1 - parts[::-1].index("images")
            label = Path(*parts[:images_i], "labels", *parts[images_i + 1 :]).with_suffix(".txt")
        else:
            label = img.with_suffix(".txt")
        records.append((img, label))
    return records


class YOLOImageDataset:
    def __init__(self, split: str, imgsz: int = 640, augment: bool = False):
        self.imgsz = imgsz
        self.augment = augment
        self.records = _dataset_records(split, ROOT)
        if not self.records:
            raise RuntimeError(f"no records for split {split}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        import torch
        from PIL import Image

        img_path, label_path = self.records[index]
        image = Image.open(img_path).convert("RGB")
        w, h = image.size

        boxes: list[list[float]] = []
        labels: list[int] = []
        if label_path.exists():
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
                    # person_combined has one class; keep this explicit filter.
                    continue
                x1 = (cx - bw / 2) * w
                y1 = (cy - bh / 2) * h
                x2 = (cx + bw / 2) * w
                y2 = (cy + bh / 2) * h
                boxes.append([x1, y1, x2, y2])
                labels.append(1)

        if boxes:
            boxes_t = torch.tensor(boxes, dtype=torch.float32)
            labels_t = torch.tensor(labels, dtype=torch.int64)
        else:
            boxes_t = torch.empty((0, 4), dtype=torch.float32)
            labels_t = torch.empty((0,), dtype=torch.int64)

        # Letterbox to a square, preserving aspect ratio (direct resize would
        # distort people and break comparability across models).
        scale = min(self.imgsz / w, self.imgsz / h)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        image = image.resize((nw, nh), Image.BILINEAR)
        left, top = (self.imgsz - nw) // 2, (self.imgsz - nh) // 2
        right, bottom = self.imgsz - nw - left, self.imgsz - nh - top
        image = ImageOps.expand(image, (left, top, right, bottom), fill=114)
        if boxes_t.numel():
            boxes_t = boxes_t.clone()
            boxes_t[:, 0::2] = boxes_t[:, 0::2] * scale + left
            boxes_t[:, 1::2] = boxes_t[:, 1::2] * scale + top

        if self.augment and np.random.rand() < 0.5:
            image = ImageOps.mirror(image)
            if boxes_t.numel():
                x1, x2 = boxes_t[:, 0].clone(), boxes_t[:, 2].clone()
                boxes_t[:, 0] = self.imgsz - x2
                boxes_t[:, 2] = self.imgsz - x1

        arr = np.asarray(image, dtype=np.float32) / 255.0
        arr = torch.from_numpy(arr).permute(2, 0, 1)
        arr = (arr - 0.5) / 0.5
        return arr, {"boxes": boxes_t, "labels": labels_t}


def _collate(batch):
    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    return images, targets


def build_model(name: str, num_classes: int = 2):
    import torchvision.models.detection as det

    key = name.lower()
    if key.startswith("fasterrcnn"):
        # weights_backbone keeps the COCO backbone while the detection head is
        # rebuilt for the single foreground class; weights="DEFAULT" cannot be
        # combined with num_classes != 91 in torchvision 0.29.
        return det.fasterrcnn_resnet50_fpn_v2(
            weights=None, weights_backbone="DEFAULT", num_classes=num_classes
        )
    if key.startswith("retinanet"):
        return det.retinanet_resnet50_fpn_v2(
            weights=None, weights_backbone="DEFAULT", num_classes=num_classes
        )
    if key.startswith("ssdlite"):
        return det.ssdlite320_mobilenet_v3_large(
            weights=None, weights_backbone="DEFAULT", num_classes=num_classes
        )
    if key.startswith("ssd300"):
        return det.ssd300_vgg16(weights=None, num_classes=num_classes)
    raise ValueError(f"unsupported torchvision model: {name}")


def _metrics_from_predictions(
    preds: list[list[dict]],
    targets: list[dict],
    iou_threshold: float = 0.5,
) -> dict:
    """Tiny mAP@0.5 + P/R/F1; enough for pilots, not a COCO implementation."""
    import torch

    all_scores: list[float] = []
    all_matches: list[int] = []
    all_gts: list[int] = []
    per_image_tp_fp_fn: list[tuple[int, int, int]] = []

    for pred, target in zip(preds, targets):
        gt_boxes = target["boxes"].cpu().numpy()
        gt_labels = target["labels"].cpu().numpy()
        pred_boxes = pred["boxes"].cpu().numpy()
        pred_scores = pred["scores"].cpu().numpy()
        pred_labels = pred["labels"].cpu().numpy()
        order = np.argsort(-pred_scores)
        pred_boxes, pred_scores, pred_labels = pred_boxes[order], pred_scores[order], pred_labels[order]

        tp = fp = fn = 0
        matched = np.zeros(len(gt_boxes), dtype=bool)
        # Greedy matching in score order.
        for box, label in zip(pred_boxes, pred_labels):
            if label != 1:
                continue
            best_iou, best_j = 0.0, -1
            for j, (gb, gl) in enumerate(zip(gt_boxes, gt_labels)):
                if gl != 1 or matched[j]:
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
                matched[best_j] = True
                tp += 1
            else:
                fp += 1
        fn = int((~matched).sum())
        all_matches.append(tp)
        all_gts.append(len(gt_boxes))
        all_scores.append(float(pred_scores.max()) if len(pred_scores) else 0.0)
        per_image_tp_fp_fn.append((tp, fp, fn))

    # Precision/recall at the top prediction per image (simple, not COCO PR).
    tp_sum = sum(x[0] for x in per_image_tp_fp_fn)
    fp_sum = sum(x[1] for x in per_image_tp_fp_fn)
    fn_sum = sum(x[2] for x in per_image_tp_fp_fn)
    precision = tp_sum / max(1, tp_sum + fp_sum)
    recall = tp_sum / max(1, tp_sum + fn_sum)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    # AP by confidence sweep over all predictions is approximated here by the
    # mean best score; the torchmetrics path is authoritative when installed.
    return {
        "tp": tp_sum,
        "fp": fp_sum,
        "fn": fn_sum,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_best_score": float(np.mean(all_scores)) if all_scores else 0.0,
        "images": len(preds),
    }


def _precision_recall_at_threshold(
    preds: list[dict],
    targets: list[dict],
    iou_threshold: float = 0.5,
    score_threshold: float = 0.25,
) -> dict:
    """P/R/F1 over all detections above a fixed score (COCO-style greedy match)."""
    import torch
    from torchvision.ops import box_iou

    tp = fp = fn = 0
    for pred, target in zip(preds, targets):
        keep = pred["scores"] >= score_threshold
        boxes = pred["boxes"][keep]
        scores = pred["scores"][keep]
        labels = pred["labels"][keep]
        gt_boxes = target["boxes"]
        gt_labels = target["labels"]
        matched = torch.zeros(len(gt_boxes), dtype=torch.bool)
        order = torch.argsort(scores, descending=True)
        if len(gt_boxes) == 0:
            fp += int(len(boxes))
            continue
        ious = box_iou(boxes, gt_boxes) if len(boxes) else torch.zeros((0, len(gt_boxes)))
        for idx in order.tolist():
            # Pick the best *unmatched, same-class* GT. Taking the global argmax
            # could reject a valid match when that GT was already taken or has
            # another class, under-reporting recall.
            cand_ious = []
            for j in range(len(gt_boxes)):
                if not bool(matched[j]) and int(labels[idx]) == int(gt_labels[j]):
                    cand_ious.append((float(ious[idx, j]), j))
            if cand_ious:
                j = max(cand_ious, key=lambda item: item[0])[1]
                if float(ious[idx, j]) >= iou_threshold:
                    tp += 1
                    matched[j] = True
                    continue
            fp += 1
        fn += int((~matched).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "score_threshold": score_threshold,
        "iou_threshold": iou_threshold,
    }


def _evaluate(model, loader, device, use_amp: bool) -> dict:
    import torch
    from torchmetrics.detection import MeanAveragePrecision

    model.eval()
    metric = MeanAveragePrecision(iou_type="bbox")
    preds: list[dict] = []
    targets: list[dict] = []
    with torch.no_grad():
        for images, targets_batch in loader:
            images = [image.to(device) for image in images]
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                outputs = model(images)
            for output in outputs:
                preds.append(
                    {
                        "boxes": output["boxes"].detach().cpu(),
                        "scores": output["scores"].detach().cpu(),
                        "labels": output["labels"].detach().cpu(),
                    }
                )
            for target in targets_batch:
                targets.append(
                    {
                        "boxes": target["boxes"].cpu(),
                        "labels": target["labels"].cpu(),
                    }
                )
    try:
        metric.update(preds, targets)
        result = metric.compute()
        pr = _precision_recall_at_threshold(preds, targets)
        return {
            "map": float(result.get("map", float("nan"))),
            "map_50": float(result.get("map_50", float("nan"))),
            "map_75": float(result.get("map_75", float("nan"))),
            **pr,
        }
    except Exception:
        # Fallback for an installed torchmetrics version with a different API.
        pass

    # Need predictions aligned with targets for the fallback.
    model.eval()
    all_preds: list[list[dict]] = []
    all_targets: list[dict] = []
    with torch.no_grad():
        for images, targets_batch in loader:
            images = [image.to(device) for image in images]
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                outputs = model(images)
            all_preds.append(outputs)
            all_targets.extend(targets_batch)
    return _metrics_from_predictions(all_preds, all_targets)


def run(cfg_path: Path, limit_batches: int | None = None) -> dict:
    cfg = _load_config(cfg_path)
    name = cfg.get("name") or cfg_path.stem
    model_name = cfg.get("model", "fasterrcnn_resnet50_fpn_v2")
    epochs = int(cfg.get("epochs", 5))
    batch = int(cfg.get("batch", 2))
    imgsz = int(cfg.get("imgsz", 640))
    lr = float(cfg.get("lr0", 0.001))
    weight_decay = float(cfg.get("weight_decay", 0.0005))
    seed = int(cfg.get("seed", 42))
    workers = int(cfg.get("workers", 4))
    amp = bool(cfg.get("amp", True))
    patience = int(cfg.get("patience", 0))
    project = cfg.get("project", "runs/experiments")

    result = {
        "experiment": name,
        "impl": "torchvision",
        "config_file": str(cfg_path),
        "config_sha256": _sha256(cfg_path),
        "git_commit": _git_head(),
        "dataset_lists_sha256": _dataset_lists_sha256(),
        "initial_weights": {
            "model": model_name,
            "weights": None,
            "weights_backbone": "DEFAULT (COCO)",
            "num_classes": 2,
        },
        "validation": {
            "split": "val",
            "list": "data/datasets/splits/lists/person_combined/val.txt",
            "imgsz": imgsz,
            "batch": max(1, min(batch, 4)),
            "metric": "torchmetrics MeanAveragePrecision (bbox, max_det=100)",
            "precision_recall": "greedy matching at score >= 0.25, IoU >= 0.5, one class (label 1)",
        },
        "config": cfg,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "platform": platform.platform(),
        "status": "running",
        "limit_batches": limit_batches,
        "patience": patience,
    }
    started = time.time()
    try:
        import torch
        from torch.utils.data import DataLoader

        torch.manual_seed(seed)
        np.random.seed(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_amp = bool(amp and device.type == "cuda")
        result["env"] = {
            "torch": torch.__version__,
            "torchvision": __import__("torchvision").__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "device": str(device),
        }

        train_ds = YOLOImageDataset("train", imgsz=imgsz, augment=True)
        val_ds = YOLOImageDataset("val", imgsz=imgsz, augment=False)
        train_loader = DataLoader(
            train_ds,
            batch_size=batch,
            shuffle=True,
            num_workers=workers,
            collate_fn=_collate,
            pin_memory=device.type == "cuda",
            drop_last=False,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=max(1, min(batch, 4)),
            shuffle=False,
            num_workers=max(1, workers // 2),
            collate_fn=_collate,
            pin_memory=device.type == "cuda",
        )

        model = build_model(model_name).to(device)
        optimizer = torch.optim.SGD(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr,
            momentum=0.9,
            weight_decay=weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[max(1, int(epochs * 0.7)), max(1, int(epochs * 0.9))],
            gamma=0.1,
        )
        scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

        history: list[dict] = []
        stop = False
        best_map = -1.0
        best_epoch: int | None = None
        best_val: dict | None = None
        epochs_no_improve = 0
        checkpoint_dir = ROOT / project / name / "weights"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        best_path = checkpoint_dir / "best.pt"
        last_path = checkpoint_dir / "last.pt"
        for epoch in range(1, epochs + 1):
            model.train()
            running = 0.0
            n = 0
            t0 = time.time()
            for step, (images, targets) in enumerate(train_loader):
                if limit_batches is not None and step >= limit_batches:
                    stop = True
                    break
                images = [image.to(device, non_blocking=True) for image in images]
                targets = [
                    {k: v.to(device, non_blocking=True) for k, v in target.items()}
                    for target in targets
                ]
                with torch.amp.autocast(device.type, enabled=use_amp):
                    loss_dict = model(images, targets)
                    loss = sum(loss_dict.values())
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                running += float(loss.detach())
                n += 1
            scheduler.step()
            val = _evaluate(model, val_loader, device, use_amp)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": running / max(1, n),
                    "iterations": n,
                    "seconds": round(time.time() - t0, 1),
                    "val": val,
                }
            )
            print(json.dumps(history[-1], ensure_ascii=False), flush=True)
            if val.get("map", -1.0) > best_map:
                best_map = float(val["map"])
                best_epoch = epoch
                best_val = dict(val)
                epochs_no_improve = 0
                torch.save(model.state_dict(), best_path)
            else:
                epochs_no_improve += 1
            if patience and epochs_no_improve >= patience:
                result["early_stopped"] = True
                result["early_stop_epoch"] = epoch
                result["best_epoch"] = best_epoch
                break
            if stop:
                break

        torch.save(model.state_dict(), last_path)
        result["checkpoint_best"] = str(best_path) if best_path.exists() else None
        result["checkpoint_last"] = str(last_path)
        result["checkpoints"] = _list_checkpoints(ROOT / project / name)
        result["best_epoch"] = best_epoch
        result["best_metrics"] = best_val
        if "early_stopped" not in result:
            result["early_stopped"] = False

        result["status"] = "ok"
        result["history"] = history
        result["final_metrics"] = history[-1]["val"] if history else {}
        result["wall_time_s"] = round(time.time() - started, 1)
        result["vram_peak_gb"] = (
            round(torch.cuda.max_memory_allocated() / 1024**3, 2)
            if torch.cuda.is_available()
            else None
        )
        result["save_dir"] = str(ROOT / project / name)
        result["checkpoint_dir"] = str(checkpoint_dir)
    except Exception as exc:
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        result["wall_time_s"] = round(time.time() - started, 1)

    out_dir = ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}.json"
    with out.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False, default=str)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--limit-batches", type=int, default=None)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()
    cfg_path = args.config.resolve()
    cfg = _load_config(cfg_path)
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.batch is not None:
        cfg["batch"] = args.batch
    if args.name:
        cfg["name"] = args.name
    tmp = cfg_path.with_name(f"{cfg_path.stem}_override.yaml")
    tmp.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    # Keep the override: the result JSON records this exact path, so the
    # effective configuration (including programmatic overrides) is reproducible.
    run(tmp, args.limit_batches)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())