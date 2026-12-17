"""Tests for the training entry point.

Covers the duplicate-keyword bug (``TypeError: got multiple values for keyword
argument``), the exact arguments passed to ``YOLO.train`` and a real one-epoch
smoke test on a tiny synthetic dataset.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from aidet.train import TrainingConfig, load_training_config, train_model

REPO = Path(__file__).resolve().parents[1]


def _patch_yolo(monkeypatch, captured: dict) -> None:
    class FakeYOLO:
        def __init__(self, model: str) -> None:
            self.model = model

        def train(self, **kwargs) -> None:
            captured.update(kwargs)

    monkeypatch.setattr("ultralytics.YOLO", FakeYOLO)


def test_to_train_kwargs_merges_augmentation():
    cfg = TrainingConfig(
        epochs=3,
        imgsz=416,
        batch=8,
        patience=5,
        augmentation={"fliplr": 0.5, "degrees": 10.0},
    )
    kwargs = cfg.to_train_kwargs()
    assert kwargs["epochs"] == 3
    assert kwargs["imgsz"] == 416
    assert kwargs["batch"] == 8
    assert kwargs["patience"] == 5
    assert kwargs["fliplr"] == 0.5
    assert kwargs["degrees"] == 10.0
    assert kwargs["device"] is None
    assert "data" in kwargs and "project" in kwargs and "name" in kwargs


def test_to_train_kwargs_rejects_duplicate_keys():
    cfg = TrainingConfig(augmentation={"epochs": 2, "batch": 4})
    with pytest.raises(ValueError, match="Duplicate training arguments: batch, epochs"):
        cfg.to_train_kwargs()


def test_train_model_passes_one_set_of_arguments(tmp_path, monkeypatch):
    data = tmp_path / "data.yaml"
    data.write_text(
        "path: .\ntrain: images/train\nval: images/val\nnames: {0: person}\n",
        encoding="utf-8",
    )
    captured: dict = {}
    _patch_yolo(monkeypatch, captured)
    monkeypatch.setattr("aidet.train.RESULTS_DIR", tmp_path / "results")

    cfg = TrainingConfig(
        model="yolov8n.pt",
        data="data.yaml",
        epochs=2,
        imgsz=320,
        batch=4,
        patience=3,
        project="runs",
        name="smoke",
        device="cpu",
        augmentation={"fliplr": 0.5},
    )
    summary = train_model(cfg, project_root=tmp_path)

    # Exactly one call, with one value per keyword: the old code raised
    # TypeError: got multiple values for keyword argument here.
    assert captured["data"] == str(data.resolve())
    assert captured["project"] == str((tmp_path / "runs").resolve())
    assert captured["epochs"] == 2
    assert captured["imgsz"] == 320
    assert captured["batch"] == 4
    assert captured["patience"] == 3
    assert captured["device"] == "cpu"
    assert captured["fliplr"] == 0.5
    assert summary["data"] == str(data.resolve())
    assert (tmp_path / "results").is_dir()


def test_train_model_rejects_augmentation_collision(tmp_path, monkeypatch):
    data = tmp_path / "data.yaml"
    data.write_text("path: .\nnames: {0: person}\n", encoding="utf-8")
    monkeypatch.setattr("aidet.train.RESULTS_DIR", tmp_path / "results")

    cfg = TrainingConfig(data="data.yaml", augmentation={"epochs": 2})
    with pytest.raises(ValueError, match="Duplicate training arguments: epochs"):
        train_model(cfg, project_root=tmp_path)


def _write_image(path: Path, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


def test_train_smoke_on_tiny_dataset(tmp_path, monkeypatch):
    """Real 1-epoch training on 5 synthetic images (plumbing, not a model test)."""
    for split, count in (("train", 4), ("val", 1)):
        for index in range(count):
            _write_image(tmp_path / "images" / split / f"{index}.jpg", index)
            label_dir = tmp_path / "labels" / split
            label_dir.mkdir(parents=True, exist_ok=True)
            (label_dir / f"{index}.txt").write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")

    # yolov8s.pt is a COCO checkpoint with 80 classes, matching nc=80 below.
    names_block = "\n".join(f"  {i}: class_{i}" for i in range(80))
    data = tmp_path / "data.yaml"
    data.write_text(
        f"path: .\ntrain: images/train\nval: images/val\nnc: 80\nnames:\n{names_block}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("aidet.train.RESULTS_DIR", tmp_path / "results")

    cfg = TrainingConfig(
        model=str(REPO / "models" / "yolov8s.pt"),
        data=str(data),
        epochs=1,
        imgsz=64,
        batch=2,
        patience=5,
        project="runs",
        name="smoke",
        device="cpu",
        seed=0,
        augmentation={
            "mosaic": 0.0,
            "degrees": 0.0,
            "translate": 0.0,
            "scale": 0.0,
            "fliplr": 0.0,
            "flipud": 0.0,
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.0,
            "mixup": 0.0,
            "copy_paste": 0.0,
        },
    )
    summary = train_model(cfg, project_root=tmp_path)

    assert summary["finished"] is True
    assert summary["best_weights"] == str(tmp_path / "runs" / "smoke" / "weights" / "best.pt")
    assert (tmp_path / "runs" / "smoke" / "weights" / "best.pt").is_file()


def test_load_training_config_accepts_person_variant(tmp_path):
    config = tmp_path / "person.yaml"
    config.write_text(
        "training:\n  model: yolov8s.pt\n  data: data/datasets/derived/person_combined/dataset.yaml\n  epochs: 3\n",
        encoding="utf-8",
    )
    cfg = load_training_config(config)
    assert cfg.epochs == 3
    assert cfg.data == "data/datasets/derived/person_combined/dataset.yaml"


def _load_torchvision_runner():
    import importlib.util

    path = REPO / "scripts" / "experiments" / "train_torchvision_detection.py"
    spec = importlib.util.spec_from_file_location("tv_runner", path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_torchvision_records_map_image_dir_to_label_dir(tmp_path, monkeypatch):
    """Mapping works with the full dataset when present and with a synthetic
    tiny fixture in CI, where derived images/labels are not tracked."""
    module = _load_torchvision_runner()
    full_list = REPO / "data/datasets/splits/lists/person_combined/train.txt"
    full_images = REPO / "data/datasets/derived/person_combined/images/train"
    if full_list.is_file() and full_images.is_dir():
        records = module._dataset_records("train", REPO)
        assert len(records) == 9494
        for image, label in records[:100]:
            assert label.suffix == ".txt"
            assert label.exists()
            assert "labels" in label.parts
            assert "images" not in label.parts
        image, label = records[2]
        assert label.name == "flir_adas__FLIR_00004_PreviewData.txt"
        assert label.stat().st_size > 0
        return

    # Synthetic mirror: list + images + labels under a temporary root.
    derived = tmp_path / "data/datasets/derived/person_combined"
    images = derived / "images" / "train"
    labels = derived / "labels" / "train"
    list_dir = tmp_path / "data/datasets/splits/lists/person_combined"
    list_dir.mkdir(parents=True)
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    names = [
        "flir_adas__FLIR_00002_PreviewData.jpg",
        "flir_adas__FLIR_00004_PreviewData.jpg",
    ]
    for index, name in enumerate(names):
        _write_image(images / name, index)
        (labels / f"{Path(name).stem}.txt").write_text(
            "0 0.5 0.5 0.25 0.25\n", encoding="utf-8"
        )
    (list_dir / "train.txt").write_text(
        "".join(
            f"data/datasets/derived/person_combined/images/train/{name}\n"
            for name in names
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(module, "ROOT", tmp_path)
    records = module._dataset_records("train", tmp_path)
    assert len(records) == 2
    assert records[0][1] == labels / "flir_adas__FLIR_00002_PreviewData.txt"
    assert records[1][1] == labels / "flir_adas__FLIR_00004_PreviewData.txt"
    for image, label in records:
        assert label.suffix == ".txt"
        assert label.exists()
        assert "labels" in label.parts
        assert "images" not in label.parts


def test_precision_recall_threshold_perfect_and_false_positive():
    module = _load_torchvision_runner()
    preds = [{
        "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]]),
        "scores": torch.tensor([0.9, 0.8]),
        "labels": torch.tensor([1, 1]),
    }]
    targets = [{"boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]), "labels": torch.tensor([1])}]
    metrics = module._precision_recall_at_threshold(preds, targets)
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == pytest.approx(2 / 3)
    assert metrics["tp"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 0


def test_precision_recall_threshold_empty_target_and_empty_prediction():
    module = _load_torchvision_runner()
    # Background-only image: any detection is an FP, and recall is 0 (not NaN).
    preds = [{
        "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
        "scores": torch.tensor([0.9]),
        "labels": torch.tensor([1]),
    }]
    targets = [{"boxes": torch.empty((0, 4)), "labels": torch.empty((0,), dtype=torch.long)}]
    metrics = module._precision_recall_at_threshold(preds, targets)
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["tp"] == 0
    assert metrics["fp"] == 1
    assert metrics["fn"] == 0

    # No detections: recall is 0, precision is 0, not NaN.
    preds = [{
        "boxes": torch.empty((0, 4)),
        "scores": torch.empty((0,)),
        "labels": torch.empty((0,), dtype=torch.long),
    }]
    targets = [{"boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]), "labels": torch.tensor([1])}]
    metrics = module._precision_recall_at_threshold(preds, targets)
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["tp"] == 0
    assert metrics["fp"] == 0
    assert metrics["fn"] == 1
