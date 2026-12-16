"""Command line interface for the AI Detection System."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .benchmark import benchmark_models, save_benchmark
from .config import model_config, pipeline_config, repo_path
from .datasets import list_datasets, scan_dataset, write_combined_lists
from .export import export_onnx
from .pipeline import run_inference, save_result_json
from .train import load_training_config, train_model


def _cmd_info(args: argparse.Namespace) -> int:
    from .paths import MODELS_DIR

    print(f"AI Detection System v{__version__}")
    print(f"Project root: {Path(__file__).resolve().parents[2]}")
    print("\nDatasets (processed):")
    for info in list_datasets():
        status = "OK" if info.ok else "ISSUES"
        print(f"  - {info.name:32s} images={info.total_images:6d} "
              f"classes={info.num_classes} splits={info.split_images} [{status}]")
        for issue in info.issues[:5]:
            print(f"      ! {issue}")

    print("\nModels in models/:")
    if MODELS_DIR.is_dir():
        for path in sorted(MODELS_DIR.iterdir()):
            if path.is_file() and path.suffix.lower() in {".pt", ".onnx"}:
                print(f"  - {path.name:45s} {path.stat().st_size / 1024 / 1024:8.2f} MB")
    else:
        print("  (directory not found)")
    return 0


def _cmd_validate_data(args: argparse.Namespace) -> int:
    if args.dataset:
        infos = [scan_dataset(args.dataset)]
    else:
        infos = list_datasets()

    ok = True
    for info in infos:
        status = "OK" if info.ok else "ISSUES"
        print(f"{info.name}: images={info.total_images} classes={info.num_classes} "
              f"splits={info.split_images} [{status}]")
        for issue in info.issues:
            print(f"  ! {issue}")
            ok = False
    print("\nResult:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def _cmd_predict(args: argparse.Namespace) -> int:
    cfg = pipeline_config()
    model_cfg = model_config()

    source = args.source or cfg.source
    model = args.model or model_cfg.weights or cfg.model
    output = args.output or cfg.output
    if not source:
        print("Error: --source is required (or set it in pipeline.yaml)", file=sys.stderr)
        return 2
    if not model:
        print("Error: --model is required (or set it in model.yaml)", file=sys.stderr)
        return 2

    classes = args.classes
    if classes is None:
        classes = cfg.classes or model_cfg.classes

    result = run_inference(
        source=source,
        model=model,
        output=output,
        conf=args.conf if args.conf is not None else cfg.conf,
        iou=args.iou if args.iou is not None else cfg.iou,
        imgsz=args.imgsz or model_cfg.imgsz,
        max_frames=args.max_frames,
        save_txt=args.save_txt,
        save_csv=args.save_csv,
        display=args.display,
        classes=classes,
        device=args.device or model_cfg.device,
        footer=args.footer,
    )
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    if args.json:
        save_result_json(result, args.json)
    return 0 if result.error is None else 1


def _cmd_train(args: argparse.Namespace) -> int:
    cfg = load_training_config(args.config)
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch is not None:
        cfg.batch = args.batch
    if args.model:
        cfg.model = args.model
    if args.device is not None:
        cfg.device = args.device
    summary = train_model(cfg, project_root=Path(__file__).resolve().parents[2])
    return 0 if summary.get("finished") else 1


def _cmd_export(args: argparse.Namespace) -> int:
    try:
        path = export_onnx(
            args.weights,
            args.output,
            half=args.half,
            dynamic=args.dynamic,
            simplify=not args.no_simplify,
            opset=args.opset,
            imgsz=args.imgsz,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Export failed: {exc}", file=sys.stderr)
        return 1
    print(f"ONNX written: {path} ({path.stat().st_size / 1024 / 1024:.2f} MB)")
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    summary = benchmark_models(
        args.model,
        args.source,
        frames=args.frames,
        input_kind=args.input,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
    )
    path = save_benchmark(summary, args.out_dir)
    print(json.dumps(summary, indent=2))
    print(f"\nSaved: {path}")
    return 0


def _cmd_rebuild_combined(args: argparse.Namespace) -> int:
    from .paths import PROCESSED_DIR

    datasets = []
    for name in ("flir_adas", "llvip", "thermal_person_detector"):
        dataset_dir = PROCESSED_DIR / name
        if not dataset_dir.is_dir():
            print(f"Skipping missing dataset: {name}")
            continue
        for split in ("train", "val", "test"):
            if (dataset_dir / "images" / split).is_dir():
                datasets.append((split, dataset_dir))

    train_dir = Path(args.out) if args.out else PROCESSED_DIR / "combined"
    train_count, val_count = write_combined_lists(train_dir, datasets)
    print(f"combined/train.txt: {train_count} images")
    print(f"combined/val.txt:   {val_count} images")
    print(f"Output directory:   {train_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aidet",
        description="Thermal person detection with YOLO (Phase 1 base).",
    )
    parser.add_argument("--version", action="version", version=f"aidet {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="List datasets and models")
    p_info.set_defaults(func=_cmd_info)

    p_val = sub.add_parser("validate-data", help="Validate YOLO datasets")
    p_val.add_argument("--dataset", help="Validate only this dataset")
    p_val.set_defaults(func=_cmd_validate_data)

    p_pred = sub.add_parser("predict", help="Run detection on an image, directory or video")
    p_pred.add_argument("--source", help="Image, directory, video file or camera index")
    p_pred.add_argument("--model", "--weights", dest="model", help="Path to .pt or .onnx model")
    p_pred.add_argument("--output", help="Output video/image/directory")
    p_pred.add_argument("--conf", type=float)
    p_pred.add_argument("--iou", type=float)
    p_pred.add_argument("--imgsz", type=int)
    p_pred.add_argument("--max-frames", type=int, default=0)
    p_pred.add_argument("--classes", type=int, nargs="+")
    p_pred.add_argument("--device", default="")
    p_pred.add_argument("--save-txt", action="store_true")
    p_pred.add_argument("--save-csv", action="store_true")
    p_pred.add_argument("--display", action="store_true")
    p_pred.add_argument("--footer", default="")
    p_pred.add_argument("--json", help="Write a JSON result here")
    p_pred.set_defaults(func=_cmd_predict)

    p_train = sub.add_parser("train", help="Train a YOLO model")
    p_train.add_argument("--config", default="configs/model.yaml")
    p_train.add_argument("--epochs", type=int)
    p_train.add_argument("--batch", type=int)
    p_train.add_argument("--model")
    p_train.add_argument("--device", default=None)
    p_train.set_defaults(func=_cmd_train)

    p_export = sub.add_parser("export", help="Export .pt weights to ONNX")
    p_export.add_argument("--weights", required=True)
    p_export.add_argument("--output", help="Output directory")
    p_export.add_argument("--half", action="store_true")
    p_export.add_argument("--dynamic", action="store_true")
    p_export.add_argument("--no-simplify", action="store_true")
    p_export.add_argument("--opset", type=int, default=17)
    p_export.add_argument("--imgsz", type=int, default=640)
    p_export.set_defaults(func=_cmd_export)

    p_bench = sub.add_parser("benchmark", help="Benchmark inference speed (not accuracy)")
    p_bench.add_argument("--model", action="append", required=True)
    p_bench.add_argument("--source", required=True,
                         help="Video/image/directory; ignored with --input synthetic")
    p_bench.add_argument("--frames", type=int, default=30)
    p_bench.add_argument("--input", choices=["real", "synthetic"], default="real")
    p_bench.add_argument("--imgsz", type=int, default=640)
    p_bench.add_argument("--conf", type=float, default=0.25)
    p_bench.add_argument("--iou", type=float, default=0.5)
    p_bench.add_argument("--out-dir")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_rebuild = sub.add_parser("rebuild-combined",
                              help="Rebuild combined train/val path lists")
    p_rebuild.add_argument("--out", help="Output directory (default: data/datasets/processed/combined)")
    p_rebuild.set_defaults(func=_cmd_rebuild_combined)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
