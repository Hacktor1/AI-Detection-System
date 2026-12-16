#!/usr/bin/env python3
"""Build a manifest of local models and datasets that are not fully in Git.

Outputs ``data/ASSET_MANIFEST.json`` (machine readable) and
``data/ASSET_MANIFEST.md`` (human readable) with relative path, name, size,
SHA-256, origin, license (when known) and verification status.

Usage: python scripts/prepare/make_asset_manifest.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = REPO / "data"
OUTPUT_JSON = DATA_DIR / "ASSET_MANIFEST.json"
OUTPUT_MD = DATA_DIR / "ASSET_MANIFEST.md"

# directory, display name, kind, origin, license, license status,
# license source, license warning
DATASETS = [
    (
        REPO / "data/datasets/processed/flir_adas",
        "FLIR ADAS",
        "thermal",
        "FLIR ADAS (research use; check the original source for the exact terms)",
        "Research use only; exact terms not verified",
        "unverified",
        None,
        "Not confirmed: check the original FLIR terms before publication or commercial use.",
    ),
    (
        REPO / "data/datasets/processed/thermal_person_detector",
        "Thermal Person Detector",
        "thermal",
        "Roboflow Universe dataset; original source not archived locally",
        "CC-BY-4.0 (Hugging Face dataset card; Voxel51 docs)",
        "verified",
        "https://huggingface.co/datasets/Voxel51/Thermal-Person-Detector",
        None,
    ),
    (
        REPO / "data/datasets/processed/combined",
        "Combined thermal (FLIR + TPD)",
        "derived",
        "Derived by combining FLIR ADAS and Thermal Person Detector",
        "Derived; inherits FLIR research-use + TPD CC-BY-4.0; redistribution not verified",
        "derived",
        None,
        "Derived asset: redistribution terms depend on the sources; not independently verified.",
    ),
    (
        REPO / "data/datasets/processed/combined_test",
        "Combined test (legacy)",
        "mixed",
        "Legacy combined index",
        "Not verified",
        "unverified",
        None,
        "License not verified; do not redistribute until confirmed.",
    ),
    (
        REPO / "data/datasets/non_thermal/llvip",
        "LLVIP",
        "rgb",
        "LLVIP (RGB, not thermal)",
        "Non-commercial academic/research use (official LLVIP terms); NOT Apache-2.0",
        "verified",
        "https://github.com/bupt-ai-cz/LLVIP",
        None,
    ),
    (
        REPO / "data/datasets/non_thermal/combined_test",
        "Non-thermal combined test",
        "rgb",
        "Legacy non-thermal test index",
        "Not verified",
        "unverified",
        None,
        "License not verified; do not redistribute until confirmed.",
    ),
    (
        REPO / "data/datasets/derived/person_combined",
        "Person-only combined (derived)",
        "derived",
        "Derived single-class person dataset from FLIR + TPD",
        "Derived; inherits TPD CC-BY-4.0 + FLIR research use; redistribution not verified",
        "derived",
        None,
        "Derived asset: redistribution terms depend on the sources; not independently verified.",
    ),
]

MODEL_SUFFIXES = {".pt", ".onnx", ".engine", ".torchscript", ".tflite", ".pb"}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
LABEL_SUFFIXES = {".txt"}
WEIGHT_SUFFIXES = MODEL_SUFFIXES
MEDIA_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
CONFIG_SUFFIXES = {".yaml", ".yml"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_tracked(repo: Path, rel_path: str) -> bool:
    return bool(git_tracked_paths(repo, rel_path))


def git_tracked_paths(repo: Path, rel_path: str) -> list[str]:
    result = subprocess.run(
        ["git", "-C", str(repo), "ls-files", "--", rel_path],
        capture_output=True,
        text=True,
    )
    return [line for line in result.stdout.splitlines() if line.strip()]


def git_head(repo: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() or "unknown"


def aggregate_digest(directory: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        digest.update(path.relative_to(directory).as_posix().encode())
        digest.update(b"\0")
        digest.update(str(path.stat().st_size).encode())
        digest.update(b"\0")
        digest.update(sha256(path).encode())
    return digest.hexdigest()


def split_counts(repo: Path, dataset_dir: Path) -> dict:
    """Read the canonical YAML and count/verify train/val/test entries."""
    yaml_path = dataset_dir / "dataset.yaml"
    if not yaml_path.is_file():
        return {"yaml": None, "train": 0, "val": 0, "test": 0, "yaml_ok": False}
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    raw_path = cfg.get("path")
    if not raw_path:
        return {"yaml": str(yaml_path.relative_to(repo)), "train": 0, "val": 0, "test": 0, "yaml_ok": False}
    base = Path(raw_path)
    if not base.is_absolute():
        if str(base) in ("", "."):
            base = dataset_dir
        else:
            candidate = repo / base
            base = candidate if candidate.exists() else dataset_dir / base
    counts = {
        "yaml": str(yaml_path.relative_to(repo)),
        "train": 0,
        "val": 0,
        "test": 0,
        "yaml_ok": True,
        "lists": {},
    }
    for key in ("train", "val", "test"):
        raw = cfg.get(key)
        if not raw:
            continue
        target = base / raw
        if target.is_dir():
            entries = [p for p in target.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}]
            counts[key] = len(entries)
            counts["lists"][key] = {"path": target.relative_to(repo).as_posix(), "type": "directory", "tracked": False}
        elif target.is_file():
            entries = [line for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]
            counts[key] = len(entries)
            counts["yaml_ok"] = counts["yaml_ok"] and all((base / entry).is_file() for entry in entries)
            counts["lists"][key] = {
                "path": target.relative_to(repo).as_posix(),
                "type": "list",
                "tracked": bool(git_tracked(repo, target.relative_to(repo).as_posix())),
            }
        else:
            counts["yaml_ok"] = False
            counts["lists"][key] = {"path": target.as_posix(), "type": "missing", "tracked": False}
    return counts


def dataset_entry(
    repo: Path,
    directory: Path,
    name: str,
    kind: str,
    origin: str,
    license_: str,
    license_status: str,
    license_source: str | None,
    license_warning: str | None,
) -> dict:
    files = [p for p in directory.rglob("*") if p.is_file()]
    image_suffixes = IMAGE_SUFFIXES
    images = sum(1 for p in files if p.suffix.lower() in image_suffixes)
    labels = sum(1 for p in files if p.suffix == ".txt")
    if images == 0:
        # Container directory (e.g. processed/combined) - count images in children.
        sub_images = sum(
            1
            for p in directory.rglob("*")
            if p.is_file() and p.suffix.lower() in image_suffixes
        )
        if sub_images:
            images = sub_images
            labels = sum(1 for p in directory.rglob("*") if p.is_file() and p.suffix == ".txt")
    counts = split_counts(repo, directory)
    rel = directory.relative_to(repo).as_posix()
    assigned = counts["train"] + counts["val"] + counts["test"]
    metadata_only = False
    if images == 0 and assigned > 0:
        # Metadata-only container (dataset.yaml/lists); images live in sub-datasets.
        images = labels = assigned
        metadata_only = True
    unassigned = images - assigned

    tracked = git_tracked_paths(repo, rel)
    images_in_git = any(Path(p).suffix.lower() in IMAGE_SUFFIXES for p in tracked)
    labels_in_git = any(Path(p).suffix.lower() in LABEL_SUFFIXES and "/labels/" in p for p in tracked)
    weights_in_git = any(Path(p).suffix.lower() in WEIGHT_SUFFIXES for p in tracked)
    media_in_git = any(Path(p).suffix.lower() in MEDIA_SUFFIXES for p in tracked)
    yaml_in_git = any(Path(p).suffix.lower() in CONFIG_SUFFIXES for p in tracked)
    lists_tracked = any(info.get("tracked") for info in counts.get("lists", {}).values())
    content_in_git = images_in_git or labels_in_git or weights_in_git or media_in_git
    metadata_in_git = bool(tracked) and not content_in_git

    if content_in_git:
        content_note = "Images/labels/weights are tracked by Git."
    elif metadata_in_git:
        content_note = "Only YAML/metadata (and split lists) are tracked by Git; images/labels are not committed."
    else:
        content_note = "Not tracked by Git."

    if metadata_only:
        content_note += " Metadata-only container; images live in sub-datasets."
    elif unassigned > 0:
        content_note += f" {unassigned} image(s) are not referenced by the YAML (legacy layout or duplicates removed by make_splits.py)."

    return {
        "path": rel,
        "name": name,
        "type": "dataset",
        "modality": kind,
        "size_bytes": sum(p.stat().st_size for p in files),
        "file_count": len(files),
        "image_count": images,
        "label_count": labels,
        "sha256": aggregate_digest(directory),
        "origin": origin,
        "license": license_,
        "license_status": license_status,
        "license_source": license_source,
        "license_warning": license_warning,
        "in_git": content_in_git,
        "content_in_git": content_in_git,
        "metadata_in_git": metadata_in_git,
        "images_in_git": images_in_git,
        "labels_in_git": labels_in_git,
        "weights_in_git": weights_in_git,
        "media_in_git": media_in_git,
        "split_lists_in_git": lists_tracked,
        "git": {
            "tracked_content": content_in_git,
            "tracked_metadata": metadata_in_git,
            "images": images_in_git,
            "labels": labels_in_git,
            "weights": weights_in_git,
            "media": media_in_git,
            "yaml": yaml_in_git,
            "split_lists": lists_tracked,
        },
        "verification": {
            "yaml": counts["yaml"],
            "yaml_ok": counts["yaml_ok"],
            "train": counts["train"],
            "val": counts["val"],
            "test": counts["test"],
            "has_test": counts["test"] > 0,
            "images_match_splits": images == assigned,
            "unassigned_images": unassigned,
            "metadata_only": metadata_only,
            "trained_on_thermal": False,
            "lists": counts.get("lists", {}),
        },
        "note": content_note,
    }


def model_entry(repo: Path, path: Path) -> dict:
    rel = path.relative_to(repo).as_posix()
    weights_in_git = git_tracked(repo, rel)
    entry = {
        "path": rel,
        "name": path.name,
        "type": "model",
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path),
        "in_git": weights_in_git,
        "content_in_git": weights_in_git,
        "metadata_in_git": False,
        "weights_in_git": weights_in_git,
        "images_in_git": False,
        "labels_in_git": False,
        "media_in_git": False,
        "git": {
            "tracked_content": weights_in_git,
            "tracked_metadata": False,
            "images": False,
            "labels": False,
            "weights": weights_in_git,
            "media": False,
            "yaml": False,
            "split_lists": False,
        },
        "origin": "Ultralytics pretrained weights (COCO) or local archive variant",
        "license": "AGPL-3.0 (Ultralytics) - verify for the specific checkpoint",
        "license_status": "unverified",
        "license_source": "https://www.ultralytics.com/license",
        "license_warning": "Checkpoint-specific verification required; AGPL-3.0 applies to the Ultralytics model family.",
        "verification": {
            "loaded": False,
            "trained_on_thermal": False,
            "note": "Weights are pretrained (COCO) or archive data; no thermal fine-tuning was performed.",
        },
    }
    if path.suffix == ".pt" and "archive" not in path.parts:
        try:
            from ultralytics import YOLO

            YOLO(str(path))
            entry["verification"]["loaded"] = True
        except Exception as exc:  # noqa: BLE001
            entry["verification"]["note"] = f"Load failed: {exc}"
    elif "archive" in path.parts:
        entry["verification"]["note"] = "Archive variant; not loaded (data.pkl cannot be unpickled)."
    return entry


def build_manifest(repo: Path) -> dict:
    assets = []
    for directory, name, kind, origin, license_, license_status, license_source, license_warning in DATASETS:
        if directory.is_dir():
            assets.append(
                dataset_entry(
                    repo,
                    directory,
                    name,
                    kind,
                    origin,
                    license_,
                    license_status,
                    license_source,
                    license_warning,
                )
            )

    models_root = repo / "models"
    if models_root.is_dir():
        for path in sorted(models_root.rglob("*")):
            if path.is_file() and path.suffix.lower() in MODEL_SUFFIXES:
                assets.append(model_entry(repo, path))

    sample = repo / "data/samples/test_thermal.mp4"
    if sample.is_file():
        media_in_git = git_tracked(repo, sample.relative_to(repo).as_posix())
        assets.append(
            {
                "path": sample.relative_to(repo).as_posix(),
                "name": sample.name,
                "type": "sample",
                "size_bytes": sample.stat().st_size,
                "sha256": sha256(sample),
                "in_git": media_in_git,
                "content_in_git": media_in_git,
                "metadata_in_git": False,
                "weights_in_git": False,
                "images_in_git": False,
                "labels_in_git": False,
                "media_in_git": media_in_git,
                "git": {
                    "tracked_content": media_in_git,
                    "tracked_metadata": False,
                    "images": False,
                    "labels": False,
                    "weights": False,
                    "media": media_in_git,
                    "yaml": False,
                    "split_lists": False,
                },
                "origin": "Local sample clip",
                "license": "Unknown - local sample",
                "license_status": "unknown",
                "license_source": None,
                "license_warning": "Sample clip; no dataset license applies.",
                "verification": {"loaded": False, "note": "Sample clip; not a dataset."},
            }
        )

    total = sum(asset["size_bytes"] for asset in assets)
    tracked = sum(
        asset["size_bytes"]
        for asset in assets
        if asset.get("in_git") and asset["type"] == "model"
    )
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repo": repo.name,
        "git_head": git_head(repo),
        "note": (
            "Local assets. `in_git`/`content_in_git` means actual content (images, labels, "
            "weights or media) is tracked by Git; `metadata_in_git` means only YAML/lists "
            "are tracked. Datasets are intentionally not committed as images/labels."
        ),
        "assets": assets,
        "summary": {
            "dataset_count": sum(1 for a in assets if a["type"] == "dataset"),
            "model_count": sum(1 for a in assets if a["type"] == "model"),
            "sample_count": sum(1 for a in assets if a["type"] == "sample"),
            "total_size_bytes": total,
            "datasets_content_in_git": sum(
                1 for a in assets if a["type"] == "dataset" and a.get("content_in_git")
            ),
            "datasets_metadata_in_git": sum(
                1 for a in assets if a["type"] == "dataset" and a.get("metadata_in_git")
            ),
            "datasets_metadata_only_in_git": sum(
                1
                for a in assets
                if a["type"] == "dataset" and a.get("metadata_in_git") and not a.get("content_in_git")
            ),
            "models_weights_in_git": sum(
                1 for a in assets if a["type"] == "model" and a.get("weights_in_git")
            ),
            "model_bytes_in_git": tracked,
            "sample_media_in_git": sum(
                1 for a in assets if a["type"] == "sample" and a.get("media_in_git")
            ),
        },
        "restore": {
            "checkpoint": "/home/hacktor/checkpoints/AIDetection_Phase1_1_pre_20261216",
            "derived_splits": "python scripts/prepare/make_splits.py",
            "install": "python -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .",
            "note": "The checkpoint is outside Git and is the source for local models/datasets; re-run the scripts above after restoring.",
        },
    }


def git_state(asset: dict) -> str:
    """Human-readable description of what Git tracks for this asset."""
    if asset["type"] == "dataset":
        if asset.get("content_in_git"):
            return "images/labels"
        if asset.get("metadata_in_git"):
            return "YAML/lists only"
        return "no"
    if asset["type"] == "model":
        return "weights" if asset.get("weights_in_git") else "no"
    return "media" if asset.get("media_in_git") else "no"


def to_markdown(manifest: dict) -> str:
    lines = [
        "# Asset manifest",
        "",
        f"Generated: {manifest['generated_at']}  ",
        f"Git HEAD: `{manifest['git_head']}`  ",
        f"Total size: {manifest['summary']['total_size_bytes'] / 1024 / 1024:.1f} MB",
        "",
        "`in_git` / `content_in_git` means actual content (images, labels, weights or media) is tracked. "
        "`metadata_in_git` means only YAML/metadata (and split lists) is tracked.",
        "",
        "| Path | Type | Size (MB) | SHA-256 (first 16) | In Git | Verification |",
        "|---|---|---|---|---|---|",
    ]
    for asset in manifest["assets"]:
        verification = asset.get("verification", {})
        if asset["type"] == "dataset":
            status = (
                f"yaml_ok={verification.get('yaml_ok')} "
                f"{verification.get('train')}/{verification.get('val')}/{verification.get('test')}"
            )
        elif asset["type"] == "model":
            status = f"loaded={verification.get('loaded')}"
        else:
            status = verification.get("note", "")
        lines.append(
            f"| `{asset['path']}` | {asset['type']} | {asset['size_bytes'] / 1024 / 1024:.2f} "
            f"| `{asset['sha256'][:16]}` | {git_state(asset)} | {status} |"
        )
    lines += [
        "",
        "## Restore",
        "",
        f"* Checkpoint (outside Git): `{manifest['restore']['checkpoint']}`",
        f"* Rebuild derived splits: `{manifest['restore']['derived_splits']}`",
        f"* Install: `{manifest['restore']['install']}`",
        "",
        "Datasets and weights are intentionally not committed. Use the checkpoint or the",
        "original sources to restore them, then re-run `make_splits.py` and this script.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    manifest = build_manifest(REPO)
    OUTPUT_JSON.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    OUTPUT_MD.write_text(to_markdown(manifest), encoding="utf-8")
    print(f"Wrote {OUTPUT_JSON.relative_to(REPO)} ({len(manifest['assets'])} assets)")
    print(f"Wrote {OUTPUT_MD.relative_to(REPO)}")
    print(f"Total size: {manifest['summary']['total_size_bytes'] / 1024 / 1024:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
