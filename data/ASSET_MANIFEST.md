# Asset manifest

Generated: 2026-12-16T19:47:09.048999+00:00  
Git HEAD: `33eb7b5d4a6df5aa4d29b577b381571460233da6`  
Total size: 3173.6 MB

`in_git` / `content_in_git` means actual content (images, labels, weights or media) is tracked. `metadata_in_git` means only YAML/metadata (and split lists) is tracked.

| Path | Type | Size (MB) | SHA-256 (first 16) | In Git | Verification |
|---|---|---|---|---|---|
| `data/datasets/processed/flir_adas` | dataset | 441.77 | `c702fc24830dfe5c` | YAML/lists only | yaml_ok=True 3716/1013/413 |
| `data/datasets/processed/thermal_person_detector` | dataset | 238.30 | `306435cac8a51de0` | YAML/lists only | yaml_ok=True 5778/583/1741 |
| `data/datasets/processed/combined` | dataset | 1.01 | `a61db5a7b4826abe` | YAML/lists only | yaml_ok=True 9494/1596/2154 |
| `data/datasets/non_thermal/llvip` | dataset | 1336.88 | `44411e7b6322d335` | YAML/lists only | yaml_ok=True 12023/3463/0 |
| `data/datasets/non_thermal/combined_test` | dataset | 6.36 | `96757d29703c6216` | YAML/lists only | yaml_ok=True 100/60/0 |
| `data/datasets/derived/person_combined` | dataset | 676.61 | `45859e90821337cb` | YAML/lists only | yaml_ok=True 9494/1596/2154 |
| `models/rtdetr-x.pt` | model | 129.47 | `81071ffee0986edf` | no | loaded=True |
| `models/yolo26x.pt` | model | 113.17 | `9fdd44a31c504547` | no | loaded=True |
| `models/yolov8m.pt` | model | 49.72 | `5d4a90cdc7a21786` | no | loaded=True |
| `models/yolov8n.pt` | model | 6.25 | `f59b3d833e2ff32e` | no | loaded=True |
| `models/yolov8s.onnx` | model | 21.43 | `d1ba0c333d5e80dd` | weights | loaded=False |
| `models/yolov8s.pt` | model | 21.54 | `1f47a78bf100391c` | weights | loaded=True |
| `models/yolov8x.pt` | model | 130.55 | `3df4ada6b4dad6d6` | no | loaded=True |
| `data/samples/test_thermal.mp4` | sample | 0.57 | `11e53d050b6644ae` | media | Sample clip; not a dataset. |

## Restore

* Checkpoint (outside Git): `/home/hacktor/checkpoints/AIDetection_Phase1_1_pre_20261216`
* Rebuild derived splits: `python scripts/prepare/make_splits.py`
* Install: `python -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .`

Datasets and weights are intentionally not committed. Use the checkpoint or the
original sources to restore them, then re-run `make_splits.py` and this script.
