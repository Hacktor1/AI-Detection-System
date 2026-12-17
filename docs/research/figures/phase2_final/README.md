# PHASE 2.5 final figures — data and regeneration

This directory contains the final PHASE 2 comparison data and figures. All numbers come from the
measured files listed below; nothing is manually typed or estimated.

## Data files

- `phase2_final_metrics.csv` — 10 experiments: P000–P006, CF001–CF003. Val columns are the
  independent 1,596-image validation evaluation. Test columns exist only for CF001 and CF003
  (PHASE 2.4.2 parity-correct test evaluation, 2,154 images). Missing values are blank.
- `legacy_p004_p005_original.csv` — original P004/P005 runs kept as historical reference.
  P004-old has NaN P/R/F1 and no checkpoint; P005-old has valid metrics but no checkpoint.
  These are not used in any final figure.

## Figures

| File | Content | Split label |
|---|---|---|
| `01_map_comparison.png` | mAP50:95 and mAP50 by experiment | validation all; test finalists |
| `02_precision_recall.png` | Precision and recall | validation all; test finalists |
| `03_f1.png` | F1 | validation all; test finalists |
| `04_latency_fps.png` | Latency mean/p95 and FPS | validation all; test finalists |
| `05_vram_model_size.png` | Peak VRAM, checkpoint size, parameters | validation measurements |
| `06_validation_vs_test.png` | Val vs test for CF001/CF003, six metrics | validation vs test |
| `07_experiment_overview.png` | Validation mAP50 and training cost vs mAP50 | validation |
| `08_confusion_counts.png` | TP/FP/FN detection-level counts | validation all; test finalists |

All figures include units, a legend where bars/lines are grouped, and explicit `validation` or
`final test` labels. `08_confusion_counts.png` uses detection-level TP/FP/FN counts; TN is not
defined by this protocol because there is no negative detection unit, so no 2×2 confusion matrix
is claimed.

## Notes and limitations

- P000 is a 1-epoch YOLOv8n technical smoke. Its metrics come from `results.csv`; it has no
  independent evaluation latency/FPS/RSS. P000 is not a candidate.
- P001–P003 are 5-epoch pilots. Their training JSON uses the legacy schema and has no best
  epoch; best epoch is shown as blank/`n/a` in the CSV. The evaluation JSON is authoritative.
- P004/P005 are corrected reruns with checkpoints and fixed P/R matching. Original P004/P005
  are retained only in `legacy_p004_p005_original.csv`.
- P006 is a 320-pixel weak/negative configuration. Its reported p95 (23.10 ms) is below its
  mean (29.78 ms); this is treated as a measurement/ordering artifact, and its timing is
  indicative only.
- Test metrics are not available for P000–P006 or CF002. No test evaluation was run for them.
- `07_experiment_overview.png` uses corrected reruns for P004/P005; the original runs are in
  the legacy CSV and in the report, not in this figure.
- Checkpoint hashes are SHA-256 of the current `best.pt` files. They are not in Git (weights
  are ignored); verify them against the report/backup manifest after restoring the lab assets.

## Regenerate

From the repository root, using the project virtual environment:

```bash
.venv/bin/python docs/research/figures/phase2_final/generate_figures.py
```

The script reads only the two CSVs in this directory and writes the PNGs next to it.
