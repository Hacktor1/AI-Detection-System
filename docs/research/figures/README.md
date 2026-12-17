# Research figures — Phase 2.3

All figures are built from validation data (1 596 images), never from the
test split. Metrics come from `experiments/results/phase23_audit.json`, which
in turn reads the canonical `*_eval.json` files and verifies checkpoint SHA-256
values. Training curves use per-epoch histories that exist; P001–P003 have
legacy training JSON without per-epoch histories.

| File | Content |
|---|---|
| `01_map_precision_recall.png` | mAP50 / mAP50:95 and P/R/F1 for the nine evaluated models |
| `02_training_time.png` | training wall time, with finalist highlighting |
| `03_latency_fps.png` | mean inference latency and FPS |
| `04_vram_checkpoint.png` | VRAM peak and `best.pt` size |
| `05_pilot_vs_confirmation.png` | pilot (5 epochs) vs confirmatory (20 epochs) mAP50 |
| `06_training_curves.png` | per-epoch val mAP50 / train loss where histories exist |
| `phase23_metrics.csv` | flat metric table used by the figures |

## Validation contact sheets

`experiments/visualizations/<run>/contact_sheet.jpg` contains a 6×2 grid: two
representative validation images from each of `tp`, `fp`, `fn`,
`small_distant`, `edge_occluded_proxy` and `difficult_thermal_background`.
Per-image crops are generated locally and ignored by Git; only the contact
sheets and `visualizations_manifest.json` are tracked. The manifest records
the run, model, evaluation JSON, split, score/IoU thresholds, category counts,
contact-sheet path and whether the run is official. `cf003_last_check` is
marked non-official (a sanity check superseded by the canonical CF003
evaluation).

Regenerate:

```bash
python scripts/experiments/make_phase23_audit.py
python scripts/experiments/make_phase23_figures.py
```

The scripts require the canonical JSONs and, for the audit, the checkpoint
files under `runs/experiments/**/weights`; checkpoints are intentionally not
in Git.