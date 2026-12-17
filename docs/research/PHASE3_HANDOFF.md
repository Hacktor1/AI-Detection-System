# PHASE 3 handoff — presentation web for the AI Detection System

**Status:** PHASE 2 is closed; **PHASE 3 has not been started**. This document is a handoff and
content/input checklist only. It contains no web scaffold, no design system, no animations and no
deployment work.

**Audience:** technical and non-technical stakeholders, portfolio reviewers, and the future PHASE 3
developer/designer. The web should explain the research honestly, including the GT-parity bug and
the CF001/CF003 trade-off. It must not present historical clipped CF003 numbers as current results.

---

## 1. Účel prezentační aplikace

PHASE 3 is primarily a **presentation web**, not a production inference system. It should:

- tell the project story: thermal-only person detection for UAVs, why the research mattered;
- show the dataset audit, split design, GT-parity correction and evaluation protocol;
- present the pilot/corrected/confirmatory experiment record without mixing incomparable runs;
- explain the final CF001 vs CF003 comparison and the decision: CF001 primary, CF003 recall fallback;
- include real figures, contact sheets, detection examples and limitations;
- make the research reproducible: hashes, configs, commands, artifacts, backup;
- be visually strong (design, typography, animation, charts, photography) but accessible and
  responsive, with no fake data or exaggerated claims.

The web should not claim real-time deployment, production accuracy, safety certification or
generalization beyond `person_combined`/thermal. Any future demo must be clearly labelled as a
research demonstration, not a product.

---

## 2. Příběh projektu a výzkumný postup

1. **Problem:** detect persons in thermal/LWIR imagery for UAV use, with a single class and a
   defensible precision/recall trade-off.
2. **Data:** FLIR ADAS + Thermal Person Detector, derived into `person_combined` (13,244 images;
   9,494/1,596/2,154 train/val/test; 31,759 person boxes; 1,484 empty-label negatives).
3. **Pilots:** P000 1-epoch smoke; P001–P003 5-epoch architecture pilots; P006 weak 320-px
   negative control. P004/P005 originals were failed/no-checkpoint runs; corrected reruns were
   produced.
4. **Confirmatory:** CF001 YOLO26n, CF002 YOLO11n control, CF003 RetinaNet R50-FPN-v2, 20 epochs
   with seed 42; CF001 best epoch 14, CF002/CF003 best epoch 20.
5. **GT parity:** the old torchvision GT path clipped partial/outside-frame boxes. PHASE 2.4.2
   fixed it; the old CF003 clipped result was inflated (660 images / 1,079 boxes / 320.0 px
   difference) and is invalid for comparison. The corrected test uses identical unclipped GT
   (5,473 boxes).
6. **Final test:** CF001 wins 5 of 6 quality metrics and is much faster/smaller; CF003 wins
   Recall/TP but has many more FP. CF001 is primary; CF003 is a recall fallback/second opinion.
7. **Closure:** final report, figures, handoff, tests, CI, commit and backup; PHASE 3 not started.

The story lesson: a data/evaluation bug can reverse a model ranking. Reproducibility, GT parity
and explicit split/test provenance matter more than a single favorable number.

---

## 3. Finální model

### CF001 — YOLO26n (primary)

- Ultralytics YOLO26n, 640 px, batch 8, seed 42, 20 epochs, best epoch 14 (early stop).
- Final test: mAP50:95 0.307842, mAP50 0.634483, mAP75 0.263477, P 0.626657, R 0.630550,
  F1 0.628597; TP/FP/FN 3,451/2,056/2,022.
- Latency 3.24 ms mean / 3.61 ms p95; 134.31 FPS; 0.24 GB VRAM; 1,763.1 MB RSS;
  2,533,886 params; 5,455,109 B checkpoint (`927a3ee0ae4ca40336d3290943de9157b621ab0d3bcc33fc2674514b119d85b9`).
- Use: default real-time/edge UAV path; best speed/size/precision/F1 balance in this study.

### CF003 — RetinaNet R50-FPN-v2 (recall fallback / second opinion)

- TorchVision RetinaNet R50-FPN-v2, 640 px, batch 2, seed 42, 20 epochs, best epoch 20.
- Final test: mAP50:95 0.278037, mAP50 0.615945, mAP75 0.210116, P 0.509336, R 0.697789,
  F1 0.588852; TP/FP/FN 3,819/3,679/1,654.
- Latency 38.06 ms mean / 38.99 ms p95; 51.16 FPS; 0.34 GB VRAM; 2,161.7 MB RSS;
  36,352,630 params; 145,731,355 B checkpoint
  (`1725e16aa4a73b53eda4cb5d8edcba7eb0b984970becaf59a5689bea5ad506f0`).
- Use: only when recall is dominant and the ~11.7× latency / ~26.7× checkpoint-size cost is
  acceptable; offline/high-compute or selected re-checks. Not a co-equal primary model.

CF002 YOLO11n is a control only: final test was not run; val mAP50 0.581321, mAP 0.276530,
P 0.572981, R 0.610509, F1 0.591147. It is not a demonstrated advantage over CF001.

### Historical error to avoid quoting

Old clipped CF003: mAP50:95 0.371361, mAP50 0.748673, mAP75 0.316370, P 0.568285,
R 0.778549, F1 0.657004; TP/FP/FN 4,261/3,237/1,212. This used clipped GT and is invalid.
The corrected CF003 row is the one above. The diagnostic CF001-clipped row (0.371531/0.726201/
0.335077/0.680407/0.684634/0.682514) is historical context, not a final result.

---

## 4. Nejdůležitější výsledky

- PHASE 2.4.2: `PASS_GT_PARITY`; 0 CF001/CF003 GT differences; 5,473 boxes each; old CF003
  clipped-vs-new diff 660 images / 1,079 boxes / 320.0 px.
- Final test CF001 vs CF003:
  - CF001: mAP50:95 0.307842, mAP50 0.634483, mAP75 0.263477, P 0.626657, R 0.630550,
    F1 0.628597.
  - CF003: mAP50:95 0.278037, mAP50 0.615945, mAP75 0.210116, P 0.509336, R 0.697789,
    F1 0.588852.
- CF001 − CF003: mAP50:95 +0.029805, mAP50 +0.018537, mAP75 +0.053361, P +0.117321,
  R −0.067239, F1 +0.039745; TP −368, FP −1,623, FN +368.
- CF001: 3.24/3.61 ms, 134.31 FPS, 0.24 GB, 1,763.1 MB RSS, 2.53M params, 5.46 MB.
  CF003: 38.06/38.99 ms, 51.16 FPS, 0.34 GB, 2,161.7 MB RSS, 36.35M params, 145.73 MB.
- Val/test: CF001 improves on all six metrics; CF003 drops on all six. CF003’s val lead does
  not transfer. Test is more FLIR-balanced than val (46.3% vs 36.3%).
- Robustness samples: CF001 12 per category (six categories, 72 images); CF003 12 per category
  for five categories plus 9 difficult-background images (69 images). Contact sheets are 12
  images each (2 per category). These are curated, not rates.
- Dataset: 13,244 images; 31,759 person boxes; 1,484 empty-label negatives; 1,079 test GT
  boxes/660 images partially outside frame; 0 cross-split near-duplicate pairs; one duplicate
  box flagged for review.

---

## 5. Grafy a contact sheets

### 5.1 Final figures (`docs/research/figures/phase2_final/`)

| File | Content |
|---|---|
| `01_map_comparison.png` | mAP50:95/mAP50 by experiment; validation all, test finalists |
| `02_precision_recall.png` | Precision/recall; validation all, test finalists |
| `03_f1.png` | F1; validation all, test finalists |
| `04_latency_fps.png` | Latency mean/p95 and FPS; validation/test |
| `05_vram_model_size.png` | Peak VRAM, checkpoint size (MiB), parameters; validation |
| `06_validation_vs_test.png` | Val vs test for CF001/CF003, six metrics |
| `07_experiment_overview.png` | Validation mAP50 by experiment; training cost vs mAP50 |
| `08_confusion_counts.png` | TP/FP/FN detection-level counts; TN not defined |

Data: `phase2_final_metrics.csv`, `legacy_p004_p005_original.csv`, `generate_figures.py`,
`README.md`. Regenerate with `.venv/bin/python docs/research/figures/phase2_final/generate_figures.py`.

### 5.2 Contact sheets (validation-only)

| Run | Path | Images |
|---|---|---|
| CF001 | `experiments/visualizations/cf001_yolo26n/contact_sheet.jpg` | 12 (2/category) |
| CF002 | `experiments/visualizations/cf002_yolo11n/contact_sheet.jpg` | 12 |
| CF003 | `experiments/visualizations/cf003_retinanet_r50_fpn/contact_sheet.jpg` | 12 |
| P001 | `experiments/visualizations/p001_yolo26n/contact_sheet.jpg` | 12 |
| P002 | `experiments/visualizations/p002_yolo11n/contact_sheet.jpg` | 12 |
| P003 | `experiments/visualizations/p003_rtdetr_l/contact_sheet.jpg` | 12 |
| P004-rerun | `experiments/visualizations/p004_rerun/contact_sheet.jpg` | 12 |
| P005-rerun | `experiments/visualizations/p005_rerun/contact_sheet.jpg` | 12 |
| P006 | `experiments/visualizations/p006_ssdlite_mobilenet_v3/contact_sheet.jpg` | 12 |

`cf003_last_check` is a non-official sanity sheet and is superseded by the canonical CF003 eval;
do not present it as the final CF003 result.

Sample directories contain 12 images per category for CF001 (`tp`, `fp`, `fn`, `small_distant`,
`edge_occluded_proxy`, `difficult_thermal_background`) and for CF003 five categories at 12 plus
`difficult_thermal_background` at 9. See `visualizations_summary.json` and
`experiments/visualizations/visualizations_manifest.json`.

### 5.3 Example detection images

![CF001 validation contact sheet](../../experiments/visualizations/cf001_yolo26n/contact_sheet.jpg)

![CF003 validation contact sheet](../../experiments/visualizations/cf003_retinanet_r50_fpn/contact_sheet.jpg)

These are **validation-only** contact sheets. Do not label them as test results. For a PHASE 3
gallery, use them to show TP/FP/FN, small/distant, edge/occlusion-proxy and difficult-background
cases, with the category and criteria visible.

---

## 6. Omezení modelů

- Thermal-only, single-class person; no RGB/LLVIP, no multi-class, no segmentation/tracking.
- Research/comparison, not production; no real-time guarantee, deployment or safety certification.
- 1,079 test GT boxes/660 images are partially outside frame; GT retains them, predictions clip;
  border matching is inherently imperfect.
- No occlusion masks; edge/occlusion is a border-contact proxy. Small/distant is a geometric
  proxy, not a full scale/blur/weather analysis.
- 1,484 empty-label images are valid negatives; they can affect aggregate counts.
- Test is 2,154 images/5,473 boxes; no confidence intervals, repeated seeds or per-stratum test
  rates.
- CF003 internal training history used `max_det=100` and a different coordinate/preprocessing
  mode; use only the independent final JSON.
- CF003 old clipped result is invalid; CF001 old/clipped diagnostic is historical context.
- Dataset/weights are outside Git; licences/redistribution are restricted/unverified for some
  sources. Timings are hardware/batch specific.

---

## 7. Návrh struktury webové prezentace

### 7.1 Suggested routes/sections

1. **Hero / cover:** title, one-sentence thesis, final model chips (CF001 primary, CF003 fallback),
   key test numbers (CF001 mAP50 0.634483, F1 0.628597; CF003 Recall 0.697789), and a clear
   “research demo, not production” note.
2. **Story / timeline:** problem → data → pilots → corrected reruns → confirmatory → GT-parity
   bug/fix → final test → selection → limitations.
3. **Data & dataset audit:** source counts, 13,244 images, split counts, 31,759 person boxes,
   1,484 empty labels, 1,079/660 outside-frame boxes, cluster dedupe, source mix, hashes.
4. **Method:** single-class YOLO/RetinaNet, 640 px, seed 42, score 0.25/IoU 0.5, mAP score pass,
   independent evaluation, GT parity correction, why clipping is wrong.
5. **Experiments:** role-labelled cards for P000–P006, P004/P005 original vs rerun, CF001–CF003;
   epochs, data/split, metrics, speed, VRAM, checkpoint size, limitations; explicit “not directly
   comparable” labels.
6. **Final results:** quality/performance/robustness tables; validation vs test; CF001 vs CF003;
   old clipped CF003 in a clearly marked “historical error” panel, never in the main comparison.
7. **Model selection:** decision, trade-off, why CF001 primary, why CF003 fallback, two-tier option,
   known limits.
8. **Error analysis / robustness:** statistical counts vs curated samples; small/distant, occlusion
   proxy, difficult background, FP/FN; no false rate claims.
9. **Gallery / contact sheets:** CF001/CF003 and experiment sheets; category filters; captions
   with split = validation; links to sample directories.
10. **Reproducibility:** environment, commands, hashes, artifact paths, backup, “what is not in Git”.
11. **Limitations / next steps:** thermal-only, single-class, no deployment, no occlusion masks,
    no per-stratum test rates, PHASE 3 not started; future work (separate FLIR/TPD analysis,
    occlusion masks, repeated seeds, per-stratum test, deployment benchmark).
12. **Footer:** sources, licences, contact, “PHASE 3 not started” status.

### 7.2 Design/UX notes

- Strong visual hierarchy: one primary message per section; use the final test table and the
  CF001/CF003 trade-off as anchors.
- Dark/light theme accessible; readable typography; responsive layouts; keyboard navigation;
  alt text for every image; captions with validation/test labels.
- Animated charts only when they add understanding; respect `prefers-reduced-motion`; do not
  animate numbers that change the data.
- Use real figures at adequate resolution; lazy-load gallery images; provide downloads/links to
  CSV/hashes for reproducibility.
- Keep the historical clipped CF003 row visually distinct (e.g. dashed border/red “invalid” tag)
  and never mix it with the final comparison.
- Include a “How to read this” note: mAP50:95 vs mAP50, P/R/F1 at 0.25/0.5, validation vs test,
  curated samples vs rates.

---

## 8. Seznam podkladů pro PHASE 3

### Documents

- `PHASE2_FINAL_REPORT.md` — full closure/report.
- `PHASE2_4_2_GT_PARITY_REEVALUATION.md` — GT parity, old clipped error, hashes.
- `PHASE2_REPORT.md` — Phase 2.2/2.3 history and CF001–CF003 context.
- `EXPERIMENTS.md` — experiment plan/results and reruns.
- `MODEL_SELECTION.md` — final selection and rationale.
- `README.md` — project status and quick start.
- `DATASET_METHODOLOGY.md` / `ARCHITECTURE_REVIEW.md` — data/method context.
- `PHASE3_HANDOFF.md` — this document.

### Data/figures

- `docs/research/figures/phase2_final/phase2_final_metrics.csv`
- `docs/research/figures/phase2_final/legacy_p004_p005_original.csv`
- `docs/research/figures/phase2_final/generate_figures.py`
- `docs/research/figures/phase2_final/README.md`
- 8 PNG figures listed in §5.1.
- Contact sheets and sample directories listed in §5.2.
- `experiments/visualizations/visualizations_manifest.json`,
  `experiments/visualizations/<run>/visualizations_summary.json`.

### Results/artifacts

- `/home/hacktor/phase242_results/cf001_test/{metrics.json,predictions.json,eval.log}`
- `/home/hacktor/phase242_results/cf003_test/{metrics.json,predictions.json,eval.log}`
- `/home/hacktor/phase242_results/phase242_validation.json`
- `/home/hacktor/phase242_results/validate_phase242.py`
- `experiments/results/phase23_audit.json`
- `experiments/results/cf001_yolo26n_eval.json`,
  `experiments/results/cf003_retinanet_r50_fpn_eval.json`
- `experiments/configs/cf001_yolo26n.yaml`, `experiments/configs/cf003_retinanet_r50_fpn_v2.yaml`
  (and the test override configs referenced in the logs).
- Checkpoints/weights are outside Git; restore from the backup/lab assets, not from the repo.

### Hashes/integrity

- Final test metrics/predictions/log hashes: see `PHASE2_FINAL_REPORT.md` §8.5 and §13.3.
- `phase242_validation.json`: `24e35b7ead5eaec227461bdffc6dbb43e51ed5f84549873409006ddb2d058dec`.
- Test/val/train list hashes and asset manifest hash: report §4.1/§13.3.
- Pre-analysis backup: `/home/hacktor/backups/AIDetection_PHASE2.5_20261217/pre-analysis/`.
- Final closure commit/CI/backup: `PHASE2_CLOSURE_STATUS.md`.

### Open items for PHASE 3 (do not start now)

- Confirm final closure commit/CI/backup status after the PHASE 2.5 commits.
- Decide whether to copy `/home/hacktor/phase242_results/` into the web asset pipeline or link
  it externally; do not commit datasets/checkpoints/large prediction files.
- Create final web copy and captions; ensure “validation-only” labels on contact sheets.
- Design/implement the presentation site only after PHASE 3 approval; no inference/deployment
  scope in PHASE 3.
- Verify licences for any public images/datasets/weights before publishing.

---

## 9. Explicit status

**PHASE 3 has not been started.** No web application, design system, animations, deployment or
new training/test evaluation has been created. This handoff is ready for a separate PHASE 3
planning/approval step.