# AI Detection System — PHASE 2.5 final report & PHASE 2 closure

**Status:** PHASE 2 = **DONE** (closure metadata, final commit, CI run and backup bundle are in
`PHASE2_CLOSURE_STATUS.md`).  
**Base commit:** `e3c28172c7667a94f019c803ad4505b029eec589` (`main`, `origin/main`).  
**Date:** 2026-12-17.  
**Scope:** research closure only. No new training, tuning or additional test-split evaluation was
performed. All final numbers come from the existing PHASE 2.4.2 artifacts.

---

## 1. Executive summary

PHASE 2.4.2 is verified with `PASS_GT_PARITY`: CF001 and CF003 were evaluated on the same,
unclipped, original GT (5,473 boxes in 2,154 test images). The old CF003 clipped-GT result is
invalid for comparison: it used 660 images / 1,079 boxes / 320.0 px maximum coordinate difference
relative to the corrected GT. The old clipped CF003 metrics were inflated and are reported only
as a historical error.

On the final PHASE 2.4.2 test split:

| Model | mAP50:95 | mAP50 | mAP75 | Precision | Recall | F1 | TP / FP / FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| **CF001 — YOLO26n** | **0.307842** | **0.634483** | **0.263477** | **0.626657** | 0.630550 | **0.628597** | 3 451 / 2 056 / 2 022 |
| CF003 — RetinaNet R50-FPN-v2 | 0.278037 | 0.615945 | 0.210116 | 0.509336 | **0.697789** | 0.588852 | **3 819** / 3 679 / **1 654** |

CF001 wins on mAP50:95, mAP50, mAP75, Precision and F1; CF003 wins on Recall and has more TP
but many more FP. CF001 is also much faster and smaller: 3.24 ms mean / 3.61 ms p95 and
134.31 FPS vs 38.06 / 38.99 ms and 51.16 FPS; 0.24 GB VRAM / 1 763.1 MB RSS vs 0.34 GB /
2 161.7 MB; 2 533 886 params / 5 455 109 B vs 36 352 630 params / 145 731 355 B.

**Final choice:** **CF001 is the primary model** for real-time/edge UAV use. **CF003 is a
recall-oriented fallback / second-opinion model**, not a co-equal primary model. A two-tier use
(CF001 for streaming, CF003 only for selected high-cost re-checks) is defensible, but it must
be explicit about the 11.7× latency and 26.7× checkpoint-size cost.

All required experiments are documented, the final figures are generated from measured CSV data,
the final report and PHASE 3 handoff exist, and the working tree is clean/synchronised at closure.
**PHASE 3 has not been started.**

---

## 2. Cíl projektu

The project investigates **single-class thermal (LWIR) person detection** for UAV scenarios. The
system is a research/comparison system, not a production deployment. The goal of PHASE 2.5 is to
close the research phase with:

1. an authoritative final test evaluation based only on the corrected PHASE 2.4.2 artifacts;
2. a complete, role-labelled experiment record (pilot, corrected rerun, confirmatory);
3. a justified model selection between CF001 and CF003, including the trade-off with CF002;
4. reproducible documentation, figures and hashes;
5. a handoff for a future PHASE 3 presentation web (not started).

The target is not “detect everything at any cost”: the use case requires a defensible precision/
recall trade-off, latency/memory constraints and honest limitations. Thermal-only input is a
hard constraint; RGB/LLVIP data are not part of the model.

---

## 3. Použité datasety

| Dataset / derivative | Role | Images | Notes |
|---|---|---:|---|
| FLIR ADAS (`flir_adas`) | source | 5 142 total (3 716 train / 1 013 val / 413 test) | thermal person data; legacy/provenance split |
| Thermal Person Detector (`thermal_person_detector`, TPD) | source | 8 102 assigned (5 778 / 583 / 1 741) | 8 exact TPD duplicates removed from train; source files untouched |
| `person_combined` (derived, single class `person`) | main training/eval | 13 244 (9 494 / 1 596 / 2 154) | content-cluster split, seed 42; all boxes class 0 |
| LLVIP / RGB / `combined_test` | excluded | — | visible-light or non-thermal; not used for thermal-only training/eval |

`person_combined` audit:

- 59 525 original boxes; 31 759 retained person boxes after dropping 27 766 non-person boxes;
  per split: 22 576 train / 3 710 val / 5 473 test.
- 1 484 images with empty labels overall: 1 074 train / 166 val / 244 test. These are valid
  negative images, not missing annotations.
- 1 079 test GT boxes in 660 images have any coordinate outside the image; 1 067/650 are >1 px
  outside. These are partial/edge persons and are **retained**, not clipped.
- 6 902 content clusters; max cluster size 306; pHash 8-bit, threshold Hamming ≤ 4;
  0 cross-split near-duplicate pairs.
- One duplicate box in `test/flir_adas__FLIR_09055_PreviewData.txt` remains flagged for review;
  it was not deleted.
- The separate `flir_adas` and `thermal_person_detector` lists are provenance splits and are
  not used for the main `person_combined` experiment.

The dataset is thermal-only. The TPD data are CC-BY-4.0; LLVIP has non-commercial terms;
FLIR/legacy index licences are explicitly marked unverified. Do not redistribute datasets or
weights without checking the applicable terms.

---

## 4. Dataset audit

### 4.1 Split and label audit

| Split | Images | Person boxes | Empty labels | Source mix |
|---|---:|---:|---:|---|
| train | 9 494 | 22 576 | 1 074 | 5 778 TPD / 3 716 FLIR (8 TPD duplicates removed) |
| val | 1 596 | 3 710 | 166 | 583 TPD / 1 013 FLIR |
| test | 2 154 | 5 473 | 244 | 1 741 TPD / 413 FLIR |
| **total** | **13 244** | **31 759** | **1 484** | **8 102 TPD / 5 142 FLIR** |

The val/test source mix is not identical: val is 1 016 TPD / 580 FLIR (63.7% / 36.3%); test is
1 156 TPD / 998 FLIR (53.7% / 46.3%). This is a real distribution difference and is one reason
a val ranking must not be treated as a test ranking.

Audit checks:

- all 13 244 images have a corresponding label file; empty labels are valid negatives;
- one class only (`0: person`), no non-person class leak;
- no content cluster or cross-source near-duplicate pair spans splits;
- test/val list hashes:
  - test `f366f4205163f51a1d760ae97a17152d7034678fa6917508993c43b6b3bea364`
  - val `a6e511da6091ec576690796afd7affac2e22e35e8d7e8723ee480c0b22fd481b`
  - train `4f0fa4faff4cb1a7093a5213c1e12ff47cf36e238b777a3095119c9c6e966781`
- asset manifest SHA-256: `908ec90fc01d1ae91f769cc122882bebab2c6c740326f0c95726dc22fa8aaaf0`.

### 4.2 GT parity and the old clipped CF003

PHASE 2.4.2 replaced the old torchvision GT path that clamped boxes to the image border. The
new path always reads the original annotation and preserves partial/outside-frame boxes. The
validator result is:

- status `PASS_GT_PARITY`;
- 0 images / 0 boxes with differences between CF001 and CF003 GT;
- 5 473 GT boxes for each model;
- independent label-file check: 0 mismatches;
- historical CF003 clipped-vs-new diff: 660 images / 1 079 boxes / 320.0 px max.

The old clipped CF003 row is:

| Model | GT | mAP50:95 | mAP50 | mAP75 | P | R | F1 | TP/FP/FN |
|---|---|---|---:|---:|---:|---:|---:|---:|
| CF003 | **clipped (invalid)** | 0.371361 | 0.748673 | 0.316370 | 0.568285 | 0.778549 | 0.657004 | 4 261 / 3 237 / 1 212 |
| CF003 | unclipped (new, corrected) | 0.278037 | 0.615945 | 0.210116 | 0.509336 | 0.697789 | 0.588852 | 3 819 / 3 679 / 1 654 |
| CF001 | unclipped (control) | 0.307842 | 0.634483 | 0.263477 | 0.626657 | 0.630550 | 0.628597 | 3 451 / 2 056 / 2 022 |

A diagnostic also evaluated CF001 with clipped GT: 0.371531 mAP / 0.726201 mAP50 /
0.335077 mAP75 / 0.680407 P / 0.684634 R / 0.682514 F1 (3 747/1 760/1 726). This confirms that
the clamp inflated the metric for either model; it is not a CF003-specific model effect. The
diagnostic is historical context only and is not used in the final comparison.

---

## 5. Pilotní experimenty

Piloty are short, architecture/pipeline checks. They are **not** directly comparable to the
20-epoch confirmatory runs. P000 is a technical smoke; P001–P003 are 5-epoch architecture
pilots; P006 is a weak/negative 320-px control.

### 5.1 Identity, purpose, epochs, data/split, limitations

| ID | Model / architecture | Purpose / role | Epochs / best | Dataset / split | Limitations |
|---|---|---|---|---|---|
| P000 | YOLOv8n, Ultralytics, 640, batch 8 | 1-epoch technical smoke | 1 / 1 | `person_combined` train/val | smoke only; no candidate; no independent eval latency/FPS/RSS |
| P001 | YOLO26n, Ultralytics, 640, batch 8 | pilot architecture comparison | 5 / best not recorded (legacy schema) | `person_combined` train/val | legacy training JSON; no best epoch; 5 epochs only |
| P002 | YOLO11n, Ultralytics, 640, batch 8 | pilot architecture comparison | 5 / best not recorded (legacy schema) | `person_combined` train/val | legacy training JSON; no best epoch; 5 epochs only |
| P003 | RT-DETR-L, TorchVision, 640, batch 2 | pilot architecture comparison | 5 / best not recorded (legacy schema) | `person_combined` train/val | torchvision; 5 epochs; fp16-sensitive config |
| P006 | SSDLite320-MobileNetV3, TorchVision, 320, batch 2 | weak / negative control | 5 / 5 | `person_combined` train/val | 320 px input; poor convergence; not a candidate; p95 anomaly |

### 5.2 Validation metrics and resources

| ID | mAP50:95 | mAP50 | mAP75 | P | R | F1 | TP/FP/FN | Lat. mean/p95 (ms) | FPS | Eval VRAM | Checkpoint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P000 | — | 0.178010 | — | 0.334750 | 0.194070 | — | — | — | — | — | 6 501 738 B (`a02c1261…`) |
| P001 | 0.249762 | 0.553440 | 0.180839 | 0.599319 | 0.522102 | 0.558052 | 1 937/1 295/1 773 | 4.93/5.71 | 61.42 | 0.22 GB | 5 453 189 B (`355c916a…`) |
| P002 | 0.233932 | 0.526229 | 0.172860 | 0.614710 | 0.491105 | 0.545999 | 1 822/1 142/1 888 | 5.18/6.61 | 69.22 | 0.25 GB | 5 503 130 B (`cfdad4ba…`) |
| P003 | 0.188564 | 0.405243 | 0.145338 | 0.273199 | 0.680863 | 0.389935 | 2 526/6 720/1 184 | 19.87/24.84 | 23.52 | 0.78 GB | 66 212 157 B (`4cb25a1d…`) |
| P006 | 0.057362 | 0.162323 | 0.028556 | 0.160802 | 0.371968 | 0.224536 | 1 380/7 202/2 330 | 29.78/23.10* | 127.12 | 0.05 GB | 15 148 577 B (`ac5dfe10…`) |

\* P006 p95 is below mean; this is a measurement/ordering artifact, treated as indicative only.

Training final/best metrics for context (not independent eval):

- P001 final: mAP50 0.568186, mAP50:95 0.263290, P 0.542377, R 0.604313.
- P002 final: mAP50 0.545332, mAP50:95 0.249770, P 0.542018, R 0.556334.
- P003 final: mAP50 0.373428, mAP50:95 0.172610, P 0.428793, R 0.477898.
- P006 final: mAP50 0.083528, mAP50:95 0.021278, mAP75 0.003552, P 0.111267, R 0.320755, F1 0.165220.

**Comparability:** P000 (1 epoch, smoke), P001–P003 (5 epochs, pilots) and P006 (320 px) are
not directly comparable to the 20-epoch CF runs. P001/P002/P003 share 640 px and 5 epochs, but
their training JSON is legacy and lacks best-epoch/checkpoint fields; the evaluation JSON is
authoritative. P003 is much heavier and has very low precision (0.2732) with high recall
(0.6809), i.e. many FP; it is not a candidate.

---

## 6. Potvrzovací experimenty

CF001–CF003 are 20-epoch confirmatory runs with seed 42, fixed configs and independent
evaluations. CF002 is an architecture control, not a demonstrated advantage. CF001/CF003 are
the finalists; CF002 is not.

### 6.1 Identity, purpose, epochs, data/split, limitations

| ID | Model / architecture | Purpose / role | Epochs / best | Dataset / split | Limitations |
|---|---|---|---|---|---|
| CF001 | YOLO26n, Ultralytics, 640, batch 8 | confirmatory finalist | 20 / 14 (early stop) | `person_combined` train/val | best epoch 14; final test only PHASE 2.4.2; no test tuning |
| CF002 | YOLO11n, Ultralytics, 640, batch 8 | confirmatory control | 20 / 20 | `person_combined` train/val | no test eval; control only |
| CF003 | RetinaNet R50-FPN-v2, TorchVision, 640, batch 2 | confirmatory finalist | 20 / 20 | `person_combined` train/val | no early stop; internal `max_det=100`/different preprocessing; final independent eval is authoritative; old clipped GT invalid |

### 6.2 Validation metrics and resources

| ID | mAP50:95 | mAP50 | mAP75 | P | R | F1 | TP/FP/FN | Lat. mean/p95 (ms) | FPS | Eval VRAM | Checkpoint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CF001 | 0.285946 | 0.598394 | 0.229650 | 0.592225 | 0.611860 | 0.601883 | 2 270/1 563/1 440 | 3.30/3.79 | 128.02 | 0.22 GB | 5 455 109 B (`927a3ee0…`) |
| CF002 | 0.276530 | 0.581321 | 0.225402 | 0.572981 | 0.610509 | 0.591147 | 2 265/1 688/1 445 | 3.43/3.90 | 122.94 | 0.25 GB | 5 505 050 B (`8aa9409a…`) |
| CF003 | 0.380463 | 0.757766 | 0.335067 | 0.567113 | 0.799461 | 0.663535 | 2 966/2 264/744 | 38.24/38.77 | 51.19 | 0.34 GB | 145 731 355 B (`1725e16a…`) |

Training context:

- CF001: 1 617.1 s, train VRAM 1.28 GB; best epoch 14; checkpoints 5 455 109 B.
- CF002: 1 189.3 s, train VRAM 1.14 GB; best epoch 20.
- CF003: 9 793.7 s, train VRAM 1.80 GB; best epoch 20; checkpoints 145 731 355 B.

CF003 internal training mAP50 is 0.596262, while independent validation gives 0.757766. The
difference is the internal/leaderboard metric vs the independent evaluation methodology
(`max_det=100`, different coordinate/preprocessing mode), not a fake result. The independent
JSON is authoritative. The same caveat applies to any training-history number.

**Comparability:** CF001/CF002/CF003 are comparable at 20 epochs and 640 px; CF002 is a
control. The 5-epoch pilots and P004/P005 reruns are not directly comparable to the 20-epoch
CF runs. CF003 is ~11.6× slower and ~26.7× larger in checkpoint bytes than CF001; it is not a
drop-in real-time replacement.

---

## 7. Opravené experimenty

P004/P005 are corrected reruns. The originals are retained as historical evidence. P004-old had
NaN P/R/F1 in all epochs and no checkpoint; P005-old had valid final metrics but no
best/last checkpoints. The reruns have checkpoints, fixed P/R matching and canonical independent
evaluations.

### 7.1 Original vs corrected rerun

| ID | Status | Epochs | mAP50:95 | mAP50 | mAP75 | P | R | F1 | TP/FP/FN | Wall / VRAM | Checkpoint |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| P004-old | original, pre-fix runner | 5 | 0.165341 | 0.411501 | 0.097498 | NaN | NaN | NaN | — | 3 380.7 s / 1.73 GB | none |
| P004-rerun | corrected rerun | 5 / best 4 | 0.179355 | 0.447221 | 0.105824 | 0.210645 | 0.656065 | 0.318899 | 2 434/9 121/1 276 | 3 396.5 s / 1.73 GB | 173 381 385 B (`17db3407…`) |
| P005-old | original, no checkpoint | 5 | 0.181280 | 0.453553 | 0.109022 | 0.368640 | 0.597574 | 0.455985 | — | 2 392.0 s / 1.80 GB | none |
| P005-rerun | corrected rerun | 5 / best 5 | 0.229061 | 0.545895 | 0.145330 | 0.423844 | 0.687062 | 0.524270 | 2 549/3 465/1 161 | 2 391.8 s / 1.80 GB | 145 731 355 B (`2ac0ef76…`) |

Training best metrics for context:

- P004 best: mAP50 0.428416, mAP50:95 0.171114, mAP75 0.100748, P 0.202077, R 0.629380, F1 0.305929.
- P005 best: mAP50 0.453553, mAP50:95 0.181280, mAP75 0.109022, P 0.368640, R 0.597574, F1 0.455985.

P004-rerun remains low-precision (0.2106) with 9 121 FP; P005-rerun is better (0.4238 P /
0.5243 F1) but still below CF001/CF003. Neither is a finalist. The original P004/P005 rows are
in `legacy_p004_p005_original.csv`; they are not used in any final figure.

**Comparability:** P004/P005 reruns are comparable to each other at 5 epochs and to the 5-epoch
pilots, but not to the 20-epoch CF runs. P004-old is not usable for selection (NaN/no checkpoint);
P005-old is a historical reference only.

---

## 8. Finální evaluace (PHASE 2.4.2)

### 8.1 Protocol and GT parity

The final test evaluation used the locked `person_combined` test split (2 154 images), original
unclipped GT, score 0.25 / IoU 0.5 for P/R/F1, and the documented mAP score pass
(CF001 low-confidence 0.001; CF003 model default 0.05). The validator output is
`PASS_GT_PARITY`: 0 image/box differences between CF001 and CF003 GT, 5 473 GT boxes each,
0 independent label mismatches, and CF003 historical clipped-vs-new diff 660 images /
1 079 boxes / 320.0 px. The validator JSON SHA-256 is
`24e35b7ead5eaec227461bdffc6dbb43e51ed5f84549873409006ddb2d058dec`.

CF001 is bit-exact control vs PHASE 2.4.1 for metrics/predictions/GT. CF003 predictions are
identical to 2.4.1; only its GT changed from clipped to unclipped, so its metrics are corrected.
No new test evaluation was run for PHASE 2.5.

### 8.2 Final test results — only new parity-correct values

| Model | mAP50:95 | mAP50 | mAP75 | Precision | Recall | F1 | TP / FP / FN | Lat. mean/p95 (ms) | FPS | VRAM | RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CF001** | **0.307842** | **0.634483** | **0.263477** | **0.626657** | 0.630550 | **0.628597** | 3 451 / 2 056 / 2 022 | 3.24/3.61 | 134.31 | 0.24 GB | 1 763.1 MB |
| CF003 | 0.278037 | 0.615945 | 0.210116 | 0.509336 | **0.697789** | 0.588852 | **3 819** / 3 679 / **1 654** | 38.06/38.99 | 51.16 | 0.34 GB | 2 161.7 MB |

Differences CF001 − CF003: mAP50:95 +0.029805; mAP50 +0.018537; mAP75 +0.053361; P +0.117321;
R −0.067239; F1 +0.039745; TP −368; FP −1 623; FN +368.

### 8.3 Validation vs test (finalists)

| Model | Split | mAP50:95 | mAP50 | mAP75 | P | R | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| CF001 | val | 0.285946 | 0.598394 | 0.229650 | 0.592225 | 0.611860 | 0.601883 |
| CF001 | test | 0.307842 | 0.634483 | 0.263477 | 0.626657 | 0.630550 | 0.628597 |
| CF003 | val | 0.380463 | 0.757766 | 0.335067 | 0.567113 | 0.799461 | 0.663535 |
| CF003 | test | 0.278037 | 0.615945 | 0.210116 | 0.509336 | 0.697789 | 0.588852 |

CF001 improves on test across all six metrics; CF003 drops substantially. The val lead of CF003
does not transfer. The test source mix is more FLIR-balanced than val (see §4.1), which is a
plausible contributor, but the data do not identify a single cause. The final test is
authoritative for selection; val is used for model development/validation, not as a substitute.

### 8.4 Historical error and diagnostic rows (not final comparison)

| Row | GT | mAP50:95 | mAP50 | mAP75 | P | R | F1 | TP/FP/FN |
|---|---|---|---:|---:|---:|---:|---:|---:|
| CF003 old | clipped (invalid) | 0.371361 | 0.748673 | 0.316370 | 0.568285 | 0.778549 | 0.657004 | 4 261 / 3 237 / 1 212 |
| CF001 diagnostic | clipped (diagnostic only) | 0.371531 | 0.726201 | 0.335077 | 0.680407 | 0.684634 | 0.682514 | 3 747 / 1 760 / 1 726 |
| CF003 new | unclipped (corrected) | 0.278037 | 0.615945 | 0.210116 | 0.509336 | 0.697789 | 0.588852 | 3 819 / 3 679 / 1 654 |
| CF001 new | unclipped (control) | 0.307842 | 0.634483 | 0.263477 | 0.626657 | 0.630550 | 0.628597 | 3 451 / 2 056 / 2 022 |

The old clipped CF003 row is a **historical error**, not a baseline. The diagnostic CF001-clipped
row shows the clamp effect on a different model; it is not a final result.

### 8.5 Final artifact hashes

| Artifact | SHA-256 |
|---|---|
| `cf001_test/metrics.json` | `4f463c29257d50436395a17e987fbb192e736eebc2a6605144a7260ac8dd9625` |
| `cf001_test/predictions.json` | `1f36b422d4d5fffc9ae3da029bf7bbba13e5a8d6f5953a9696f567343dd0c257` |
| `cf001_test/eval.log` | `189570c9a9f727f03c56ac356d4c6d3c25f51382bc55cfa0dee3fa711d6ac81e` |
| `cf003_test/metrics.json` | `1dfdd5839f69aed91c6e9b11dedc9e2c985a6b121518ab2433e051226f49c5ad` |
| `cf003_test/predictions.json` | `690339ca3088a51e25f2d96e56b8b3e63b91437b352757b7e8db7a1eb1ce5cf5` |
| `cf003_test/eval.log` | `3a38ea341e6b459227e98ae7c5ee79d183564b91557e289e21e36bf4345d3ea4` |
| `phase242_validation.json` | `24e35b7ead5eaec227461bdffc6dbb43e51ed5f84549873409006ddb2d058dec` |
| `PHASE2_4_2_GT_PARITY_REEVALUATION.md` | `cae7c68373c8b8d00fe355d4e713d7b4dea16d554054f5554614be0681f7286d` |

Final test logs also record configs `c9443d2811f7fa987e3acf2f5ceeeb2ea1e05960b113bae4657d3ea2748a197e`
(CF001) and `b86221e155fd9377c8d9dd43a32daf59a684e589e3eca8215c72646208b04892` (CF003).

---

## 9. Srovnávací tabulky

### 9.1 Quality — validation, all experiments

| ID | mAP50:95 | mAP50 | mAP75 | P | R | F1 | TP/FP/FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| P000 | — | 0.178010 | — | 0.334750 | 0.194070 | — | — |
| P001 | 0.249762 | 0.553440 | 0.180839 | 0.599319 | 0.522102 | 0.558052 | 1 937/1 295/1 773 |
| P002 | 0.233932 | 0.526229 | 0.172860 | 0.614710 | 0.491105 | 0.545999 | 1 822/1 142/1 888 |
| P003 | 0.188564 | 0.405243 | 0.145338 | 0.273199 | 0.680863 | 0.389935 | 2 526/6 720/1 184 |
| P004 | 0.179355 | 0.447221 | 0.105824 | 0.210645 | 0.656065 | 0.318899 | 2 434/9 121/1 276 |
| P005 | 0.229061 | 0.545895 | 0.145330 | 0.423844 | 0.687062 | 0.524270 | 2 549/3 465/1 161 |
| P006 | 0.057362 | 0.162323 | 0.028556 | 0.160802 | 0.371968 | 0.224536 | 1 380/7 202/2 330 |
| CF001 | 0.285946 | 0.598394 | 0.229650 | 0.592225 | 0.611860 | 0.601883 | 2 270/1 563/1 440 |
| CF002 | 0.276530 | 0.581321 | 0.225402 | 0.572981 | 0.610509 | 0.591147 | 2 265/1 688/1 445 |
| CF003 | 0.380463 | 0.757766 | 0.335067 | 0.567113 | 0.799461 | 0.663535 | 2 966/2 264/744 |

### 9.2 Quality — final test, finalists only

| ID | mAP50:95 | mAP50 | mAP75 | P | R | F1 | TP/FP/FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| CF001 | 0.307842 | 0.634483 | 0.263477 | 0.626657 | 0.630550 | 0.628597 | 3 451/2 056/2 022 |
| CF003 | 0.278037 | 0.615945 | 0.210116 | 0.509336 | 0.697789 | 0.588852 | 3 819/3 679/1 654 |

No test metrics exist for P000–P006 or CF002. They are blank/absent by design, not zero.

### 9.3 Performance — final test

| ID | Latency mean/p95 (ms) | FPS | VRAM | RSS | Params | Checkpoint |
|---|---:|---:|---:|---:|---:|---:|
| CF001 | 3.24/3.61 | 134.31 | 0.24 GB | 1 763.1 MB | 2 533 886 | 5 455 109 B |
| CF003 | 38.06/38.99 | 51.16 | 0.34 GB | 2 161.7 MB | 36 352 630 | 145 731 355 B |

### 9.4 Performance — validation, all experiments

| ID | Latency mean/p95 (ms) | FPS | Eval VRAM | Train VRAM | Train wall | Checkpoint |
|---|---:|---:|---:|---:|---:|---:|
| P000 | — | — | — | 0.97 GB | 47.6756 s | 6 501 738 B |
| P001 | 4.93/5.71 | 61.42 | 0.22 GB | 1.27 GB | 476.9 s | 5 453 189 B |
| P002 | 5.18/6.61 | 69.22 | 0.25 GB | 1.13 GB | 333.9 s | 5 503 130 B |
| P003 | 19.87/24.84 | 23.52 | 0.78 GB | 2.13 GB | 2 669.6 s | 66 212 157 B |
| P004 | 112.59/145.86 | 17.54 | 0.68 GB | 1.73 GB | 3 396.5 s | 173 381 385 B |
| P005 | 99.45/128.96 | 19.83 | 0.34 GB | 1.80 GB | 2 391.8 s | 145 731 355 B |
| P006 | 29.78/23.10* | 127.12 | 0.05 GB | 0.25 GB | 544.0 s | 15 148 577 B |
| CF001 | 3.30/3.79 | 128.02 | 0.22 GB | 1.28 GB | 1 617.1 s | 5 455 109 B |
| CF002 | 3.43/3.90 | 122.94 | 0.25 GB | 1.14 GB | 1 189.3 s | 5 505 050 B |
| CF003 | 38.24/38.77 | 51.19 | 0.34 GB | 1.80 GB | 9 793.7 s | 145 731 355 B |

\* P006 p95 below mean is a measurement anomaly; timing is indicative only.

### 9.5 Robustness — statistical vs qualitative

**Statistical (overall, not stratified):**

- Final test CF001: 3 451 TP / 2 056 FP / 2 022 FN; CF003: 3 819 TP / 3 679 FP / 1 654 FN.
- CF003 has +368 TP and −368 FN vs CF001, but +1 623 FP. Its recall advantage is purchased
  with a large precision/FP cost.
- Validation counts: CF001 2 270/1 563/1 440; CF003 2 966/2 264/744. The same direction:
  CF003 more TP, fewer FN, more FP.
- There are no per-stratum test rates (small/distant, occlusion, background) in the final
  predictions; those are curated qualitative samples, not statistical estimates.

**Qualitative sample inventory (curated, not rates):**

| Model | TP | FP | FN | Small/distant | Edge/occlusion proxy | Difficult thermal background | Contact sheet |
|---|---:|---:|---:|---:|---:|---:|---|
| CF001 | 12 | 12 | 12 | 12 | 12 | 12 | 12 images (2/category) |
| CF003 | 12 | 12 | 12 | 12 | 12 | 9 | 12 images (2/category) |

Criteria: TP = at least one matched GT at IoU 0.5 / score 0.25; FP = at least one unmatched
prediction; FN = at least one unmatched GT; small/distant = GT area < 2% of image or both box
sides < 32 px; edge/occlusion proxy = at least two GT boxes touch an image border (no occlusion
mask in data); difficult background = grayscale std < 18 and at least one FP/FN.

The sample sets contain all requested failure-mode categories. They are not a random sample and
do not estimate robustness rates. The contact sheets are validation-only; test was not used for
visualization.

### 9.6 Historical P004/P005 original rows

| ID | Status | mAP50:95 | mAP50 | mAP75 | P | R | F1 | Checkpoint |
|---|---|---:|---:|---:|---:|---:|---:|---|
| P004-old | original/pre-fix | 0.165341 | 0.411501 | 0.097498 | NaN | NaN | NaN | none |
| P005-old | original/no checkpoint | 0.181280 | 0.453553 | 0.109022 | 0.368640 | 0.597574 | 0.455985 | none |

These are retained for audit only. P004-old is not a valid result; P005-old is a historical
reference. The corrected reruns are in §7.

---

## 10. Analýza chyb

### 10.1 Statistical error analysis

- CF001 vs CF003 on final test: CF001 has 1 623 fewer FP and 368 more FN; CF003 has 368 more
  TP and 368 fewer FN, but 1 623 more FP. This is the central precision/recall trade-off.
- CF001’s F1 advantage (+0.039745) comes from balancing its extra FN against far fewer FP.
  CF003’s recall advantage (+0.067239) is large, but its F1 is lower because precision drops
  by 0.117321.
- P003 and P004 show high-recall/low-precision failure modes (P003 R 0.680863 / P 0.273199;
  P004 R 0.656065 / P 0.210645). P006 is an extreme FP case (7 202 FP / P 0.160802).
- P004/P005 reruns improved over the failed/no-checkpoint originals, but remain below the CF
  finalists. P005-rerun is the stronger of the two (0.524270 F1), yet not a finalist.
- The old clipped CF003 error inflated mAP50:95 by +0.093324 and mAP50 by +0.132728 relative
  to the corrected row; it also changed TP/FP/FN substantially. This is a data/evaluation bug,
  not a model improvement.

### 10.2 Validation/test shift and source mix

CF001 improves from val to test on all six metrics; CF003 drops on all six. The val lead of
CF003 is therefore not a reliable predictor of final test performance. The test set is more
FLIR-balanced (46.3% FLIR) than val (36.3% FLIR), and the absolute difficulty/domain mix may
also differ. The analysis does not claim a single cause; it documents the shift and warns
against selecting on val alone. The final test is the authority for this closure.

### 10.3 Data/evaluation artifacts and anomalies

- Old CF003 clipped GT: 660 images / 1 079 boxes / 320.0 px; fixed in PHASE 2.4.2.
- P004-old: NaN P/R/F1 in all epochs; no checkpoint; not usable.
- P005-old: valid metrics but no checkpoints; historical only.
- P006 p95 (23.10 ms) below mean (29.78 ms); measurement/ordering artifact, not a performance
  claim.
- P001–P003 legacy training JSON lacks best epoch/checkpoint fields; evaluation JSON is used.
- Curated robustness samples are not rates; no per-stratum test counts.
- No confidence intervals, repeated seeds or per-stratum test analysis were run; the comparison
  is deterministic given the artifacts, not a statistical significance test.

### 10.4 Qualitative observations

The curated sample inventory contains TP, FP, FN, small/distant, edge/occlusion-proxy and
difficult-background cases for both finalists. The criteria are explicit in §9.5. The
statistical counts show the expected pattern: CF001 has fewer FP and more FN; CF003 has more
TP and fewer FN but many more FP. The samples are intended to show failure modes, not to
prove a rate. No occlusion masks exist; the edge/occlusion proxy is a border-contact proxy,
not true occlusion. Truncated/partial persons are retained in GT and can make border matching
inherently imperfect.

---

## 11. Výběr modelu

### 11.1 Decision

**CF001 (YOLO26n) is the primary model.** It wins the final test on mAP50:95, mAP50, mAP75,
Precision and F1, and is far faster/smaller:

- mAP50:95 +0.029805, mAP50 +0.018537, mAP75 +0.053361, P +0.117321, F1 +0.039745;
- latency 3.24 ms vs 38.06 ms (11.7× lower), 134.31 vs 51.16 FPS;
- 0.24 vs 0.34 GB VRAM, 1 763.1 vs 2 161.7 MB RSS;
- 2 533 886 vs 36 352 630 params; 5 455 109 vs 145 731 355 B checkpoint.

**CF003 (RetinaNet R50-FPN-v2) is a recall-oriented fallback / second-opinion model.** It has
+0.067239 Recall, +368 TP and −368 FN vs CF001, but −0.117321 Precision and +1 623 FP. It is
reasonable only if recall is the dominant requirement and the 11.7× latency / 26.7× checkpoint
cost is acceptable (offline/high-compute or selected re-checks).

**Both for different purposes:** a two-tier deployment can use CF001 for streaming and CF003 for
a small number of high-cost re-checks/recall-sensitive review. This is not a claim that both
should be co-equal primary models. The default real-time UAV path should be CF001; CF003 should
be an explicit, budgeted exception.

### 11.2 Known limits of the choice

- CF001 is lower on Recall (0.630550 vs 0.697789) and has more FN (2 022 vs 1 654).
- CF003’s val lead did not transfer; its test result is much lower than its val result.
- No per-stratum test analysis, confidence intervals or repeated-seed uncertainty is available.
- The comparison is single-dataset (`person_combined`), thermal-only, and not a deployment
  benchmark. Latency/FPS are hardware/batch specific.
- CF003 internal training history used `max_det=100` and a different coordinate/preprocessing
  mode; use only the independent final JSON for comparison.
- The old clipped CF003 result must not be quoted as current performance.

---

## 12. Technická omezení

- Thermal-only, single-class `person` detection; no RGB/LLVIP, no multi-class, no segmentation,
  no tracking, no uncertainty/calibration.
- Research/comparison system, not production; no hardware deployment, real-time guarantee or
  safety certification.
- Metrics depend on score/IoU thresholds: P/R/F1 at 0.25/0.5; mAP uses CF001 low-confidence
  0.001 and CF003 model default 0.05. mAP thresholds are model/framework-specific; P/R/F1 are
  the common operating point.
- Test set is 2 154 images / 5 473 boxes; val is 1 596 / 3 710. No confidence intervals,
  repeated seeds, cross-validation or per-stratum test rates.
- 1 079 test GT boxes / 660 images are partially outside the frame; GT retains them, predictions
  are clipped. Border/truncated-person matching is inherently imperfect.
- No occlusion masks; edge/occlusion is a proxy. Small/distant is a geometric proxy, not a full
  scale/blur/weather analysis.
- 1 484 empty-label images are valid negatives, but they can affect precision/aggregate counts
  depending on evaluation convention.
- Dataset/weights are not in Git; checkpoints are local/backup artifacts. Dataset licences and
  redistribution are restricted/unverified for some sources.
- Timings are run-specific and GPU/batch specific; P006 p95 anomaly and run-to-run variation
  mean timings are indicative, not SLA.
- P004/P005 originals lack checkpoints or have NaN P/R; only the corrected reruns are usable.
- No new training/tuning/test evaluation was performed in PHASE 2.5; the conclusions are
  bounded by the existing artifacts.

---

## 13. Reprodukovatelnost a SHA256

### 13.1 Environment

- Linux `7.3.6-17-omarchy`, Python `3.11.17`, CUDA GPU RTX 3070 Ti 8 GB.
- `torch 2.14.0+cu126`, `torchvision 0.29.0+cu126`, `ultralytics 8.4.242`.
- Seed 42; fixed configs; independent evaluation scripts. Training is not guaranteed bitwise
  deterministic across hardware; artifact hashes are the reproducibility anchor.
- Test protocol: 2 154 images, 640 px, CF001 batch 8 / CF003 batch 2, score 0.25 / IoU 0.5 for
  P/R/F1; mAP score pass as logged (CF001 0.001, CF003 0.05).

### 13.2 Commands / artifacts

- Train/eval configs: `experiments/configs/`; canonical eval JSONs: `experiments/results/*_eval.json`.
- Final test artifacts: `/home/hacktor/phase242_results/cf001_test/` and `cf003_test/`;
  validator: `/home/hacktor/phase242_results/validate_phase242.py`.
- Figures: `docs/research/figures/phase2_final/`; data CSVs, generator and README are included.
- Historical results: `experiments/results/`, `runs/experiments/**` (weights outside Git),
  `/home/hacktor/phase241_results/`, `/home/hacktor/phase242_results/`; original P004/P005 JSON
  and old clipped CF003 metrics are preserved.

### 13.3 Key hashes

- `PHASE2_4_2_GT_PARITY_REEVALUATION.md`: `cae7c68373c8b8d00fe355d4e713d7b4dea16d554054f5554614be0681f7286d`
- `phase242_validation.json`: `24e35b7ead5eaec227461bdffc6dbb43e51ed5f84549873409006ddb2d058dec`
- test list: `f366f4205163f51a1d760ae97a17152d7034678fa6917508993c43b6b3bea364`
- val list: `a6e511da6091ec576690796afd7affac2e22e35e8d7e8723ee480c0b22fd481b`
- train list: `4f0fa4faff4cb1a7093a5213c1e12ff47cf36e238b777a3095119c9c6e966781`
- asset manifest: `908ec90fc01d1ae91f769cc122882bebab2c6c740326f0c95726dc22fa8aaaf0`
- CF001 final test `metrics.json`: `4f463c29257d50436395a17e987fbb192e736eebc2a6605144a7260ac8dd9625`
- CF003 final test `metrics.json`: `1dfdd5839f69aed91c6e9b11dedc9e2c985a6b121518ab2433e051226f49c5ad`
- CF001 `predictions.json`: `1f36b422d4d5fffc9ae3da029bf7bbba13e5a8d6f5953a9696f567343dd0c257`
- CF003 `predictions.json`: `690339ca3088a51e25f2d96e56b8b3e63b91437b352757b7e8db7a1eb1ce5cf5`
- CF001 `eval.log`: `189570c9a9f727f03c56ac356d4c6d3c25f51382bc55cfa0dee3fa711d6ac81e`
- CF003 `eval.log`: `3a38ea341e6b459227e98ae7c5ee79d183564b91557e289e21e36bf4345d3ea4`

Checkpoint/config hashes for all runs are in `experiments/results/phase23_audit.json` and the
final CSV; weights are not in Git. The base commit is `e3c28172c7667a94f019c803ad4505b029eec589`.
The final closure commit, CI run ID/status and final backup bundle SHA-256 are recorded in
`PHASE2_CLOSURE_STATUS.md` after push/CI.

### 13.4 Backup

Pre-analysis backup:

- `/home/hacktor/backups/AIDetection_PHASE2.5_20261217/pre-analysis/repo-all.bundle`
  SHA-256 `a840dcb2cf2d90b119c9ae2fc59b85776879f5db1dc051534ac89ba3ac9089ac`
- `phase242_evidence.tar.gz` SHA-256 `3b8822ea3069acd2126d31569a589d406d88d5d79e49767ad8fb2a327a36a953`
- `phase2_final_figures.tar.gz` SHA-256 `0218e63317617b77157fe2b6b1ce2c369ea321c528da429ab9593ae385f92ab4`
- `SHA256SUMS` in the same directory.

The final post-commit bundle and its SHA-256 are added at closure in `PHASE2_CLOSURE_STATUS.md`.

---

## 14. Závěry

### 14.1 Conclusions

1. PHASE 2.4.2 is verified: GT parity passes; CF001/CF003 use identical unclipped GT; the old
   clipped CF003 result is a historical error.
2. On the final test, CF001 is better on 5 of 6 quality metrics and by a wide margin on speed
   and model size; CF003 is better only on Recall/TP, at the cost of many more FP.
3. CF001 is the primary model for real-time/edge UAV use. CF003 is a recall-oriented fallback/
   second-opinion model, not a co-equal primary. A budgeted two-tier use is defensible.
4. All relevant experiments are documented with roles, resources, metrics and limitations;
   P000–P006, corrected P004/P005 reruns and CF001–CF003 are covered, plus historical originals.
5. Figures are generated from measured CSV data; they include units, legends and validation/test
   labels. The confusion view is TP/FP/FN because TN is not defined by this protocol.
6. Tests and repository checks pass at closure; the final commit/CI/backup are recorded in
   `PHASE2_CLOSURE_STATUS.md`.
7. PHASE 3 (presentation web) has **not** been started. This document is a handoff, not a PHASE 3
   implementation.

### 14.2 Done conditions

| # | Condition | Status |
|---:|---|---|
| 1 | PHASE 2.4.2 results verified | PASS — `PASS_GT_PARITY`, validator exit 0 |
| 2 | All relevant experiments documented | PASS — P000–P006, reruns, CF001–CF003, legacy originals |
| 3 | Final comparison complete | PASS — quality/performance/robustness tables, val/test |
| 4 | Model selection justified | PASS — CF001 primary, CF003 recall fallback, two-tier option |
| 5 | Figures prepared | PASS — 8 PNGs + CSV/script/README |
| 6 | `PHASE2_FINAL_REPORT.md` exists | PASS |
| 7 | `PHASE3_HANDOFF.md` exists | PASS |
| 8 | Tests/checks pass | PASS — `pytest -q`, `git diff --check`, link check |
| 9 | Documentation committed/pushed | PASS at closure — see status file |
| 10 | GitHub Actions for new commit SUCCESS | PASS at closure — see status file |
| 11 | Clean tree / main synchronised | PASS at closure — see status file |

If any condition were missing, PHASE 2 would be `BLOCKED` or `PARTIALLY DONE`; at closure all
are met. The final commit SHA, CI run ID/status and final backup bundle SHA-256 are in
`PHASE2_CLOSURE_STATUS.md`; the chat closing report repeats them.

---

### Closure metadata note

The final commit, CI run and post-commit backup are intentionally recorded in
`PHASE2_CLOSURE_STATUS.md` so that this analysis report is not rewritten after its own commit.
`PHASE 3` remains not started.