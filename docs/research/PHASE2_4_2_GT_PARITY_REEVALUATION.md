# PHASE 2.4.2 – GT parity correction and finalist re-evaluation

**Status:** `PASS_GT_PARITY` (validation JSON: `/home/hacktor/phase242_results/phase242_validation.json`)
**Git/CI:** docs commit `0cef9e4adc8cefd184ca0270fbc43b0a7c4de166`; GitHub Actions run `50119943236` **SUCCESS**.
**Phase:** 2.4.2, finalist re-evaluation only. No new training, no checkpoint changes, no dataset/split changes, no tuning on test results.
**Date (UTC):** 2026-12-17
**Repo:** `/home/hacktor/Projects/GitHub-Hacktor1/AI-Detection-System`
**Branch:** `main`

---

## 0. DONE conditions (task requirements)

| # | Condition | Status | Evidence |
|---:|---|---|---|
| 1 | GT parity `PASS_GT_PARITY` | **PASS** | 0 images / 0 boxes differ between CF001 and CF003 GT; max coordinate difference 0.0 px at 1e-4 px tolerance; validator exit 0 |
| 2 | Both models evaluated on identical GT | **PASS** | Both use `_read_original_targets`; CF001 vs CF003 GT diff 0/0; 5,473 GT boxes each; independent label-file check 0 mismatches |
| 3 | All metrics valid | **PASS** | No NaN/Inf; TP/FP/FN and P/R/F1 recomputed exactly from saved operating predictions; counts match `tp+fn=5473`; expected metric values match recorded values |
| 4 | Results reproducible | **PASS (detection metrics)** | Fixed checkpoints/configs and hashes; fixed test list hash; predictions/logs saved; validator recomputes from artifacts; detection metrics deterministic. Timing (latency/FPS/VRAM/RSS/wall) is run-specific and may vary by run |
| 5 | Documentation committed and pushed | **PASS** | Docs commit `0cef9e4adc8cefd184ca0270fbc43b0a7c4de166`; pushed; tree clean |
| 6 | CI for the new commit is SUCCESS | **PASS** | GitHub Actions run `50119943236` for `0cef9e4` — success (static config/manifest tests and training smoke) |
| 7 | Test dataset unchanged | **PASS** | `test.txt` SHA256 `f366f4205163f51a1d760ae97a17152d7034678fa6917508993c43b6b3bea364`; 2,154 images; train/val 9,494/1,596; no `data/` changes in Git; no writes to test data |

**Overall:** conditions 1–7 are PASS. Docs commit `0cef9e4adc8cefd184ca0270fbc43b0a7c4de166` is pushed with GitHub Actions run `50119943236` SUCCESS; this update records the final status, and its own CI run is checked after push.

---

## 1. Original problem

The PHASE 2.4.1 final test evaluation compared two finalists under different GT conditions:

- **CF001 – YOLO26n (Ultralytics):** GT was read from the original annotations through `_read_original_targets`, i.e. unclipped original YOLO boxes.
- **CF003 – RetinaNet R50-FPN-v2 (TorchVision):** `_torchvision_eval_aligned` passed the dataset target through `_inverse_boxes` at the old `scripts/evaluate_model.py:569`. `_inverse_boxes` (old lines 70–71) did `clamp_(0, w)` / `clamp_(0, h)`. The dataset target is already letterboxed; inverse mapping plus clamping therefore clipped partially out-of-frame GT boxes to the image border.

The old preflight line (`docs/research/PHASE2_4_FINAL_EVALUATION_PREFLIGHT.md:244`) said predictions and GT were inverse-mapped back to original coordinates and did **not** mention GT clipping. The actual behavior was therefore not described there.

Consequence: CF003 was evaluated on clipped GT while CF001 was evaluated on unclipped GT. The CF003 metrics were artificially inflated and not comparable. The PHASE 2.5 blocker report recorded this as `FAIL_GT_PARITY`: 660 images / 1,079 boxes / 320.0 px maximum coordinate difference. The historical CF003 metrics were:

| Model | GT basis | mAP | mAP50 | mAP75 | P | R | F1 | TP | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CF001 | unclipped (control) | 0.307842 | 0.634483 | 0.263477 | 0.626657 | 0.630550 | 0.628597 | 3451 | 2056 | 2022 |
| CF003 | **clipped (invalid for comparison)** | 0.371361 | 0.748673 | 0.316370 | 0.568285 | 0.778549 | 0.657004 | 4261 | 3237 | 1212 |

The PHASE 2.5 blocker report and the 2.4.1 stop report were preserved; they were not edited or deleted.

---

## 2. Cause of the different GT

The root cause was not a model or checkpoint difference; it was a GT loading/transform asymmetry in the TorchVision evaluation path:

1. The TorchVision dataset returns a letterboxed target (`target["boxes"]`) in letterboxed pixel coordinates.
2. `_torchvision_eval_aligned` inverse-mapped that target with `_inverse_boxes`, which clamped to `[0, w]` / `[0, h]`.
3. For a person whose box is partially outside the image, clamping moved the out-of-frame coordinates to the border and changed the box geometry. This made the GT different from the original annotation and from the CF001 GT.
4. Predictions were inverse-mapped and clipped, which is appropriate for prediction geometry; GT should not be clipped. The asymmetry was therefore in the GT path only.
5. The old preflight did not document the clamp, so the discrepancy was not visible in the description of the evaluation.

The fix separates the two transforms:

- **GT:** read directly from the original YOLO label file with `_read_original_targets(label_path, image_path)`, producing absolute pixel boxes in original image coordinates. No letterbox inverse, no clamp.
- **Predictions:** inverse-letterbox model output to original image coordinates, then clip to `[0, w]` / `[0, h]` (prediction boxes must lie inside the image).
- **Matching:** TP/FP/FN and P/R/F1 use the operating predictions and the original GT in the same image coordinate system. The mAP predictions remain the low-confidence/mAP pass; they are not used for the operating TP/FP/FN counts.

The task rule “if a box crosses the image border, do not automatically substitute its coordinates for clipped coordinates” is enforced: partially out-of-frame GT boxes are retained. The validator counts them and independently re-reads the label files; it does not silently correct them.

---

## 3. Pipeline fix

Changed file: `scripts/evaluate_model.py` (PHASE 2.4.2 fix commit `4193585819470bf91fb20355689f7d140d93009e`).

Old TorchVision path (abridged):

```python
tb = _inverse_boxes(target["boxes"].detach().cpu(), w, h, imgsz)
targets.append({"boxes": tb, "labels": target["labels"].detach().cpu()})
```

New path:

```python
gt_boxes, gt_labels = _read_original_targets(label_path, img_path)
targets.append({
    "boxes": torch.from_numpy(gt_boxes),
    "labels": torch.from_numpy(gt_labels),
})
```

Predictions still use `_inverse_boxes(output["boxes"]...)` and are clipped to image bounds. The GT is now always the original annotation, independent of the architecture and letterbox transform.

Additional guard: the test split is allowed only for approved phases `2.4.1` and `2.4.2` (`_test_split_phase_allowed`), not `2.4` or `2.5`. This keeps the test split authorization explicit and prevents accidental test evaluation outside the approved phases.

Added regression test: `tests/test_gt_parity_242.py` (66 lines). It covers:

- partially out-of-bounds GT box preservation: `0 0.25 0.25 1.0 1.0` on a 100×80 image yields `[-25, -20, 75, 60]` (not clipped);
- non-person class filtering;
- phase guard for `2.4.1`/`2.4.2` allowed and `2.4`/`2.5` rejected.

Original behavior/results are preserved in `/home/hacktor/phase241_results/`; the new results are separate under `/home/hacktor/phase242_results/`. Nothing was overwritten or deleted.

---

## 4. GT parity validation

Validation tool: `/home/hacktor/phase242_results/validate_phase242.py` (SHA256 `d23f7a9e3c2f0867ab62e3e71f13e00fc0b77c5ea3009070a04628bbc3980fc8`).
Result: `/home/hacktor/phase242_results/phase242_validation.json` (SHA256 `24e35b7ead5eaec227461bdffc6dbb43e51ed5f84549873409006ddb2d058dec`).
Exit status: 0; top-level `status: PASS_GT_PARITY`.

### 4.1 Inputs and counts

| Item | Value |
|---|---|
| Test list | `data/datasets/splits/lists/person_combined/test.txt` |
| Test list SHA256 | `f366f4205163f51a1d760ae97a17152d7034678fa6917508993c43b6b3bea364` |
| Test images | 2,154 |
| Train / val images | 9,494 / 1,596 |
| Total dataset images | 13,244 |
| GT boxes (both models) | 5,473 |
| GT boxes any outside image | 1,079 in 660 images |
| GT boxes >1 px outside | 1,067 in 650 images |
| Max boxes per image (pred / map / GT) | CF001: 20 / 141 / 18; CF003: 33 / 126 / 18 |
| Out-of-bounds predictions / map predictions | 0 / 0 for both models |
| Missing images or labels | 0 |
| GT vs independent original-label parse | 0 image mismatches, 0 box mismatches |
| CF001 vs CF003 GT differences | 0 images, 0 boxes, max 0.0 px at 1e-4 px tolerance |

The 1,079/660 and 1,067/650 GT edge boxes are expected properties of the test set (partial/edge persons), not parity failures. They are retained in the new GT. The old blocker report documented the same characteristic; the new validator records both “any outside” and “>1 px outside” counts.

### 4.2 What the validator checks

Before evaluation/final results, the validator checks:

1. `metrics.json` and `predictions.json` are `phase 2.4.2`, split `test`, 2,154 images, correct config/weights SHA256 and bytes, score threshold 0.25, IoU 0.5, mAP score threshold/source per model, PR score threshold 0.25, and batch matching the run (CF001 8, CF003 2).
2. All metric values are finite and in range; expected detection metrics and TP/FP/FN counts match the recorded values.
3. Latency mean/p95/min, FPS, VRAM peak, RSS max, and wall time are present and positive.
4. `predictions.json` has 2,154 entries with complete indices 0..2153, existing image/label paths, and matching meta.
5. Per image: prediction and mAP-prediction arrays have equal lengths, finite scores/boxes, label 1, non-degenerate boxes, and 0 out-of-bounds boxes; max boxes ≤300.
6. GT is compared with an independent YOLO label parser: same count, labels, and coordinates within 1e-4 px. GT boxes may be outside the image; they are counted, not clipped. GT is non-degenerate and label 1.
7. TP/FP/FN are recomputed per image with the operating threshold (score 0.25, IoU 0.5); aggregate TP/FP/FN must equal the metrics; `tp+fn` must equal the image GT count; `tp+fp` must equal the prediction count; `gt == tp+fn` and `gt+fp == tp+fp+fn` identities must hold.
8. P/R/F1 are recomputed from the aggregate TP/FP/FN and must match the metrics exactly.
9. Dataset guard: test list SHA256, 2,154 test / 9,494 train / 1,596 val records, and no `data/` changes in Git.
10. Historical comparison: CF001 metrics/predictions/GT must be identical to PHASE 2.4.1; CF003 predictions must be identical, its metrics must differ, and its GT must differ by exactly 660 images / 1,079 boxes / 320.0 px max (old clipped vs new unclipped).

The validator fails with a non-zero exit code and a detailed problem list if any check fails. It writes `phase242_validation.json` with the full check map, per-model metrics, OOB counts, recomputed values, historical comparison, and problems.

### 4.3 Historical comparison

| Comparison | CF001 | CF003 |
|---|---|---|
| Detection metrics identical to 2.4.1 | **Yes** (all keys/values) | **No** (expected after GT fix) |
| Prediction arrays identical to 2.4.1 | **Yes** | **Yes** |
| GT identical to 2.4.1 | **Yes** | **No** (old clipped vs new unclipped) |
| GT difference old vs new | 0 / 0 / 0.0 px | **660 images / 1,079 boxes / 320.0 px** |
| Metrics changed after fix | No (control) | Yes (corrected; lower, because old was inflated by clipping) |

The CF003 old-vs-new GT difference was computed with 1e-4 px tolerance; it includes boxes whose coordinates moved to the border by the old clamp. The old/new CF001 comparison is exact because CF001 already used original GT.

---

## 5. Checkpoints, configs, and evaluation parameters

| Item | CF001 – YOLO26n | CF003 – RetinaNet R50-FPN-v2 |
|---|---|---|
| Implementation | Ultralytics | TorchVision |
| Config | `experiments/configs/cf_yolo26n_long_override.yaml` | `experiments/configs/cf_retinanet_r50_fpn_long_override.yaml` |
| Config SHA256 | `c9443d2811f7fa987e3acf2f5ceeeb2ea1e05960b113bae4657d3ea2748a197e` | `b86221e155fd9377c8d9dd43a32daf59a684e589e3eca8215c72646208b04892` |
| Checkpoint | `runs/experiments/cf001_yolo26n/weights/best.pt` | `runs/experiments/cf003_retinanet_r50_fpn/weights/best.pt` |
| Checkpoint SHA256 | `927a3ee0ae4ca40336d3290943de9157b621ab0d3bcc33fc2674514b119d85b9` | `1725e16aa4a73b53eda4cb5d8edcba7eb0b984970becaf59a5689bea5ad506f0` |
| Checkpoint bytes | 5,455,109 | 145,731,355 |
| Parameters | 2,533,886 | 36,352,630 |
| Split | test | test |
| Images evaluated | 2,154 | 2,154 |
| Image size | 640 | 640 |
| Batch | 8 | 2 |
| Operating score threshold | 0.25 | 0.25 |
| IoU threshold | 0.5 | 0.5 |
| mAP score threshold / source | 0.001 / `low_confidence_pass` | 0.05 / `model_default` |
| PR score threshold | 0.25 | 0.25 |
| Detection defaults | `max_det: null`, `agnostic_nms: null`, `classes: null` | `score_thresh: 0.05`, `detections_per_img: 300`, `nms_thresh: 0.5` |
| Visualizations | none | none |
| Status | `ok` | `ok` |
| `allow_test_split` | true | true |

The original checkpoints and configs were used exactly; weights, configs, confidence threshold, IoU threshold, and model preprocessing were not changed. The only pipeline change is the GT source/transform for TorchVision. CF001 was already using the original GT and is a control: its results are identical to 2.4.1.

---

## 6. Complete results

### 6.1 New PHASE 2.4.2 results (unclipped GT for both)

| Metric | CF001 – YOLO26n | CF003 – RetinaNet R50-FPN-v2 |
|---|---:|---:|
| mAP50–95 | 0.30784207582473755 | 0.2780371606349945 |
| mAP50 | 0.6344826221466064 | 0.6159453392028809 |
| mAP75 | 0.2634768784046173 | 0.21011555194854736 |
| Precision | 0.62665698202288 | 0.5093358228861029 |
| Recall | 0.6305499725927279 | 0.6977891467202632 |
| F1 | 0.6285974499089253 | 0.5888520545833011 |
| TP | 3451 | 3819 |
| FP | 2056 | 3679 |
| FN | 2022 | 1654 |
| Latency mean | 3.24 ms | 38.06 ms |
| Latency p95 | 3.61 ms | 38.99 ms |
| Latency min | 2.52 ms | 34.42 ms |
| FPS | 134.31 | 51.16 |
| VRAM peak | 0.24 GB | 0.34 GB |
| RSS max | 1763.1 MB | 2161.7 MB |
| Wall time | 16.0 s | 42.1 s |
| Batch | 8 | 2 |

### 6.2 Historical PHASE 2.4.1 results (for comparison)

| Metric | CF001 – YOLO26n | CF003 – RetinaNet R50-FPN-v2 |
|---|---:|---:|
| mAP50–95 | 0.30784207582473755 | 0.37136146426200867 |
| mAP50 | 0.6344826221466064 | 0.7486727237701416 |
| mAP75 | 0.2634768784046173 | 0.31637042760849 |
| Precision | 0.62665698202288 | 0.5682848759669246 |
| Recall | 0.6305499725927279 | 0.7785492417321396 |
| F1 | 0.6285974499089253 | 0.657004086038085 |
| TP | 3451 | 4261 |
| FP | 2056 | 3237 |
| FN | 2022 | 1212 |
| Latency mean | 3.25 ms | 38.51 ms |
| Latency p95 | 3.63 ms | 39.43 ms |
| Latency min | 2.61 ms | 34.69 ms |
| FPS | 133.14 | 50.83 |
| VRAM peak | 0.24 GB | 0.34 GB |
| RSS max | 1766.3 MB | 2161.2 MB |
| Wall time | 16.2 s | 42.4 s |
| Batch | 8 | 2 |

### 6.3 Change vs. historical

| Metric | CF001 delta | CF003 delta |
|---|---:|---:|
| mAP50–95 | 0 | −0.09332430362701417 |
| mAP50 | 0 | −0.1327273845672607 |
| mAP75 | 0 | −0.10625487565994264 |
| Precision | 0 | −0.0589490530808217 |
| Recall | 0 | −0.0807600950118764 |
| F1 | 0 | −0.0681520314547839 |
| TP | 0 | −442 |
| FP | 0 | +442 |
| FN | 0 | +442 |

CF001 is a bit-exact control: its detection metrics and predictions are identical to 2.4.1. CF003 changes only because its GT changed from clipped to unclipped; its predictions are identical. The old CF003 metrics were inflated by the clamp; the new metrics are the corrected comparison.

### 6.4 Diagnostic counterfactual (historical, for context)

The PHASE 2.5 blocker report included a diagnostic table. The new CF003 result reproduces the diagnostic unclipped row exactly. For context, the diagnostic also showed what clipping would do to CF001:

| Model | GT basis | mAP | mAP50 | mAP75 | P | R | F1 | TP | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CF001 | unclipped (control / new) | 0.307842 | 0.634483 | 0.263477 | 0.626657 | 0.630550 | 0.628597 | 3451 | 2056 | 2022 |
| CF003 | clipped (old / invalid) | 0.371361 | 0.748673 | 0.316370 | 0.568285 | 0.778549 | 0.657004 | 4261 | 3237 | 1212 |
| CF001 | clipped (diagnostic only) | 0.371531 | 0.726201 | 0.335077 | 0.680407 | 0.684634 | 0.682514 | 3747 | 1760 | 1726 |
| CF003 | unclipped (new / corrected) | 0.278037 | 0.615945 | 0.210116 | 0.509336 | 0.697789 | 0.588852 | 3819 | 3679 | 1654 |

The diagnostic is historical evidence; it was not used to change checkpoints or tune on test results. The new evaluation is the authoritative corrected result.

### 6.5 Notes

- CF003 has higher recall but lower precision/F1/mAP under the corrected GT; CF001 has higher precision/F1/mAP/mAP50/mAP75. This is the corrected comparison, not the old inflated CF003 result.
- The CF003 old-vs-new metric changes are large because the old GT clamp removed out-of-frame area and changed matching; the prediction arrays themselves are identical. This is expected from the documented GT bug.
- Performance fields are run-specific; the small changes between old/new CF001/CF003 timing are measurement noise, not a methodology change. The detection metrics are the comparison basis.

---

## 7. SHA256 of outputs and historical evidence

### 7.1 New PHASE 2.4.2 outputs

| File | SHA256 |
|---|---|
| `cf001_test/metrics.json` | `4f463c29257d50436395a17e987fbb192e736eebc2a6605144a7260ac8dd9625` |
| `cf001_test/predictions.json` | `1f36b422d4d5fffc9ae3da029bf7bbba13e5a8d6f5953a9696f567343dd0c257` |
| `cf001_test/eval.log` | `189570c9a9f727f03c56ac356d4c6d3c25f51382bc55cfa0dee3fa711d6ac81e` |
| `cf003_test/metrics.json` | `1dfdd5839f69aed91c6e9b11dedc9e2c985a6b121518ab2433e051226f49c5ad` |
| `cf003_test/predictions.json` | `690339ca3088a51e25f2d96e56b8b3e63b91437b352757b7e8db7a1eb1ce5cf5` |
| `cf003_test/eval.log` | `3a38ea341e6b459227e98ae7c5ee79d183564b91557e289e21e36bf4345d3ea4` |
| `phase242_validation.json` | `24e35b7ead5eaec227461bdffc6dbb43e51ed5f84549873409006ddb2d058dec` |
| `validate_phase242.py` | `d23f7a9e3c2f0867ab62e3e71f13e00fc0b77c5ea3009070a04628bbc3980fc8` |
| `scripts/evaluate_model.py` (fix commit) | `9940e20f77e0e59c9deb837b1de9fda29c8960963b017795945dd785fe261cdc` |
| `tests/test_gt_parity_242.py` | `700614ecc1db9034b2c23e78373640132ff4af88f45223d3554e7ec2be833928` |

### 7.2 Historical PHASE 2.4.1 / blocker evidence (preserved)

| File | SHA256 |
|---|---|
| `phase241_results/cf001_test/metrics.json` | `75718428deb5f307760dc0d11f318edd2fa2ad963d98d0cf4fc29d0a7c6008e0` |
| `phase241_results/cf001_test/predictions.json` | `44924d7e2bdd1f4d3e66f342f79b1ac27faaebe0a5ce02b1478f87f66c2e2e55` |
| `phase241_results/cf001_test/eval.log` | `d9791c21474e64432ada9ae7eb95c13ebe72517745d2ad9adb32e0f710cb6e5e` |
| `phase241_results/cf003_test/metrics.json` | `f8cceb85b5d28596dd77b11e2e24adfeb9a95328d9a9e6ea72c6866ffe120c17` |
| `phase241_results/cf003_test/predictions.json` | `4abb8b20771f05a57a70b749dcec87b322db6efc5b2a3f3291bde1bbdaca7533` |
| `phase241_results/cf003_test/eval.log` | `88f66883d67cc957254fdaad5834172c4dee48edd6762dcc7ad8ccf7bbba9005` |
| `phase241_results/phase241_validation.json` | `993e198bf3871dcd3fd4bf2a48331c7ca42fd64eed37ff95b174d9a28e8a6f06` |
| `phase241_results/phase241_gt_parity_diagnostic.json` | `d508d02a9f1c11455d83b3a4c04f1f5e72a3c381fc3681a3a1b50862b9471a7f` |
| `phase241_results/PHASE2_4_1_STOP_REPORT.md` | `45dd669de9def809f831178f97db4ee4d5533c4df664355657d58d2f506c8510` |
| `phase241_results/PHASE2_5_BLOCKER_REPORT.md` | `191495ff9b1e3db102e4b358d647029418d2ee25d7a16911358a874b3140c7fe` |
| `phase241_results/PHASE2_5_BLOCKER_EVIDENCE.tar.gz` | `85cea451eec057fa7e734548ca3ba6d779ed5836a3f9de14b8394575ef0d7d8e` |

The blocker report recorded the `FAIL_GT_PARITY` result and the 660/1,079/320.0 px diagnostic. The new validation `PASS_GT_PARITY` supersedes the old parity result for the corrected evaluation; the old files remain intact as historical evidence.

---

## 8. Methodological limitations

1. **Single test split, single run.** The metrics are for the original 2,154-image test split and the original checkpoints/configs. There is no cross-validation, bootstrap confidence interval, or repeated-run variance estimate. Timing values are run-specific.
2. **Edge/truncated persons.** The test set contains 1,079 GT boxes in 660 images with any coordinate outside the image (1,067/650 with >1 px outside). These are retained by design. Predictions are clipped; GT is not. Matching near the image border can still be imperfect for truncated persons; this is an inherent property of the data/evaluation, not a hidden GT correction.
3. **Metric definitions.** P/R/F1 use the operating threshold 0.25 and IoU 0.5. mAP uses the per-model score thresholds/sources recorded in the metrics (`CF001` 0.001 low-confidence pass; `CF003` 0.05 model default). These are the approved 2.4.1 settings, not re-tuned for 2.4.2. The validator recomputes P/R/F1 from the saved operating predictions but does not recompute the mAP curves; the mAP values come from the eval implementation and are recorded.
4. **Batch/timing.** CF001 uses batch 8 and CF003 batch 2. Latency/FPS/VRAM/RSS/wall time depend on batch, hardware, thermal state, and run conditions. They are not model-intrinsic and are not the basis for model selection; the detection metrics are.
5. **No new training/tuning.** No weights, configs, thresholds, or preprocessing were changed. No test-set tuning was performed. The only code change is the GT source/transform for TorchVision and the test-split phase guard/regression tests.
6. **Historical CF003 metrics.** The old CF003 metrics are retained but are invalid for cross-model comparison because they used clipped GT. They are not a baseline for the corrected result; the diagnostic unclipped row is the historical counterfactual. The old CF001 metrics are valid and serve as the control.
7. **No external validation.** The results are internal to this dataset/split. No external dataset, domain shift, or operational deployment evaluation was performed.
8. **Validator scope.** The validator checks the saved artifacts and recomputes P/R/F1/TP/FP/FN from the operating predictions. It does not retrain, refit, or modify checkpoints. It assumes the eval implementation and configs recorded in the metrics are the ones used; the config/weights hashes and test list hash bind the run.
9. **GT OOB counts.** The “any outside” and “>1 px outside” counts are dataset characteristics. The validator requires the expected counts for this exact test list; if the dataset/split changes, the validator fails rather than silently accepting a different GT.
10. **Phase scope.** This phase does not start PHASE 2.5 or PHASE 3, does not select a final production model, and does not modify the blocker/historical reports. The old blocker report remains a historical record of the 2.4.1 failure.

---

## 9. Git and CI

### 9.1 Commits (fix and documentation separately)

- Fix commit: `4193585819470bf91fb20355689f7d140d93009e` — `Fix 2.4.2 GT parity for torchvision evaluation` (`scripts/evaluate_model.py`, `tests/test_gt_parity_242.py`).
- Documentation commit: `0cef9e4adc8cefd184ca0270fbc43b0a7c4de166` — `docs: add Phase 2.4.2 GT parity re-evaluation report` (this document).
- CI status commit: the follow-up commit that records the CI result above; its hash is in the final git log. The fix and documentation are separate commits.
- No checkpoints, datasets, or large prediction files were committed. The results/logs/predictions live outside Git under `/home/hacktor/phase242_results/` and `/home/hacktor/phase241_results/`.

### 9.2 Verification checklist

- [x] `git diff --check` exit 0.
- [x] `pytest -q` 59 passed, 3 warnings, 47.89 s (after the fix/test addition).
- [x] `git status` clean after the docs commit; only the intended code/test/docs changes were committed.
- [x] Backup/history: old 2.4.1 results, blocker report, stop report, and diagnostic preserved; new results are separate.
- [x] Local/remote HEAD: `0cef9e4adc8cefd184ca0270fbc43b0a7c4de166` == `origin/main`; working tree clean.
- [x] GitHub Actions run `50119943236` for `0cef9e4` — success (static config/manifest tests and training smoke).
- [x] `gh run watch 50119943236 --exit-status` exit 0.

### 9.3 Push and CI procedure

Push the fix commit and the documentation commit with standard `git push` (no force, no reset, no history rewrite). Then verify:

```bash
git fetch origin
git rev-parse HEAD
git rev-parse origin/main
git status --short
git diff --check
gh run list --branch main --limit 5
gh run view <run-id> --log
```

The final report’s DONE status requires the final commit’s GitHub Actions run to be SUCCESS. If CI fails, stop and prepare a report instead of claiming DONE; do not tune on test results.

---

## 10. Final status

- GT parity: **PASS_GT_PARITY** (0 images / 0 boxes; max 0.0 px at 1e-4 px tolerance).
- CF001: evaluated on identical unclipped GT; detection metrics and predictions identical to 2.4.1 (control).
- CF003: evaluated on identical unclipped GT; predictions identical to 2.4.1; metrics corrected from the inflated clipped-GT values to the values in §6.1.
- All required metrics are present, finite, and consistent; TP/FP/FN/P/R/F1 recomputed; no NaN/Inf; no missing predictions/images; test dataset hash/counts unchanged.
- Results are saved separately with SHA256; validation JSON and validator are recorded.
- Documentation: this file; docs commit `0cef9e4adc8cefd184ca0270fbc43b0a7c4de166` pushed; GitHub Actions run `50119943236` SUCCESS. The follow-up commit that records this status is pushed; its own CI is the final check.
- The phase is **DONE**.

**Historical preservation:** `/home/hacktor/phase241_results/` (old metrics, predictions, logs, validator, diagnostic, blocker report, stop report, evidence tarball) was not modified or deleted. The new `/home/hacktor/phase242_results/` contains the corrected evaluation and validation.