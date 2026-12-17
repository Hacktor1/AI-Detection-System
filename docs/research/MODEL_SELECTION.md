# Model selection — final PHASE 2.5 decision

**Decision:** **CF001 (YOLO26n) is the primary model.** **CF003 (RetinaNet R50-FPN-v2) is a
recall-oriented fallback / second-opinion model**, not a co-equal primary. A budgeted two-tier
use (CF001 streaming, CF003 selected high-cost re-checks) is defensible. CF002 is a control only.

This supersedes the earlier PHASE 2.2 recommendation of CF003 as the primary quality/recall
candidate. That recommendation was based on the validation split; the PHASE 2.4.2 final test
reversed the ranking on 5 of 6 quality metrics. The final test is authoritative.

All numbers below are from the corrected PHASE 2.4.2 test artifacts and the canonical validation
JSONs. No new training/tuning/test evaluation was performed.

---

## 1. Final test comparison (CF001 vs CF003)

| Metric | CF001 — YOLO26n | CF003 — RetinaNet R50-FPN-v2 | CF001 − CF003 |
|---|---:|---:|---:|
| mAP50:95 | **0.307842** | 0.278037 | **+0.029805** |
| mAP50 | **0.634483** | 0.615945 | **+0.018537** |
| mAP75 | **0.263477** | 0.210116 | **+0.053361** |
| Precision | **0.626657** | 0.509336 | **+0.117321** |
| Recall | 0.630550 | **0.697789** | −0.067239 |
| F1 | **0.628597** | 0.588852 | **+0.039745** |
| TP | 3 451 | **3 819** | −368 |
| FP | **2 056** | 3 679 | −1 623 |
| FN | 2 022 | **1 654** | +368 |

CF001 wins 5 of 6 quality metrics (all except Recall). CF003 wins Recall and TP, but has 1,623
more FP and 368 fewer FN. Its recall advantage is real but is purchased with a large precision
cost.

## 2. Performance comparison (final test)

| Metric | CF001 | CF003 | CF001 advantage |
|---|---:|---:|---:|
| Latency mean / p95 (ms) | **3.24 / 3.61** | 38.06 / 38.99 | ~11.7× lower latency |
| FPS | **134.31** | 51.16 | ~2.63× higher |
| VRAM | **0.24 GB** | 0.34 GB | lower |
| RSS | **1 763.1 MB** | 2 161.7 MB | lower |
| Params | **2 533 886** | 36 352 630 | ~14.35× fewer |
| Checkpoint | **5 455 109 B** | 145 731 355 B | ~26.7× smaller |

CF001 is the practical default for real-time/edge UAV use. CF003 is only reasonable when the
extra recall is worth the ~11.7× latency and ~26.7× checkpoint-size cost.

## 3. Validation context (why the earlier recommendation changed)

| Metric | CF001 val | CF003 val | CF001 − CF003 |
|---|---:|---:|---:|
| mAP50:95 | 0.285946 | **0.380463** | −0.094517 |
| mAP50 | 0.598394 | **0.757766** | −0.159372 |
| mAP75 | 0.229650 | **0.335067** | −0.105417 |
| Precision | **0.592225** | 0.567113 | +0.025113 |
| Recall | 0.611860 | **0.799461** | −0.187601 |
| F1 | 0.601883 | **0.663535** | −0.061652 |
| TP/FP/FN | 2 270/1 563/1 440 | **2 966/2 264/744** | −696/−701/+696 |

CF003 was much stronger on validation. On the final test, CF001 is stronger on 5 of 6 quality
metrics and faster/smaller. The val lead did not transfer. The test source mix is more
FLIR-balanced than val (46.3% vs 36.3% FLIR), which is a plausible contributor; the data do not
identify a single cause. This is exactly why the final test, not val, decides the closure.

## 4. Why CF001

1. **Final-test quality:** higher mAP50:95, mAP50, mAP75, Precision and F1; only Recall is lower.
2. **Cost:** 3.24 ms vs 38.06 ms, 134.31 vs 51.16 FPS, 0.24 vs 0.34 GB VRAM, 1,763.1 vs 2,161.7 MB
   RSS, 2.53M vs 36.35M params, 5.46 MB vs 145.73 MB checkpoint.
3. **FP burden:** 2,056 FP vs 3,679 FP. For a real-time/edge system, 1,623 fewer FP per 2,154
   images is operationally meaningful.
4. **Recall trade-off:** CF001 has 2,022 FN vs 1,654 FN. If missed persons are unacceptable, CF003
   is a targeted fallback/second opinion, not a silent replacement.
5. **Deployment fit:** CF001 is a better fit for low-latency, memory-constrained UAV hardware.
   CF003 is better suited to offline/high-compute or budgeted re-checks.

## 5. Why CF003 is not the primary model

- CF003 wins Recall (0.697789 vs 0.630550) and TP (3,819 vs 3,451), but loses Precision
  (0.509336 vs 0.626657) and F1 (0.588852 vs 0.628597).
- It is ~11.7× slower and ~26.7× larger in checkpoint bytes; params are ~14.35× higher.
- Its val lead did not transfer; its test metrics are much lower than its val metrics.
- It is not a drop-in real-time replacement. Use it only as a recall-oriented fallback/second
  opinion or a budgeted two-tier exception.

## 6. CF002 and non-finalists

CF002 (YOLO11n) is a confirmatory control: val mAP50 0.581321, mAP 0.276530, P 0.572981,
R 0.610509, F1 0.591147; no final test. It is not a demonstrated advantage over CF001 and is
not a finalist.

P001–P003 are 5-epoch pilots; P004/P005 are 5-epoch corrected reruns; P006 is a 320-px weak/
negative control. None is a finalist. P004/P005 reruns have checkpoints and valid P/R, but remain
below the CF finalists. P004-old has NaN P/R/F1 and no checkpoint; P005-old has metrics but no
checkpoint. Old clipped CF003 is a historical error, not a candidate.

## 7. Comparability and methodology

- **Not directly comparable:** P000 (1-epoch smoke), P001–P003/P004/P005 (5 epochs), P006
  (320 px), and the 20-epoch CF runs. The 5-epoch pilots/reruns are comparable to each other,
  not to the 20-epoch CF runs.
- **Val vs test:** different splits and source mixes. Test is authoritative for this closure;
  val is for development/validation. Do not select on val alone.
- **mAP thresholds:** CF001 uses a low-confidence pass (0.001) for mAP; CF003 uses the model
  default (0.05). P/R/F1 use score 0.25 / IoU 0.5 for both. mAP thresholds are
  model/framework-specific; P/R/F1 are the common operating point. This is a documented
  methodological difference, not a hidden one.
- **CF003 internal history:** `max_det=100` and a different coordinate/preprocessing mode; the
  independent final JSON is authoritative. CF001 is a bit-exact control vs PHASE 2.4.1.
- **GT parity:** CF001/CF003 use identical unclipped GT (5,473 boxes); the old clipped CF003
  row is invalid. `PASS_GT_PARITY` confirms 0 differences and 0 independent label mismatches.

## 8. Known limits of this selection

- Single dataset (`person_combined`), thermal-only, single class; no RGB/LLVIP, no multi-class,
  no deployment benchmark.
- No confidence intervals, repeated seeds or per-stratum test rates. The comparison is
  deterministic given the artifacts, not a statistical significance test.
- CF001 is lower on Recall and has more FN; CF003 is lower on Precision/F1 and much larger/
  slower. The choice depends on the operational cost of FP vs FN.
- No occlusion masks; edge/occlusion is a proxy. 1,079 test GT boxes/660 images are partially
  outside frame; GT retains them, predictions clip.
- CF003 internal training history differs from the independent eval; do not mix numbers.
- The old clipped CF003 result must not be quoted as current performance.

## 9. Recommended use

- **Default:** CF001 for streaming/real-time/edge UAV inference.
- **Exception:** CF003 for a small, budgeted number of high-cost re-checks or recall-sensitive
  review when the extra recall is worth the latency/size cost.
- **Do not** run both as co-equal primary models without an explicit two-tier budget and a
  defined handoff/agreement rule.
- **Future work:** separate FLIR/TPD robustness analysis, occlusion masks, repeated seeds,
  per-stratum test analysis, deployment benchmark, and a documented FP/FN cost model.

## 10. Next step

1. Use CF001 as the primary model in PHASE 3 materials; show CF003 as a recall fallback.
2. Keep the old clipped CF003 row only in the “historical error” section.
3. If a production decision is later required, re-run the FP/FN cost model and deployment
   benchmark; do not change the PHASE 2 conclusion without a new approved evaluation.