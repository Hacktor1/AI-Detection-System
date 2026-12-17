# PHASE 2 closure status

**Status: PHASE 2 = DONE (research closure).** PHASE 3 (presentation web) has **not** been
started. Production deployment is out of scope.

**Analysis commit:** `606017a3f5561a5eab250fd4d9a8fbc0eea7e2b6`  
**Analysis commit CI:** GitHub run `50134826185` — `tests (light, no datasets/models)`,
conclusion `success`, head SHA `606017a3f5561a5eab250fd4d9a8fbc0eea7e2b6`.  
**Analysis backup:** `/home/hacktor/backups/AIDetection_PHASE2.5_20261217/post-analysis/`
(full repo bundle + PHASE 2.4.2 evidence + final figures + `SHA256SUMS`).

This file is the closure commit; the final `main` is this commit. The final commit SHA and the
CI run for the closure commit are recorded in the final closing report after push. The backup
bundle is regenerated after this commit so it includes the closure status file; its SHA-256 is
in the final closing report.

## What is closed

- PHASE 2.4.2: `PASS_GT_PARITY`; CF001/CF003 use identical unclipped GT (5,473 boxes in
  2,154 test images). Old clipped CF003 is documented as a historical error (660 images /
  1,079 boxes / 320.0 px).
- All experiments documented: P000–P006, corrected P004/P005 reruns, CF001–CF003, plus the
  historical P004/P005 originals.
- Final test comparison: CF001 mAP50:95 0.307842 / mAP50 0.634483 / mAP75 0.263477 /
  P 0.626657 / R 0.630550 / F1 0.628597; CF003 0.278037 / 0.615945 / 0.210116 /
  0.509336 / 0.697789 / 0.588852. CF001 wins 5 of 6 quality metrics and is much faster/smaller.
- Model selection: **CF001 primary**, **CF003 recall-oriented fallback/second opinion**;
  CF002 control. The old validation-based CF003-primary recommendation is superseded.
- Final figures: 8 PNGs in `docs/research/figures/phase2_final/`, generated from measured CSV
  data with units, legends and validation/test labels.
- `docs/research/PHASE2_FINAL_REPORT.md` (14 sections) and `PHASE3_HANDOFF.md` exist.
- Tests/checks: `pytest -q` = **59 passed**; `git diff --check` clean; docs links checked.
- Documentation committed and pushed to `main`; working tree clean; `main` == `origin/main`.

## Done conditions

| # | Condition | Status |
|---:|---|---|
| 1 | PHASE 2.4.2 results verified | PASS — `PASS_GT_PARITY`, validator exit 0 |
| 2 | All relevant experiments documented | PASS — P000–P006, reruns, CF001–CF003, legacy originals |
| 3 | Final comparison complete | PASS — quality/performance/robustness, val/test, final test |
| 4 | Model selection justified | PASS — CF001 primary, CF003 recall fallback, two-tier option |
| 5 | Figures prepared | PASS — 8 PNGs + CSV/script/README |
| 6 | `PHASE2_FINAL_REPORT.md` exists | PASS |
| 7 | `PHASE3_HANDOFF.md` exists | PASS |
| 8 | Tests/checks pass | PASS — 59 passed, `git diff --check`, docs links |
| 9 | Documentation committed/pushed | PASS — commit `606017a` pushed; closure commit follows |
| 10 | GitHub Actions for new commit SUCCESS | PASS for analysis commit (`50134826185`); closure commit CI recorded in final report |
| 11 | Clean tree / main synchronised | PASS at each recorded point; final check in closing report |

## Verification commands

```bash
cd /home/hacktor/Projects/GitHub-Hacktor1/AI-Detection-System
git status --porcelain=v1          # empty
git rev-parse HEAD                # final commit
git rev-parse origin/main         # must equal HEAD
gh run list --commit "$(git rev-parse HEAD)" --limit 3
```

## Open items (not PHASE 2 blockers)

- Production deployment, licence/hardware review, missing CF train logs archival.
- Duplicate box in `test/flir_adas__FLIR_09055_PreviewData.txt` remains for review.
- CI extension to a full/artifact suite is optional; current CI is light/static + train smoke.
- PHASE 3 presentation web is not started; see `PHASE3_HANDOFF.md`.

## Final backup

After the closure commit is pushed, generate `/home/hacktor/backups/AIDetection_PHASE2.5_20261217/final/`
with the full repo bundle, evidence, figures, closure metadata and `SHA256SUMS`. Its SHA-256 is
recorded in the final closing report. The pre-closure analysis backup remains in
`post-analysis/` and is independently verifiable.