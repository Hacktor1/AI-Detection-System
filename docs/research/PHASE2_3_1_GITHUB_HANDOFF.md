# PHASE 2.3.1 — safe GitHub push, remote verification & CI audit

Status: **DONE for PHASE 2.3.1 code/CI fix and push of `abb0ecc`; the final
report commit itself is committed and pushed after this document, and its
workflow is the final verification.** The report does not embed its own commit
SHA/run ID to avoid a self-reference; those are verified after push and are
reported in the final handoff message.

Date: 2026-12-17 (UTC)

## A. Git state

### A.1 Before PHASE 2.3.1

- Branch: `main`
- Original local HEAD: `34a6684953ae188981a206df41a0f24e087b4dfd`
  (`data(phase23): add final eval evidence, audit JSON and validation contact sheets`)
- Original remote HEAD: `51a5c7064d8d66b8732511e26bc85a883c130666`
  (`Update README.md`, `origin/main`)
- Ahead/behind before work: `0` behind, `29` ahead
- Working tree: clean (`## main...origin/main [ahead 29]`)
- `origin/main` is an ancestor of local `main` (`git merge-base --is-ancestor` passed)
- No commits were lost; no force push, reset, clean or history rewrite was used.

### A.2 New PHASE 2.3.1 commits

The following commits were created for this phase:

- `3e7a95e` — `docs(phase23): update final audit documentation and README`
- `f74201f` — `test(phase23): cover audit schema, dataset and manifest invariants`
- `86d6da6` — `feat(phase23): add reproducible audit and figure generators`
- `34a6684` — `data(phase23): add final eval evidence, audit JSON and validation contact sheets`
- `abb0ecc2ec7d9c8207fa767734629eac2f7bc15f` —
  `test(ci): make torchvision mapping test dataset-independent`

The 30 commits since `51a5c70` include these five plus 25 earlier
PHASE 2.2/2.3 commits (including the merge `b37fc51` and the CF003/finalization
commits). The report commit adds this file only.

### A.3 Final git state before this report

- Local HEAD: `abb0ecc2ec7d9c8207fa767734629eac2f7bc15f`
- Remote `origin/main`: `abb0ecc2ec7d9c8207fa767734629eac2f7bc15f`
- Ahead/behind: `0` / `0` after the `abb0ecc` push
- Working tree: clean before this report; this report is the new file to commit
- `git diff --check`: clean
- `git status --short --branch`: only the report file is untracked before commit

### A.4 Final git state (report commit)

- Final report commit: `7716bd42bbd2abf8e2c16afa55ff4fc54b3fcf31`
  (`docs(phase231): GitHub sync and CI handoff`)
- Local/remote `main`: `7716bd42bbd2abf8e2c16afa55ff4fc54b3fcf31`
- Commits since `51a5c70`: 31 (30 before this report + this report commit)
- Working tree: clean after commit/push
- CI for this report commit: run `50079876386`, conclusion **success**,
  both jobs green (see D.3)
- This document's text was finalized in the report commit; any later
  finalization edit is a separate documentation commit. The finalization
  commit's own SHA/run is intentionally not self-embedded; the final handoff
  message records it and confirms the remote HEAD.

## B. Push

### B.1 First PHASE 2.3 push

- Command: `git push origin main`
- Result: **success**
- Fast-forward: `51a5c7064d8d66b8732511e26bc85a883c130666..34a6684953ae188981a206df41a0f24e087b4dfd  main -> main`
- Time: approximately `2026-12-17T14:39:33Z`
- Post-push `git ls-remote origin refs/heads/main` returned
  `34a6684953ae188981a206df41a0f24e087b4dfd`, equal to local HEAD.

### B.2 CI failure and fix

The first push triggered run `50078309665` for `34a6684`. It failed in the
`train-args` job because `tests/test_train.py` assumed the full derived dataset
labels were present in CI, but the CI is intentionally lightweight and the
derived images/labels are not tracked. The failure was:

```
FAILED tests/test_train.py::test_torchvision_records_map_image_dir_to_label_dir
AssertionError: assert False
.../data/datasets/derived/person_combined/labels/train/flir_adas__FLIR_00002_PreviewData.txt).exists
1 failed, 8 passed
```

The fix is `abb0ecc`: the test still checks the full 9494-record dataset when
the local derived images/labels exist, but uses a synthetic two-record fixture
when they are absent. This keeps CI dataset-free while preserving the local
full-dataset check.

### B.3 Second push

- First retry after `abb0ecc`: `git push origin main` failed with
  `fatal: unable to access '...': Could not resolve host: github.com`
  (transient DNS failure). No force push or history change was made.
- After `git fetch origin` and retry, the push succeeded:
  `34a6684953ae188981a206df41a0f24e087b4dfd..abb0ecc2ec7d9c8207fa767734629eac2f7bc15f  main -> main`
- Time: approximately `2026-12-17T14:43:22Z`
- Post-push `git ls-remote origin refs/heads/main` returned
  `abb0ecc2ec7d9c8207fa767734629eac2f7bc15f`, equal to local HEAD.
- Fast-forward confirmation: both pushes were fast-forward; no rewrite.

## C. GitHub

- Repository: `https://github.com/Hacktor1/AI-Detection-System`
- Default branch: `main`
- Visibility: public
- Verified remote branch at `abb0ecc`:
  - `git ls-remote origin refs/heads/main` = `abb0ecc2ec7d9c8207fa767734629eac2f7bc15f`
  - local `git rev-parse HEAD` = same SHA
  - GitHub tree API at `abb0ecc`: 178 blobs, no missing/extra paths, no blob SHA mismatches
  - 10 contact sheets, figures `01`–`06`, `phase23_audit.json`,
    `visualizations_manifest.json`, `tests/test_train.py`, and the audit/figure
    generators are present.
  - The report commit will add only `docs/research/PHASE2_3_1_GITHUB_HANDOFF.md`;
    after push, the final tree must still match the local tree exactly.

## D. GitHub Actions

### D.1 Failed run

- Run ID: `50078309665`
- URL: `https://github.com/Hacktor1/AI-Detection-System/actions/runs/50078309665`
- Commit: `34a6684953ae188981a206df41a0f24e087b4dfd`
- Workflow: `tests (light, no datasets/models)`
- Conclusion: **failure**
- Jobs:
  - `static config/manifest tests` — success
  - `training smoke (tiny fixture, no datasets)` — failure
- Failed step: `python -m pytest -q tests/test_train.py`
- Result: `1 failed, 8 passed`
- Cause: CI did not contain the ignored derived dataset labels, while the test
  assumed the first 100 labels existed.

### D.2 Fixed run

- Run ID: `50079186743`
- URL: `https://github.com/Hacktor1/AI-Detection-System/actions/runs/50079186743`
- Commit: `abb0ecc2ec7d9c8207fa767734629eac2f7bc15f`
- Workflow: `tests (light, no datasets/models)`
- Conclusion: **success**
- Jobs:
  - `static config/manifest tests` — success
    - `python -m pytest -q tests/test_configs.py tests/test_manifest.py` — success
  - `training smoke (tiny fixture, no datasets)` — success
    - `python -m pytest -q tests/test_train.py` — success
- Local verification before the fix commit: `53 passed, 3 warnings`
- CI scope: lightweight static/config/train-args smoke only. A green run does
  not rerun all 53 local tests or the experiments.

### D.3 Final report commit

- Commit: `7716bd42bbd2abf8e2c16afa55ff4fc54b3fcf31`
  (`docs(phase231): GitHub sync and CI handoff`)
- Run ID: `50079876386`
- URL: `https://github.com/Hacktor1/AI-Detection-System/actions/runs/50079876386`
- Workflow: `tests (light, no datasets/models)`
- Conclusion: **success**
- Jobs:
  - `static config/manifest tests` — success
    - `python -m pytest -q tests/test_configs.py tests/test_manifest.py` — success
  - `training smoke (tiny fixture, no datasets)` — success
    - `python -m pytest -q tests/test_train.py` — success
- The report commit was pushed and its CI completed successfully. A later
  finalization edit (if any) is a separate documentation commit; its own run
  is the last verification, and the final handoff message records that run
  rather than embedding it in this file.

## E. Safety

### E.1 Backups

- `/home/hacktor/backups/AIDet-phase2.3-20261217T130442Z.bundle`
  — 68,084,131 bytes; `git bundle verify` OK; refs end at `b0735ca`, i.e. it
  predates the PHASE 2.3.1 commits.
- `/home/hacktor/backups/AIDet-phase2.3-20261217T130442Z-worktree.tar.gz`
  — 4,387,299,038 bytes; archive listing OK; full worktree snapshot from the
  PHASE 2.3 backup time.
- `/home/hacktor/backups/AIDet-phase2.3.1-20261217T144612Z.bundle`
  — 70,622,761 bytes; `git bundle verify` OK; refs include `abb0ecc` and
  `origin/main`.

No destructive Git operation was used. No experimental JSON, log or checkpoint
was deleted. The test split and all measured results were not changed.

### E.2 Content/size audit

- No 137 MB crop directory is tracked. The largest tracked files are model
  artifacts (`models/yolov8s.pt`, `models/yolov8s.onnx`, about 22.5 MB each);
  contact sheets are about 215–229 KB each.
- `.gitignore` ignores per-image validation crops and per-run
  `visualizations_summary.json`; only contact sheets and the manifest are
  tracked.
- No Git LFS pointers were found (`git-lfs` is not installed; no pointer
  patterns in tracked files).
- Secret scans for private keys, GitHub PATs, Slack tokens and AWS access key
  IDs found no matches. No credentials were added.
- `git diff --check` is clean for the working tree and the test fix.

### E.3 Dataset / experiment integrity

- Dataset remains: 13,244 images, 31,759 person boxes, 1,484 empty validation
  negative labels; splits 9,494 / 1,596 / 2,154.
- `combined` and `person_combined` both validate PASS; the test split was not
  used or modified.
- No model training, CF001–CF003 config change, checkpoint change, validation
  result change, dataset redistribution or PHASE 3 work was performed.
- CF003 and CF001 remain the validation finalists; final test evaluation
  remains a separate approved step and was not run.

## F. Final status

| Requirement | Status | Evidence / note |
|---|---|---|
| Branch `main`, clean tree before push | DONE | `git status` / branch check |
| Local contains `origin/main`, no loss | DONE | ancestry check; 30 commits fast-forwarded |
| Backup bundle and worktree tar exist/verify | DONE | paths and `git bundle verify` above |
| No force/reset/clean/history rewrite | DONE | command audit |
| Expected PHASE 2.3 outputs in commits | DONE | README, reports, audit JSON, metrics CSV, figures, 10 sheets, tests, generators |
| No 137 MB crops / unnecessary large files | DONE | largest tracked files ~22.5 MB; crops ignored |
| No secrets / LFS pointers | DONE | scans clean; no LFS |
| Standard push, fast-forward | DONE | `51a5c70..34a6684`, `34a6684..abb0ecc` |
| Remote HEAD equals local HEAD | DONE at `abb0ecc` | `ls-remote` = `rev-parse HEAD` |
| GitHub tree contains expected files | DONE at `abb0ecc` | 178/178 blobs, no mismatch |
| CI failure diagnosed and fixed | DONE | run `50078309665` failed; `abb0ecc` fixes test |
| Final CI green for fixed code | DONE | run `50079186743` success, both jobs |
| Report committed and pushed | DONE | commit `7716bd42bbd2abf8e2c16afa55ff4fc54b3fcf31`, remote `main` |
| Final report commit CI verified | DONE | run `50079876386` success, both jobs |
| Test split untouched / no final test eval | DONE by design | not run; separate approval required |
| No PHASE 3 / no config/checkpoint changes | DONE | only `tests/test_train.py` and this report in 2.3.1 |

### Residual notes

- The final report commit's own CI run is the last verification; it is not
  self-referenced in this file. After push, check the `push` run for the report
  HEAD and confirm both jobs succeed.
- The report commit adds one documentation file; if the final tree/API check
  shows any unexpected difference, stop and report rather than rewriting.
- The full 53-test local suite passes; CI remains the declared lightweight
  workflow, not a full experiment rerun.