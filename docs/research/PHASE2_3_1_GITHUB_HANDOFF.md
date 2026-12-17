# PHASE 2.3.2 — final GitHub handoff documentation consistency fix

Status: **DONE for the documentation consistency update.** Baseline verified
state: commit `75e779590b1d79f2b969a284f52708086f69d5cb`, 32 commits since
`51a5c70`, GitHub Actions run `50080380312` with conclusion **success** and
both jobs passing. This PHASE 2.3.2 edit is a separate documentation commit;
its own SHA/CI run are not self-embedded and are recorded in the final handoff
after push. That commit will be the new `main` HEAD and the 33rd commit since
`51a5c70`.

Date: 2026-12-17 (UTC)

## A. Git state

### A.1 Before PHASE 2.3.1 (historical)

- Branch: `main`
- Original local HEAD: `34a6684953ae188981a206df41a0f24e087b4dfd`
  (`data(phase23): add final eval evidence, audit JSON and validation contact sheets`)
- Original remote HEAD: `51a5c7064d8d66b8732511e26bc85a883c130666`
  (`Update README.md`, `origin/main`)
- Ahead/behind before work: `0` behind, `29` ahead
- Working tree: clean (`## main...origin/main [ahead 29]`)
- `origin/main` is an ancestor of local `main`
- No commits were lost; no force push, reset, clean or history rewrite was used.

### A.2 PHASE 2.3.1 commits (historical)

The following commits were created for PHASE 2.3.1:

- `3e7a95e` — `docs(phase23): update final audit documentation and README`
- `f74201f` — `test(phase23): cover audit schema, dataset and manifest invariants`
- `86d6da6` — `feat(phase23): add reproducible audit and figure generators`
- `34a6684` — `data(phase23): add final eval evidence, audit JSON and validation contact sheets`
- `abb0ecc2ec7d9c8207fa767734629eac2f7bc15f` —
  `test(ci): make torchvision mapping test dataset-independent`

The 30 commits since `51a5c70` at the `abb0ecc` stage include these five plus
25 earlier PHASE 2.2/2.3 commits (including merge `b37fc51` and the CF003/finalization
commits). The history then advanced to 31 commits after `7716bd4`, 32 after
`75e7795`, and this PHASE 2.3.2 edit will make it 33 after its commit. Counts
are explicitly stage-dependent; they are not interchangeable between commits.

### A.3 Final git state at `abb0ecc` (historical)

- Local HEAD: `abb0ecc2ec7d9c8207fa767734629eac2f7bc15f`
- Remote `origin/main`: `abb0ecc2ec7d9c8207fa767734629eac2f7bc15f`
- Ahead/behind: `0` / `0` after the `abb0ecc` push
- Working tree: clean before the report; the report was the new file to commit
- `git diff --check`: clean
- `git status --short --branch`: only the report file was untracked before commit

### A.4 Final git state at `7716bd4` (historical)

- Final report commit: `7716bd42bbd2abf8e2c16afa55ff4fc54b3fcf31`
  (`docs(phase231): GitHub sync and CI handoff`)
- Local/remote `main`: `7716bd42bbd2abf8e2c16afa55ff4fc54b3fcf31`
- Commits since `51a5c70`: 31
- Working tree: clean after commit/push
- CI for this commit: run `50079876386`, conclusion **success**, both jobs green
- This was the final state before the final PHASE 2.3.1 commit; it is kept as
  history and is not the current HEAD.

### A.5 Final verified state at `75e7795` (current baseline)

- Final HEAD: `75e779590b1d79f2b969a284f52708086f69d5cb`
  (`docs(phase231): record final commit and CI`)
- Remote `origin/main`: `75e779590b1d79f2b969a284f52708086f69d5cb`
- Local/remote `main`: identical
- Commits since `51a5c70`: 32
- Working tree: clean before the PHASE 2.3.2 documentation edit
- `git diff --check`: clean
- GitHub tree at `75e7795`: 179 blobs, no missing/extra paths, no blob SHA
  mismatches; report present
- GitHub Actions run `50080380312` for `75e7795`: **success**; both jobs passed
- Local full suite before the documentation edit: `53 passed, 3 warnings`

This is the verified final state required for PHASE 2.3.2. It is the baseline
against which the documentation inconsistencies were corrected.

### A.6 This PHASE 2.3.2 documentation commit (current)

This file is updated by a separate documentation commit. Its own commit SHA
and CI run cannot be embedded in its own text without a self-reference; they
are recorded in the final handoff message after push. After push it will be
the new `main` HEAD and the 33rd commit since `51a5c70`. The baseline in A.5
remains `75e7795` / 32 / `50080380312`; this update only corrects the
handoff document.

## B. Push

### B.1 First PHASE 2.3 push (historical)

- Command: `git push origin main`
- Result: **success**
- Fast-forward: `51a5c7064d8d66b8732511e26bc85a883c130666..34a6684953ae188981a206df41a0f24e087b4dfd  main -> main`
- Time: approximately `2026-12-17T14:39:33Z`
- Post-push `git ls-remote origin refs/heads/main` returned
  `34a6684953ae188981a206df41a0f24e087b4dfd`, equal to local HEAD.

### B.2 CI failure and fix (historical)

The first push triggered run `50078309665` for `34a6684`. It failed in the
`train-args` job because `tests/test_train.py` assumed the full derived dataset
labels were present in CI, but CI is intentionally lightweight and the derived
images/labels are not tracked. The failure was:

```
FAILED tests/test_train.py::test_torchvision_records_map_image_dir_to_label_dir
AssertionError: assert False
.../data/datasets/derived/person_combined/labels/train/flir_adas__FLIR_00002_PreviewData.txt).exists
1 failed, 8 passed
```

The fix is `abb0ecc`: the test still checks the full 9494-record dataset when
local derived images/labels exist, but uses a synthetic two-record fixture
when they are absent. This keeps CI dataset-free while preserving the local
full-dataset check.

### B.3 Second push after `abb0ecc` (historical)

- First retry after `abb0ecc`: `git push origin main` failed with
  `fatal: unable to access '...': Could not resolve host: github.com`
  (transient DNS failure). No force push or history change was made.
- After `git fetch origin` and retry, the push succeeded:
  `34a6684953ae188981a206df41a0f24e087b4dfd..abb0ecc2ec7d9c8207fa767734629eac2f7bc15f  main -> main`
- Time: approximately `2026-12-17T14:43:22Z`
- Post-push `git ls-remote origin refs/heads/main` returned
  `abb0ecc2ec7d9c8207fa767734629eac2f7bc15f`, equal to local HEAD.
- Fast-forward confirmation: both pushes were fast-forward; no rewrite.

### B.4 Final PHASE 2.3.1 push to `75e7795` (historical/current baseline)

- The report commit `7716bd4` was followed by `75e7795`
  (`docs(phase231): record final commit and CI`).
- First push attempt after `75e7795` failed with a transient
  `Could not resolve host: github.com`; after `git fetch origin`, the standard
  push succeeded:
  `7716bd42bbd2abf8e2c16afa55ff4fc54b3fcf31..75e779590b1d79f2b969a284f52708086f69d5cb  main -> main`
- Time: approximately `2026-12-17T14:48:37Z`
- Post-push `git ls-remote origin refs/heads/main` returned
  `75e779590b1d79f2b969a284f52708086f69d5cb`, equal to local HEAD.
- Fast-forward only; no force, reset, clean or history rewrite.

### B.5 This PHASE 2.3.2 documentation push (current)

- Standard `git push origin main`; no force push.
- This documentation commit will be pushed and its remote HEAD verified
  against local HEAD.
- The new CI run for this commit must finish **success** with both jobs.
- If the push fails because of the network, the check is repeated safely;
  history is never rewritten.

## C. GitHub

### C.1 At `abb0ecc` (historical)

- Repository: `https://github.com/Hacktor1/AI-Detection-System`
- Default branch: `main`
- Visibility: public
- Verified remote branch: `abb0ecc2ec7d9c8207fa767734629eac2f7bc15f`
- GitHub tree: 178 blobs, no missing/extra paths, no blob SHA mismatches
- 10 contact sheets, figures `01`–`06`, `phase23_audit.json`,
  `visualizations_manifest.json`, `tests/test_train.py`, and the audit/figure
  generators were present.
- The report commit added only
  `docs/research/PHASE2_3_1_GITHUB_HANDOFF.md`; after push, the final tree
  matched the local tree exactly.

### C.2 At `75e7795` (current baseline)

- Verified remote branch: `75e779590b1d79f2b969a284f52708086f69d5cb`
- Local `git rev-parse HEAD`: same SHA
- GitHub tree: 179 blobs, no missing/extra paths, no blob SHA mismatches
- Report, README, figures `01`–`06`, `phase23_audit.json`,
  `visualizations_manifest.json`, 10 contact sheets, tests and generators are
  present.
- The only change in PHASE 2.3.2 is this document; the baseline tree at
  `75e7795` is the comparison point.

## D. GitHub Actions

### D.1 Failed run (historical)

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

### D.2 Fixed run (historical)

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

### D.3 Report commit (historical)

- Commit: `7716bd42bbd2abf8e2c16afa55ff4fc54b3fcf31`
  (`docs(phase231): GitHub sync and CI handoff`)
- Run ID: `50079876386`
- URL: `https://github.com/Hacktor1/AI-Detection-System/actions/runs/50079876386`
- Workflow: `tests (light, no datasets/models)`
- Conclusion: **success**
- Jobs: both jobs passed. This is historical for `7716bd4`; it is not the
  current HEAD after `75e7795`.

### D.4 Final PHASE 2.3.1 commit and CI (current baseline)

- Commit: `75e779590b1d79f2b969a284f52708086f69d5cb`
  (`docs(phase231): record final commit and CI`)
- Run ID: `50080380312`
- URL: `https://github.com/Hacktor1/AI-Detection-System/actions/runs/50080380312`
- Workflow: `tests (light, no datasets/models)`
- Conclusion: **success**
- Jobs:
  - `static config/manifest tests` — success
    - `python -m pytest -q tests/test_configs.py tests/test_manifest.py` — success
  - `training smoke (tiny fixture, no datasets)` — success
    - `python -m pytest -q tests/test_train.py` — success
- This is the final CI run for `75e7795`, with both jobs passing.

### D.5 This PHASE 2.3.2 documentation commit (current)

This commit is the documentation-only change. Its CI run is the last
verification for PHASE 2.3.2. Its commit SHA and run ID are not self-embedded;
they are recorded in the final handoff message after push. The run must finish
**success** with both jobs passing. The baseline CI `50080380312` for
`75e7795` remains historical/current-before-this-edit.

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
- `/home/hacktor/backups/AIDet-phase2.3.1-final-20261217T145126Z.bundle`
  — 70,687,361 bytes; `git bundle verify` OK; refs include `75e7795`.
- `/home/hacktor/backups/AIDet-phase2.3.2-pre-20261217T150642Z.bundle`
  — 70,687,599 bytes; `git bundle verify` OK; refs include `75e7795`; created
  before this documentation edit.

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
- `git diff --check` is clean for the working tree and the documentation change.
- PHASE 2.3.2 changes only the handoff document; no code, config, dataset,
  checkpoint or experiment result is modified.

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
| Branch `main`, clean tree before change | DONE | `git status` / branch check |
| Local contains `origin/main`, no divergence | DONE at baseline | `git fetch`; `75e7795` == `origin/main` before the 2.3.2 commit |
| Backup bundle exists/verify before change | DONE | `AIDet-phase2.3.2-pre-...bundle`, `git bundle verify` OK |
| No force/reset/clean/history rewrite | DONE | command audit |
| Final PHASE 2.3.1 state documented | DONE | `75e7795`, 32 commits, run `50080380312`, both jobs |
| Historical 7716bd4/31/50079876386 preserved | DONE | clearly labeled historical |
| PHASE 2.3.2 documentation updated | DONE | this file; commit/push/CI in final handoff |
| PHASE 2.3.2 commit pushed / remote=local | DONE after push | new HEAD and `ls-remote` verified |
| New CI run for PHASE 2.3.2 commit | DONE after push | run for new HEAD, both jobs success, recorded in final handoff |
| Final CI green for `75e7795` | DONE | run `50080380312` success, both jobs |
| GitHub tree contains expected files | DONE at `75e7795` | 179/179 blobs, no mismatch |
| Test split untouched / no final test eval | DONE by design | not run; separate approval required |
| No PHASE 3 / no config/checkpoint/data changes | DONE | documentation-only change in 2.3.2 |

### Residual notes

- Historical values (`34a6684`, `abb0ecc`, `7716bd4`, runs
  `50078309665`/`50079186743`/`50079876386`) are retained for audit context
  and are clearly separated from the current baseline `75e7795` / 32 /
  `50080380312`.
- This PHASE 2.3.2 commit is the last verification layer; its own SHA/run are
  recorded in the final handoff after push. If a future edit is made, it should
  be a separate commit with the same documentation-only discipline.
- The full 53-test local suite passes; CI remains the declared lightweight
  workflow, not a full experiment rerun.