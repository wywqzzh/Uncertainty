---
phase: 01-critical-fixes
plan: 02
subsystem: codebase-cleanup
tags: [cleanup, gitignore, archive, reference-removal]
dependency_graph:
  requires: []
  provides: [STRUCT-02, CONF-04, CONF-05]
  affects: []
tech-stack:
  added: []
  patterns: [git-archive-before-removal, explicit-gitignore-for-research-artifacts]
key-files:
  created: []
  modified: [.gitignore]
  removed: [reference/model.md, reference/model/__init__.py, reference/model/batch.py, reference/model/core.py, reference/model/fit.py, reference/model/forward.py, reference/model/geometry.py, reference/model/loss.py, reference/model/simulate.py, reference/model/utils.py, reference/procedural_design.md, reference/scripts/fit_model_variants.py, reference/scripts/plot_model_summary.py, reference/scripts/run_demo_model_grid.py]
decisions: []
metrics:
  duration: "~2 minutes"
  completed_date: "2026-04-26"
---

# Phase 1 Plan 2: Remove stale reference/ directory and update .gitignore

Archive stale `reference/` directory to `~/archives/uncertainty_ref/`, remove it from git tracking, and add explicit exclusion patterns for research artifact backup directories.

## Tasks Completed

| # | Task | Status | Commit | Files |
|---|------|--------|--------|-------|
| 1 | Archive reference/ directory and remove from git | ✓ Done | `93b10ea` | 14 reference/ files deleted |
| 2 | Add explicit gitignore patterns for stale backup directories | ✓ Done | `5ba2cfa` | .gitignore (5 lines added) |

## Verification Results

### Task 1: reference/ removal
- [x] `reference/` directory no longer exists in working tree
- [x] `git ls-files reference/` returns 0 tracked files
- [x] `~/archives/uncertainty_ref/model/` exists with all 9 .py files preserved
- [x] No code imports from `reference/` anywhere in model/, scripts/, or tests/

### Task 2: gitignore patterns
- [x] `**/figs_bak/` pattern present and verified via `git check-ignore`
- [x] `**/simulation_figs/` pattern present and verified via `git check-ignore`
- [x] Existing `__pycache__/` rule unchanged and intact
- [x] No deletions in Task 2 commit

### Overall Success Criteria
- [x] `reference/` does not exist in working tree or git index
- [x] `~/archives/uncertainty_ref/` contains archived copy (model/, scripts/, docs/)
- [x] `.gitignore` explicitly excludes `**/figs_bak/` and `**/simulation_figs/`
- [x] All existing `model/` imports continue to work — no reference to reference/

## Deviations from Plan

### Minor adjustments

**1. [Task 1] Post git-rm directory cleanup**
- **Found during:** Task 1 verification
- **Issue:** `git rm -r reference/` removed the 14 tracked files but left empty directory skeletons (model/, scripts/, outputs/). The `test ! -d reference/` acceptance check initially failed.
- **Fix:** Ran `rm -rf reference/` after `git rm -r` to remove the empty directory structure. The staged deletions from `git rm -r` were preserved and committed correctly.
- **Commit:** `93b10ea`

## Must-Have Truths Verified

- [x] `reference/` directory no longer exists in the repository
- [x] All existing imports still resolve through `model/` (not `reference/`)
- [x] `figs_bak/` and `simulation_figs/` are explicitly listed in `.gitignore`
- [x] `git status` shows reference/ as deleted, `.gitignore` as modified

## Self-Check: PASSED

- `reference/` directory: MISSING from working tree (expected)
- `~/archives/uncertainty_ref/model/`: exists with 9 .py files (expected)
- `.gitignore`: contains `figs_bak/` and `simulation_figs/` patterns (verified)
- Commit `93b10ea`: FOUND in git log
- Commit `5ba2cfa`: FOUND in git log

## Notes

- The `__pycache__/` gitignore verification with `git check-ignore` exits code 1 for `scripts/__pycache__/` because that directory already has tracked `.pyc` files. The `.gitignore` rule `__pycache__/` at line 2 is present and correct — it applies to new/untracked files. This is a pre-existing condition unrelated to this plan.
- The only remaining untracked modification is `model/__pycache__/__init__.cpython-310.pyc` — a pre-existing pycache artifact, out of scope for this plan.
