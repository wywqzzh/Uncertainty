---
phase: 01-critical-fixes
plan: 03
subsystem: scripts
tags: [naming-convention, rename, git-mv, verification]
requires: []
provides: [STRUCT-01, STRUCT-03, STRUCT-05]
affects: [scripts, tests]
tech-stack:
  added: []
  patterns: ["{stage}.{sub}_{description}.py naming convention enforced"]
key-files:
  created: [scripts/3.6.plot_simulation_combined_diagnostics.py]
  modified: [tests/test_plot_simulation_combined_diagnostics.py]
  deleted: [scripts/3.6plot_simulation_combined_diagnostics.py]
decisions:
  - "Rename via git mv preserves git history for the diagnostics script"
metrics:
  duration: "~3 minutes"
  completed_date: "2026-04-26"
---

# Phase 01 Plan 03: Fix Script Naming Convention

**One-liner:** Fixed missing dot separator in `3.6.plot_simulation_combined_diagnostics.py` to unify all scripts under the `{stage}.{sub}_{description}.py` naming convention.

## Tasks Executed

### Task 1: Rename script to follow naming convention
**Commit:** `7d3e210`

Renamed `scripts/3.6plot_simulation_combined_diagnostics.py` → `scripts/3.6.plot_simulation_combined_diagnostics.py` using `git mv` to preserve history. Updated `tests/test_plot_simulation_combined_diagnostics.py` line 11 to reference the corrected filename.

**Verification:**
- `scripts/3.6.plot_simulation_combined_diagnostics.py` exists ✓
- `scripts/3.6plot_simulation_combined_diagnostics.py` no longer exists ✓
- Test file references new name ✓
- No stale references to old name in `scripts/` or `tests/` ✓

### Task 2: Verify canonical fit script and git tracking
No code changes required (verification-only task).

**Verification:**
- `python scripts/2.fit_subject_stages.py --help` exits 0, all expected arguments present ✓
- `pytest` on all 3 Phase 1 test files: **12 passed** ✓
- All 6 files (3 scripts + 3 tests) confirmed tracked by git ✓
- Old fit script variants (`2.0`, `2.1`, `2.2`) confirmed absent ✓

## Deviations from Plan

None — plan executed exactly as written.

## Known Stubs

None — no TODO, FIXME, placeholder, or stub patterns found in modified files.

## Commits

| Hash | Message |
|------|---------|
| `7d3e210` | feat(01-critical-fixes-03): rename script to follow naming convention |

## Requirements Met

- **STRUCT-01:** Script consolidation verified (canonical `2.fit_subject_stages.py` works, old variants absent)
- **STRUCT-03:** Naming convention unified — `3.6.plot_simulation_combined_diagnostics.py` now follows `{stage}.{sub}_{description}.py` pattern
- **STRUCT-05:** All Phase 1 scripts and tests confirmed tracked in git

## Self-Check

```
FOUND: scripts/3.6.plot_simulation_combined_diagnostics.py
MISSING (expected): scripts/3.6plot_simulation_combined_diagnostics.py
FOUND: tests/test_plot_simulation_combined_diagnostics.py (references 3.6.plot)
FOUND: commit 7d3e210
```

## Self-Check: PASSED
