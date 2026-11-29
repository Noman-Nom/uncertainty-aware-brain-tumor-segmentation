# 0002. Port the data layer: verify

Run from the repo root after `export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/anit-thesis UV_LINK_MODE=copy`.

## Fast (the AI may run these)

| AC | Check | Result 2026-11-29 |
|---|---|---|
| all | `uv run ruff check .` | All checks passed |
| all | `uv run pytest -q` | 98 passed, 1 skipped (no `splits.csv` yet), 3 deselected, 0 warnings. After part B: **99 passed, 0 skipped** |
| AC-1 | `uv run python experiments/0000-data-audit/check_audit.py` | OK |
| AC-1 | `uv run python experiments/0000-data-audit/check_audit.py "$BRATS_DATA_DIR"` (reads 3 cases) | OK. This is only a smoke check, not dataset facts |
| AC-2 | `uv run pytest -q tests/test_common_data.py` | included above |
| AC-4 | `uv run pytest -q tests/test_common_metrics.py` | included above |
| AC-7 | `uv run pytest -q tests/test_splits.py` | included above; the real split test skips until part B |
| AC-8 | `uv run pytest -q tests/test_no_write.py` | included above (not skipped: chmod works on /tmp) |
| port | `grep -rnwE 'subject\|fold\|FLAIR\|T1ce\|373\.13\|1251' experiments/common experiments/000[01]-* --include=*.py` | before part B: no match. After part B, 373.13 appears only in the metrics comment and test, as OUR audit's value |

## Slow (the human runs these, in order)

    uv run python experiments/0000-data-audit/audit.py            # about 10 to 25 min, reads BRATS_DATA_DIR
    uv run python experiments/0000-data-audit/summarize.py        # paste the "## train" section
    uv run python experiments/0001-splits/make_splits.py          # writes data/splits/splits.csv
    uv run python experiments/0001-splits/check_splits.py         # paste the last line
    uv run pytest -q tests/test_splits.py                         # 0 skipped once splits.csv exists

Reproduce check, never written over the committed file:
`uv run python experiments/0001-splits/make_splits.py --out /tmp/splits.csv && uv run python experiments/0001-splits/check_splits.py --compare /tmp/splits.csv`

## Part B results (2026-11-29)
- Audit (human): `wrote results/0000-data-audit/cases.csv (1251 cases)`. Summary: 1,133 patients, one grid 240x240x155 at 1 mm, HD95 empty penalty 373.13 mm, 10 cases with negative values, no unreadable or missing file.
- Split (AI, fast): `OK {'train': 797, 'val': 168, 'test': 168} patients; {'train': 886, 'val': 184, 'test': 181} cases`. `--compare` against a regenerated copy: same split for all 1251 cases.
