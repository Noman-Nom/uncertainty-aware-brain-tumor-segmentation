# 0001. Literature map: verify

All checks are fast and the AI may run them. Run from the repo root with `UV_PROJECT_ENVIRONMENT` set (ADR 0001).

| AC | Check |
|---|---|
| AC-1 | `uv run ruff check .` gives "All checks passed!". `uv run pytest -q tests/test_fetch_papers.py` gives 9 passed. `grep -n "62caa5e" experiments/0006-literature/fetch_papers.py` gives one line. `grep -n "qarar" experiments/0006-literature/fetch_papers.py` shows only that line. |
| AC-2 | `cut -d, -f2 docs/literature/search-log.csv \| sort \| uniq -d` prints nothing. |
| AC-3 | `docs/literature/index.md` has 19 rows, none blank in the Verified column. |
| AC-4 | Each key marked `yes` or `partial` has a bullet in `review-notes.md` naming its source. |
| AC-5 | `grep -ni "first" docs/literature/index.md` finds no claim of novelty. |
| AC-6 | `index.md` has the sections "BraTS 2023 citation list" and "Empty-mask HD95". `git diff` on `docs/architecture/system-overview.md` is empty. |
| AC-7 | `cd writing/proposal && latexmk -xelatex proposal.tex` builds the PDF with no undefined citations (`grep -c "undefined" proposal.log` gives 0). |

Re-run the search (optional, uses the shared OpenAlex budget): the six queries in `search-log.csv` with `--limit 25`.
