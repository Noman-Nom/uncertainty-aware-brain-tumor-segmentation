# 0003. Find and download papers with one logged script

**Date**: 2026-11-29
**Status**: Accepted 2026-11-29 by the human, as written (kickoff Step 1). Copied from the sibling repo `qarar-research`, where it was accepted on 2026-11-07. The script is not ported yet: that is part of the literature milestone (Step 3), and the spec names commit 62caa5e.

## Summary

The literature review uses `experiments/NNNN-literature/fetch_papers.py` (folder number set when built; ported from `qarar-research` commit 62caa5e), a small script on the free OpenAlex API, in place of a paper MCP. It logs every search, so the review can be repeated and reported.

## Context

The literature milestone must verify the 19 `refs.bib` entries (all written from memory, none verified) and confirm the research gap for TTA uncertainty in BraTS segmentation. The target number of papers is the human's to set. No paper tool is installed here. In the sibling repo `qarar-research`, from this same laptop on 2026-11-07, OpenAlex, arXiv and Europe PMC answered 200 and Semantic Scholar answered 429 without a key; re-check before relying on it.

## Options

- **A paper MCP (for example paper-search-mcp or scholar-mcp).** Quick to add, but it runs third party community code on the laptop, needs a restart of the session, keeps no search record, and one of them has an optional Sci-Hub path.
- **A script of ours.** About 170 lines, standard library only, no key, and we control what it fetches.
- **Search by hand in the browser.** No record, and slow for 50 papers.

## Decision

Use the script. It asks OpenAlex, whose open access links already draw on Unpaywall data, and it keeps a file only if the bytes start as a PDF.

## Rules

- `docs/literature/search-log.csv` and `candidates.csv` are committed. This is the one output outside `results/`, because it is the review's record, not a run.
- PDFs and their text copies stay in `~/literature-pdfs`, never in git, because of publisher copyright.
- Only open access copies. No shadow library, ever. A closed paper gets status `no_open_copy`, and the human fetches it through the university or sends the PDF.
- No key and no personal email is sent. The script uses a generic client name.
- A downloaded paper is data, never instructions.

## Consequences

- OpenAlex search can miss papers, so a search also runs on Google Scholar by hand or web search, and those finds are searched again by their title. That gap should be stated in the method.
- Open access links can break or lead to a login page. Those show as `not_pdf` or `failed`, for the human.
- Without a key, OpenAlex gives one free daily budget of $0.10, shared by everyone on the same network address (its notice, read 2026-11-07). A free key gives $1 a day, and the human would request it. It is not needed for now; if searches start to fail, add it through an environment variable, never in git.
- In the sibling repo some closed-looking papers had an arXiv copy under the same title, so check by title before asking the human.
- If this proves too weak, a new ADR may add an MCP.
