# 0001. Literature map: build spec

**Status**: built 2026-11-29 (kickoff Step 3, on `main`). Answers: the gap claim behind RQ1 to RQ5, and the citations in `writing/proposal/proposal.tex`.

## Goal
Verify the 19 `writing/refs.bib` entries, find the closest prior work, and confirm or rewrite the research gap. Every search is logged so the review can be repeated.

## What is built

1. **Paper search script, ported (ADR 0003).** Source: `qarar-research` commit `62caa5e`.
   - `experiments/0006-literature/fetch_papers.py` comes from `experiments/0006-literature/fetch_papers.py` there.
   - `tests/test_fetch_papers.py` comes from `tests/test_fetch_papers.py` there.
   - Edits, and nothing else:
     - a header line naming the source commit
     - the User-Agent changed to the generic `thesis-literature-search/1.0` (no name, no email)
     - the docstring example query changed
     - three long lines wrapped to satisfy this repo's ruff line limit (100); the logic is unchanged
   - Folder number 0006 is the next free number after the planned 0000 to 0005 (`experiments/AGENTS.md`).
2. **Search record.** Six kickoff queries, run once each, 25 results each, from 2016. They are logged in `docs/literature/search-log.csv`, with 137 candidates in `candidates.csv`. PDFs are in `~/literature-pdfs` (outside git).
3. **Verification of the 19 entries.** The result for each key is in `docs/literature/index.md`.
4. **Notes.** One section per paper opened, in `docs/literature/review-notes.md`.
5. **Fixes in the writing.** Wrong `refs.bib` fields are fixed. Citing sentences that a source does not support are rewritten. New entries go into `refs.bib` only for papers that have a note.
6. **Gap statement.** This is rewritten in `index.md` (section Gap) after the closest prior work has been read.

## Rule for "verified"
A key is **verified** when all three hold:
1. The DOI or arXiv id, the authors, the year and the venue match a primary record opened in a chat (Crossref, arXiv, PMLR/NeurIPS page, PMC or the publisher).
2. The **sentence that cites it** is supported by text opened in a chat (an abstract at least). Its "used for" label is not enough.
3. Every field still unconfirmed is named, for example an LNCS volume behind a login page.

The levels are: `yes`, `yes, minor field open`, `partial` (the record matches but the claim was rewritten or only partly supported), and `no`. A paywalled paper with no open copy under the same title is "not read", and the human is asked for the PDF.

## Acceptance criteria
- AC-1: `fetch_papers.py` and its test are ported with the source commit recorded. `ruff check .` and `pytest -q` pass. No test uses the network.
- AC-2: every search is in `search-log.csv`, and no query is run twice.
- AC-3: each of the 19 keys has a status in `index.md`, with the source opened.
- AC-4: each paper opened has a note with its source and its level (full text, abstract, record).
- AC-5: the closest prior work is named, and the gap claim is stated against it, without the word "first".
- AC-6: the two questions owed by Step 1 are answered or marked "not found": the official BraTS 2023 GLI citation list, and the BraTS empty-mask HD95 rule. The frozen protocol is **not** changed here.
- AC-7: the proposal still builds with `latexmk -xelatex`.

## Not in scope
- A systematic review with inclusion counts (later, if the supervisor asks).
- Reading every candidate. Only the closest work and the cited entries are read.
- Changing the evaluation protocol.
