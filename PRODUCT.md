# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack
One hand-written HTML/CSS/JS page served by `tbsearch serve` through FastAPI (confirmed Nov 11, 2026). No front-end
framework and no build step. It replaces the earlier Gradio page.

## Users
- Python developers who have just hit a crash and hold a traceback.
- For the course: the CSCE 670 instructor and classmates watching a 3–4 minute live demo over Zoom screen share.

## Product Purpose
A developer pastes a Python traceback and gets the GitHub issues, across the crawled libraries, that report the same
failure. Each hit shows the pull request that fixed the bug and the first release that contains the fix. Success is
finding the right issue in the top results without the developer rewording the error.

## Positioning
The search scores the structure of the traceback (library frames, their order, the exception type and message)
across projects, and follows each issue to its fix and release. Stack-trace similarity itself is prior work
(ReBucket, TraceSim, S3M, StacerBot); we never claim otherwise.

## Operating Context
- Runs locally: `tbsearch serve`, opened in a browser, shared on Zoom.
- The same search is available in the terminal (`tbsearch search`, `tbsearch run`).

## Capabilities and Constraints
- The page must show four things (confirmed): paste → ranked issues with fix; how the traceback was parsed
  (library frames kept, user frames ignored, frames shared with each result); a switch between the BM25 text
  baseline and the fused ranking on the same query; corpus and evaluation numbers.
- Rankings available per query: `bm25_raw`, `bm25_tb`, `dense`, `tbsim`, `rrf`.
- Fix status is one of: fixed in a release, merged but unreleased, PR found with release unknown, or no linked PR.
  "Unknown" is shown as unknown, never guessed.
- Every number on the page comes from files the pipeline writes (`data/processed/stats.json`, `runs/*/metrics.json`).

## Evidence on Hand
- Corpus statistics in `data/processed/stats.json`; evaluation tables in `runs/<name>/metrics.json` once a run exists.
- As of Nov 11 only a pandas sample is indexed and there are no evaluation numbers. The page must say so rather
  than show placeholders.

## Product Principles
1. Show the evidence for a match (shared frames, component scores), not just a rank.
2. Say "unknown" when the data does not support an answer.
3. No number on the page that a script did not produce.
4. Readable on a shared screen: large enough text, no reliance on hover.
