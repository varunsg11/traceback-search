# Traceback-Aware Retrieval of Python Bug Reports

A search engine for Python crashes. CSCE 670 (Information Storage & Retrieval, Texas A&M, Fall 2026) prototype project.

Team: Varun Sadashive Gowda (varunsg11), Daivik Sujay Rao (Daivikrao), Surya Venkata Naga Sai Vignesh Guturu (saiguturu),
Shri Harish Saravanan (shriharish)

## What it does
Paste the traceback your program printed. The tool returns GitHub issues from popular Python libraries that report
the same failure, ranked by how closely their tracebacks match. For each hit it shows the pull request that fixed the
bug and the first release that contains the fix, so the answer is often "upgrade package X to version Y". It runs as
a web page, as a search command, and as a wrapper that catches a crash and searches for It.

Why: a traceback is mostly file paths, line numbers and memory addresses, so keyword search buries the useful part.
Existing stack-trace similarity work (ReBucket, TraceSim, S3M, GPTrace) groups crashes inside a single product, and
StacerBot searches Stack Overflow. We search across projects, score the structure of the traceback, and follow each
issue to its fix and release. The full proposal is in
[`proposal/Traceback-Aware-Retrieval-of-Python-Bug-Reports.pdf`](proposal/Traceback-Aware-Retrieval-of-Python-Bug-Reports.pdf).

## Pipeline
| Step | Command | Module | Output |
|---|---|---|---|
| 1. Crawl issues, "duplicate" comments and merged PRs | `tbsearch crawl` | `crawl.py`, `github.py` | `data/raw/<owner>__<repo>/*.jsonl` |
| 2. Parse tracebacks, find duplicate pairs | `tbsearch build` | `corpus.py`, `tbparse.py` | `data/processed/issues.jsonl`, `duplicates.jsonl`, `stats.json` |
| 3. Link issues to fix PRs and releases | `tbsearch fixlink` | `fixlink.py` | `data/processed/fixes.jsonl` |
| 4. Build indexes | `tbsearch index` | `index.py`, `bm25.py` | `indexes/default/` |
| 5. Evaluate on duplicate pairs | `tbsearch evaluate` | `evaluate.py`, `metrics.py` | `runs/<name>/report.md`, `metrics.json` |
| 6. Use it | `tbsearch search`, `run`, `serve` | `rank.py`, `similarity.py`, `app.py`, `web.py` | results in the terminal or browser |

How the ranking works:
1. **Parsing** (`tbparse.py`) reads CPython and IPython/Jupyter tracebacks, including chained exceptions, Windows
   paths, quoted replies and ANSI colour codes. Each frame becomes `module:function` (for example
   `pandas.core.indexing:_getitem_axis`) with a kind: library, stdlib or user code. Line numbers, absolute paths
   and user frames are dropped.
2. **Candidates** come from three retrievers:
   - BM25 on the raw title and body words (the keyword baseline);
   - BM25 on normalized traceback tokens (exception type, message words, frames);
   - optionally, E5 dense retrieval.
3. **Traceback similarity** (`similarity.py`, after TraceSim) reranks the candidates.
   - Frames are weighted by distance to the exception and by rarity (IDF), and the two frame sequences are aligned
     with a weighted edit distance.
   - This is combined with exception-type agreement and message overlap.
4. **Fusion:** reciprocal rank fusion of all rankings. `evaluate --ltr` also trains LambdaMART (LightGBM) on the dev split.
5. **Fix linking:** merged PRs with "fixes #N" or "closes #N" are linked to issue N. A treeless git clone answers
   `git tag --contains <merge commit>`, which gives the fixed-in release with no API calls. Each fix is marked
   `released`, `unreleased` (merged but not tagged yet) or `unknown`.

## Setup
```bash
# Python 3.12 (3.14 lacks some wheels)
py -3.12 -m venv .venv                     # or: python3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # Linux / HPRC: .venv/bin/python
.venv/Scripts/python -m pip install -e . --no-deps
cp .env.example .env    # paste a GitHub token into .env (never commit it)
.venv/Scripts/python -m pytest              # 25 tests, about 5 s
```
Commands below are written as `tbsearch ...`. On Windows without activating the venv, use
`.venv/Scripts/python -m tbsearch ...`.

## Running it
```bash
tbsearch crawl                          # every repo in configs/repos.txt, resumable (state.json per repo)
tbsearch crawl --repo psf/requests      # one repo
tbsearch build
tbsearch fixlink                        # clones each repo with --filter=tree:0 (tens of MB each)
tbsearch index --dense-model intfloat/e5-large-v2    # dense on HPRC; --no-dense or e5-small-v2 on a laptop
tbsearch evaluate --ltr --name main     # add --github for the GitHub-search baseline (slow, rate limited)

tbsearch search my_traceback.txt        # or pipe a traceback on stdin
tbsearch run -- python train.py         # runs the script; if it crashes, searches for the traceback
tbsearch serve                          # demo web page at http://127.0.0.1:7860 (see below)
```

### The demo page

`tbsearch serve` starts a FastAPI app (`src/tbsearch/web.py`) that serves one hand-written page
(`src/tbsearch/static/index.html`, no build step) and three JSON endpoints: `/api/info`, `/api/examples` and
`/api/search`. The page shows:

- **the ranking**, one issue per row, drawn as a line of history: the issue, the pull request that closed it, and the
  first release that contains the fix (green: released; ochre: merged but unreleased; grey: no linked PR or unknown);
- **how the traceback was read**: the library frames we keep and the frames of the reporter's own code we ignore, and,
  for each result, which of its frames it shares with the query;
- **a ranker switch**: keyword BM25 (the baseline), traceback BM25, dense E5, frame alignment and the fused ranking,
  on the same query. Rows move to their new rank when you switch;
- **corpus and evaluation numbers**, read from `data/processed/stats.json` and the newest `runs/*/metrics.json` for
  the served index. If no evaluation run exists the page says so.

The example buttons take a traceback from an indexed issue and hide that issue from the results, the same way the
evaluation removes the query from the index. Issues that a maintainer marked as a duplicate are listed first; for
those the page also reports where each ranker puts the original.

The page uses system fonts and no external files, so the demo does not need a network connection once the E5 model
is in the Hugging Face cache.

**Crawl cost.** Without a token GitHub allows 60 requests per hour; with one, 5,000. Every endpoint returns 100 items
per request, so a repo costs (issues + PRs + comments) / 100 requests. For pandas that's several thousand requests,
about an hour per big repo on one token. Each teammate can crawl different repos with their own token. Past 1,000
results GitHub rejects page numbers, so the crawler follows the cursor in the `Link` header and saves it for resuming.

**Evaluation.**
- **Test set:** issues a maintainer marked "Duplicate of #N" are queries, and the original plus its other duplicates
  are the relevant set. We also accept closing comments from maintainers such as "Closing as a duplicate of #N"
  (not hedged, issue closed); each pair records `source` = `strict` or `closing`, and
  `evaluate --labels strict` uses only the exact marks.
- **Queries:** by default, the duplicate's traceback only (what a user would paste).
- **Split:** by time, with the oldest 30% as dev, used to tune the similarity weights and train LambdaMART; the rest is test.
- **Metrics:** MRR, Recall@1/10 (the duplicate-bug-report "recall rate": the share of queries with a relevant issue
  in the top k) and nDCG@10, with a paired Wilcoxon test against BM25 on raw text.
- **Ablations:** printed paths instead of modules (`tbsim_nonorm`), no frame weights (`tbsim_uniform`), set overlap
  instead of alignment (`tbsim_set`), and fusion without traceback similarity (`rrf_no_tbsim`).

To rebuild the proposal: `cd proposal && latexmk -pdf Traceback-Aware-Retrieval-of-Python-Bug-Reports.tex`.

## Layout
```
proposal/          ACL-format proposal (LaTeX source, references.bib, compiled PDF)
notes/             research notes: course requirements, how we picked the topic, related work
configs/repos.txt  repositories to crawl
src/tbsearch/      the package (one module per pipeline step; cli.py wires the commands)
tests/             unit tests and an end-to-end test on a synthetic crawl
data/              crawl output, processed corpus, git clones (git-ignored)
indexes/, runs/    indexes and evaluation runs (git-ignored)
```

## Status
- [x] Proposal (due Oct 17)
- [x] Code for the whole pipeline (Oct 17).
  - Tested end to end on a small live pandas sample: 2,000 issues and PRs, 3,000 comments, 445 merged PRs.
  - The full evaluation needs a token and a full crawl.
- [ ] M1 (Oct 25): corpus crawled and parsed, duplicate test set built
- [ ] M2 (Nov 4): evaluation run on the test set, dense index built on HPRC
- [ ] M3 (Nov 14): tuned results, ablations, LambdaMART, GitHub baseline, user study
- [ ] Presentation with live demo (Nov 23 – Dec 2), final report (Dec 5)

## AI use
Per the course policy, every file an AI assistant helped write says so in a comment at the top. The code, tests,
proposal and notes were drafted with help from Claude (AI assistant). Every cited claim was checked against its source.
