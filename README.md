# Traceback-Aware Retrieval of Python Bug Reports

A search engine for Python crashes. CSCE 670 (Information Storage & Retrieval, Texas A&M, Fall 2026) prototype project.

Team: Varun Sadashive Gowda (varunsg11), Daivik Sujay Rao (Daivikrao), Surya Venkata Naga Sai Vignesh Guturu (saiguturu),
Shri Harish Saravanan (shriharish)

## What it does
Paste the traceback your program printed. The tool returns GitHub issues from popular Python libraries that report
the same failure, ranked by how closely their tracebacks match. For each hit it shows the pull request that fixed the
bug and the first release that contains the fix, so the answer is often "upgrade package X to version Y". It runs as
a web page, as a search command, and as a wrapper that catches a crash and searches for it.

Why: a traceback is mostly file paths, line numbers and memory addresses, so keyword search buries the useful part.
Existing stack-trace similarity work (ReBucket, TraceSim, S3M, GPTrace) groups crashes inside a single product, and
StacerBot searches Stack Overflow. We search across projects, score the structure of the traceback, and follow each
issue to its fix and release.

**Documents**
- Final report (ACL format): [`report/Traceback-Aware-Retrieval-Final-Report.pdf`](report/Traceback-Aware-Retrieval-Final-Report.pdf)
- Proposal: [`proposal/Traceback-Aware-Retrieval-of-Python-Bug-Reports.pdf`](proposal/Traceback-Aware-Retrieval-of-Python-Bug-Reports.pdf)
- Demo guide (the web page screen by screen): [`notes/demo_guide.pdf`](notes/demo_guide.pdf)
- Plain-language explainer of the code: [`notes/project-report.pdf`](notes/project-report.pdf)

## Pipeline
| Step | Command | Module | Output |
|---|---|---|---|
| 1. Crawl issues, "duplicate" comments and merged PRs | `tbsearch crawl` | `crawl.py`, `github.py` | `data/raw/<owner>__<repo>/*.jsonl` |
| 2. Parse tracebacks, find duplicate pairs | `tbsearch build` | `corpus.py`, `tbparse.py` | `data/processed/issues.jsonl`, `duplicates.jsonl`, `stats.json` |
| 3. Link issues to fix PRs and releases | `tbsearch fixlink` | `fixlink.py` | `data/processed/fixes.jsonl` |
| 4. Build indexes | `tbsearch index` | `index.py`, `bm25.py` | `indexes/default/` |
| 5. Evaluate on duplicate pairs | `tbsearch evaluate` | `evaluate.py`, `metrics.py` | `runs/<name>/report.md`, `metrics.json` |
| 6. Use it | `tbsearch search`, `run`, `serve` | `rank.py`, `similarity.py`, `app.py`, `web.py` | results in the terminal or browser |

### Architecture
The offline steps (top) are run once and write files; the query path (bottom) loads the index once and answers
each pasted traceback.

```mermaid
flowchart TB
    subgraph offline["Offline: build the corpus and indexes"]
        direction LR
        GH[("GitHub REST API")] -->|"cursor pagination,<br/>rate-limit backoff"| CRAWL["crawl<br/>crawl.py, github.py"]
        CRAWL --> RAW[("data/raw/owner__repo/<br/>issues, comments, pulls .jsonl")]
        RAW --> BUILD["build<br/>corpus.py, tbparse.py<br/>parse + normalize tracebacks,<br/>find duplicate pairs"]
        BUILD --> PROC[("data/processed/<br/>issues.jsonl, duplicates.jsonl,<br/>known_packages.json, stats.json")]
        RAW --> FIX["fixlink<br/>fixlink.py<br/>closing PR, merge commit,<br/>first release tag, backports"]
        CLONE[("treeless git clones<br/>data/clones/")] --> FIX
        FIX --> FIXES[("data/processed/fixes.jsonl")]
        PROC --> INDEX["index<br/>index.py, bm25.py"]
        INDEX --> IDX[("indexes/name/<br/>bm25_raw, bm25_tb, dense.npy,<br/>segments.pkl, idf.json, meta.jsonl")]
        IDX --> EVAL["evaluate<br/>evaluate.py, metrics.py<br/>family split, tuning, ablations,<br/>LambdaMART, Wilcoxon"]
        PROC --> EVAL
        EVAL --> RUNS[("runs/name/<br/>metrics.json, per_query.jsonl, report.md")]
    end

    subgraph online["Query time: Searcher in rank.py"]
        direction LR
        Q["pasted traceback<br/>web page, search, run"] --> PARSE["parse + normalize<br/>tbparse.py"]
        Q --> B1["BM25 on raw words"]
        PARSE --> B2["BM25 on traceback tokens"]
        Q --> D1["E5 dense, optional"]
        B1 --> POOL["candidate pool<br/>top 100 of each, union"]
        B2 --> POOL
        D1 --> POOL
        POOL --> TS["traceback similarity<br/>similarity.py<br/>position x IDF frame weights,<br/>weighted alignment, type, message"]
        B1 --> RRF["reciprocal rank fusion"]
        B2 --> RRF
        D1 --> RRF
        TS --> RRF
        RRF --> OUT["ranked issues<br/>+ fix PR + fixed-in release"]
    end

    IDX -.->|"loaded once"| POOL
    FIXES -.-> OUT
    RUNS -.->|"tuned weights, numbers panel"| WEB["serve: web.py + static/index.html<br/>/api/info, /api/examples, /api/search"]
    OUT --> WEB
    OUT --> CLI["search / run: app.py"]
```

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
5. **Fix linking:** merged PRs with "fixes #N" or "closes #N" are linked to issue N. A treeless git clone gives the
   first release tag that contains the merge commit, with no API calls (one `git rev-list` per tag, oldest release
   first, so each commit gets its lowest release). Each fix is marked `released`, `unreleased` (merged but not
   tagged yet) or `unknown`. Issues with no closing PR get no link; we do not guess one.
   - **Backports:** one `git log --all` pass per clone finds other commits that carry the same PR ("Backport PR #N",
     `backport-N` branches, the `(#N)` squash suffix kept by cherry-picks, `cherry picked from commit`). `fixed_in`
     is the lowest release over the main-line commit and these copies; `fixed_in_mainline` and `via` say which won.
   - **Merge strategies:** merge, squash and rebase merges all leave `merge_commit_sha` on the base branch with the
     whole change reachable from it, so tag containment is correct for each; the strategy (from the commit's parent
     count and squash suffix) is recorded per PR. For old PRs, GitHub's `merge_commit_sha` is often its test merge,
     which is on no branch; there we use the real merge commit, found by its subject "Merge pull request #N from".

## Setup
```bash
# Python 3.12 (3.14 lacks some wheels)
py -3.12 -m venv .venv                     # or: python3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # Linux / HPRC: .venv/bin/python
.venv/Scripts/python -m pip install -e . --no-deps
cp .env.example .env    # paste a GitHub token into .env (never commit it)
.venv/Scripts/python -m pytest              # 38 tests, about 5 s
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
tbsearch evaluate --ltr --name main_leakfree   # add --github for the GitHub-search baseline (slow, rate limited)
tbsearch evaluate --ltr --labels strict --name strict_leakfree
tbsearch evaluate --ltr --split query --candidates all --name main_leaky   # the old, leakier protocol
tbsearch fixlink --report               # coverage -> runs/fixlink/coverage.{md,json}
tbsearch fixlink --sample-check 50      # links to verify by hand -> runs/fixlink/manual_check.csv
tbsearch fixlink --score-check runs/fixlink/manual_check.csv   # accuracy with 95% Wilson intervals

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
  the served index. If no evaluation run exists the page says so;
- **a light / dark theme toggle**, which follows the operating system's setting until you choose.

The example buttons take a traceback from an indexed issue and hide that issue from the results, the same way the
evaluation removes the query from the index. Issues that a maintainer marked as a duplicate are listed first; for
those the page also reports where each ranker puts the original. Among them, test queries where the fused ranking
beats keyword BM25 come first (`web.demo_order`), so the buttons are favourable examples; the numbers section shows
the averages. `web.DEMO_LEAD` puts pandas#56777 first by hand: the top query by that rule, pandas#39126, finds an
original whose only closing PR adds a test, so its fixed-in release is wrong.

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
- **Split:** by duplicate family (a connected group of issues linked by duplicate marks). Families are ordered by
  their first query; the oldest, about 30% of queries, are dev (tune the similarity weights, train LambdaMART) and
  the rest are test. No family is in both splits. `--split query` gives the old per-query time split.
- **Candidates:** a query filed at time t can only retrieve issues created before t, and only those count as
  relevant. `--candidates all` hides only the query itself (the old setting). BM25 and frame IDF statistics are
  still computed over the whole corpus.
- **Metrics:** MRR, Recall@1/10 (the duplicate-bug-report "recall rate": the share of queries with a relevant issue
  in the top k) and nDCG@10, with a paired Wilcoxon test against BM25 on raw text. Each ablation is also tested
  against the full method it comes from ("p vs full method").
- **Ablations:** printed paths instead of modules (`tbsim_nonorm`), no frame weights (`tbsim_uniform`), set overlap
  instead of alignment (`tbsim_set`), and fusion without traceback similarity (`rrf_no_tbsim`).

To rebuild the documents: `cd report && latexmk -pdf Traceback-Aware-Retrieval-Final-Report.tex`
(the proposal builds the same way in `proposal/`).

## Layout
```
report/            ACL-format final report (LaTeX source, references.bib, compiled PDF)
proposal/          ACL-format proposal (LaTeX source, references.bib, compiled PDF)
notes/             research notes (topic choice, related work), demo guide, code explainer
PRODUCT.md         who the demo page is for; DESIGN.md: its visual design system
configs/repos.txt  repositories to crawl
src/tbsearch/      the package (one module per pipeline step; cli.py wires the commands)
tests/             unit tests and an end-to-end test on a synthetic crawl
data/              crawl output, processed corpus, git clones (git-ignored)
indexes/, runs/    indexes and evaluation runs (git-ignored)
```

## Results
From `runs/main_leakfree/report.md` (`evaluate --ltr --name main_leakfree`, e5-small-v2 dense index): 85 test
queries, 36 dev, 117 duplicate families with none in both splits, only issues filed before each query searchable.

| Method | MRR | R@1 | R@10 | p vs BM25 raw |
|---|---|---|---|---|
| BM25 on raw text (baseline) | **0.414** | **0.329** | **0.553** | |
| Fused (RRF) | 0.359 | 0.282 | 0.506 | 0.13 |
| Traceback similarity | 0.355 | 0.306 | 0.447 | 0.047 |
| LambdaMART | 0.354 | 0.294 | 0.447 | 0.066 |
| Dense E5 | 0.199 | 0.153 | 0.282 | < 0.001 |

- Keyword BM25 is best. Under the old protocol (`runs/main_leaky`), fused looked better (MRR 0.373 vs 0.345), but
  in 19 of the 85 queries its top hit was an issue filed after the query. With strict "Duplicate of #N" labels only
  (`runs/strict_leakfree`, 33 test queries) the order is the same: BM25 0.355, fused 0.253.
- Path normalization is the one component that clearly helps: traceback similarity drops from 0.355 to 0.260 without
  it (p = 0.004). Frame weighting and alignment are not significant.
- Where BM25 beats fusion (26 queries), the original often has no parseable traceback (10) or shares no library
  frame with the query (13), so the traceback rankers cannot help.
- Fix linking (`runs/fixlink/coverage.md`): 3,022 of 10,899 issues with a traceback (27.7%) link to a closing PR;
  2,938 released, 47 unreleased, 37 unknown; 623 ship earlier through a backport.

