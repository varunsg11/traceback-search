# CLAUDE.md

This is a CSCE 670 (Information Storage & Retrieval, Texas A&M, Fall 2026) **prototype project**:
**Traceback-Aware Retrieval of Python Bug Reports**.
- **What it does:** a search engine where a developer pastes a Python traceback and gets the GitHub issues, across
  about 100 popular libraries, that report the same failure.
- **What each hit shows:** the pull request that fixed the bug and the first release that contains the fix.

## Repository layout
- `proposal/`: the ACL-format proposal (LaTeX, `references.bib`, compiled PDF). Reuse this setup for the final report.
- `notes/research.md`: course requirements, how we picked this topic (and the ideas we dropped), related work, open questions.
- `notes/handoff.md`: where things stand and what to do next. **Read it first in a new chat.**
- `configs/repos.txt`: the repositories to crawl.
- `src/tbsearch/`: the package, with one module per pipeline step.
  - `web.py` + `static/index.html` are the demo page (`serve`); `PRODUCT.md` and `DESIGN.md` describe it.
  - `cli.py` wires up the commands `crawl`, `build`, `fixlink`, `index`, `evaluate`, `search`, `run` and `serve`.
  - Run them with `.venv/Scripts/python -m tbsearch <cmd>`.
- `tests/`: unit tests plus an end-to-end test on a synthetic crawl (`.venv/Scripts/python -m pytest`).
- `data/`, `indexes/`, `runs/` and `.env` are git-ignored.

## Status and next step
- **Oct 17:** we switched from the earlier research topic (citation-graph PPR on LitSearch; see git commit `fb35fcb`)
  to this prototype, and rewrote the proposal.
  - Team (in `proposal/Traceback-Aware-Retrieval-of-Python-Bug-Reports.tex` and `README.md`): Varun Sadashive Gowda (varunsg11), Daivik Sujay Rao (Daivikrao),
    Surya Venkata Naga Sai Vignesh Guturu (saiguturu), Shri Harish Saravanan (shriharish).
  - The repo folder and GitHub repo are still named `LitSearch-CitationPPR`.
- **Oct 17, later:** the whole pipeline is coded and tested.
  - 19 tests pass (25 since Nov 12).
  - Live smoke test on a pandas sample (newest 2,000 issues and PRs, 3,000 comments, 445 merged PRs):
    - 258 issues, of which 13 have a traceback (12 with library frames);
    - 270 issues linked to fix PRs (56 released, 213 unreleased, 1 unknown);
    - search, `run` and `serve` all work.
  - That sample had **0 usable duplicate pairs**, because all 5 duplicate marks were on PRs. So no real evaluation
    numbers exist yet.
- **Nov 11:** the Gradio page was replaced by a FastAPI app and a hand-written page (git-graph look: each result is
  a lane issue → fix PR → release; ranker switch; parsed frames; corpus and evaluation numbers).
  - Checked in Chrome on the pandas sample. On that sample no result shares a library frame with the example queries,
    so the shared-frame highlighting has only been exercised by the unit tests.
  - The proposal names Gradio; say FastAPI in the report.
- **Nov 12:** full crawl of the Core 4 (pandas, numpy, scikit-learn, transformers) finished with a token.
  - `build`: 75,050 issues, 10,899 with a traceback, 296 known packages.
  - Exact "Duplicate of #N" marks gave only 47 pairs, so `corpus.py` also accepts non-hedged maintainer closing
    comments ("closing as duplicate of #N"): **121 pairs** (47 strict + 74 closing), 2011–2026, none cross-repo.
    Most marks are dropped because the duplicate has no traceback (911 of them).
  - 25 tests pass. Dense encoding saves chunks to `indexes/<name>/dense_parts/`, so a killed `index` resumes.
  - `index` with e5-small-v2 (about 2.5 h on the laptop CPU, run in the user's own terminal).
  - `evaluate --ltr --name main` (85 test / 36 dev queries, traceback-only queries):
    - RRF MRR 0.373 / R@1 0.306 vs BM25 raw 0.345 / 0.247, but BM25 has the best R@10 (0.518 vs 0.482).
    - **No method is significantly better than BM25** (RRF p = 0.46).
    - Significant: normalization ablation (tbsim 0.337 → 0.268 without it, p = 0.009), and dense alone is worse
      (MRR 0.182, p < 0.001). LambdaMART (36 training queries) does not help (0.314).
    - `runs/main_strict` (`--labels strict`, 33 test queries) shows the same picture.
  - The demo page shows the newest run with labels = all, not the strict run, and ranks with that run's tuned
    similarity weights.
  - `fixlink --with-traceback`: 3,043 issues linked (2,577 released, 190 unreleased, 276 unknown).
  - Demo checked in Chrome on the full index (about 230 ms per query). Example buttons are chosen from test
    queries where fused beats BM25 (`web.demo_order`), one per repo. Best demo: pandas#39126 (TypeError), fused
    ranks the marked original #38947 at #1, keyword BM25 at #6. Say on stage that it is a favourable example and
    point to the averages table.
- **Nov 28 (instructor feedback on the proposal, presentation slot Nov 30):** the instructor asked for (1) duplicate
  families kept in one split, (2) candidates restricted to issues filed before each query, (3) explicit handling of
  backports and merge strategies, (4) fix-link coverage reported next to the accuracy of manual checks. All four
  are implemented; 31 tests pass.
  - `evaluate` now defaults to `--split family --candidates before`. Runs: `runs/main_leakfree` (headline),
    `runs/strict_leakfree`, `runs/main_leaky` (old protocol, reproduces `runs/main` exactly).
  - **Leak-free headline is negative:** BM25 raw MRR 0.414 is best; fused RRF 0.359 (p = 0.13 vs BM25);
    tbsim 0.355 is significantly *worse* than BM25 (p = 0.047). Per query, fused beats BM25 on 15, loses on 26,
    ties 44. The family split changed nothing (no family straddled); the time restriction caused the flip.
  - **Correction:** the old "normalization p = 0.009" was tbsim_nonorm vs BM25. Against tbsim itself it is
    p = 0.030 (old) / 0.004 (leak-free). Reports now have a "p vs full method" column. Weighting and alignment
    ablations are not significant.
  - `fixlink` handles backports and legacy merges: 3,022 of 10,899 traceback issues (27.7%) link to a closing PR;
    2,938 released, 47 unreleased, 37 unknown (was 276 unknown); 623 ship earlier via a backport.
    `fixlink --report`, `--sample-check 50` (CSV for teammates to fill), `--score-check` (Wilson CI).
  - **Known wrong link:** pandas#38947 (found by the old best demo query pandas#39126) is "closed" by PR #46451,
    which only adds a test (title starts with TST), so the page says fixed in 1.5.0. pandas#20756 has the same
    problem. Not fixed in the data (no guessing); mention it as an error type.
  - **Nov 29: demo now leads with pandas#56777** (`web.DEMO_LEAD`; AttributeError on Int64Dtype): fused ranks the
    marked original #55069 at #1, keyword BM25 at #2; its fix PR #57173 shipped in 2.2.1 through a backport, while the
    main line only has it in 3.0.0. The other buttons: numpy#16198, transformers#23233, scikit-learn#29042.
  - Slides: Claude artifact https://claude.ai/artifact/4H5fGyY8fLns59oku9EgTh (13 slides, speaker notes).
- **Next:** teammates fill `runs/fixlink/manual_check.csv`; rehearse the demo; write the ACL report (Dec 5).

## Course context
- **Instructor:** Yu Zhang (TAMU). He works on text mining and language models for scientific literature, and he is the
  last author of the DCI agentic-search paper (arXiv 2605.05242, NeurIPS'26). Be precise about prior work.
- **Course website:** https://yuzhang-teaching.github.io/CSCE670-F26.html
- **Lecture slides:** `../ISR-670/Docs/Week*.pdf`. Read them with `pdftotext` or the Read tool. Don't copy them into this
  repo, since they're the instructor's material.
- **Grading:** the project is 20% of the course: proposal 2%, presentation 9%, report 9%.
  Individual contribution is judged through peer feedback and **commits to this repo**, so teammates should commit their own work.
- **Prototype-project rules** (Week 5, pp. 64–65):
  - The proposal answers seven questions: what the tool does, why we need it and who uses it, whether it already exists
    and how ours differs, how we build it (data and core algorithm), what resources we reuse, how we show it's useful,
    and a timeline.
  - We must use **non-trivial data** (an API, a downloaded collection or a crawler). Ours is the GitHub REST API plus
    the BigCode issues dump.
  - The final presentation must include a **3–4 minute live demo**.
  - "We evaluate what you add, rather than what you use" (p. 70).
- **Presentation:** Nov 23, Nov 30, Dec 1 or Dec 2, on Zoom, 8–10 min, any slide template.
- **Final report:** due **Dec 5**, **3–5 pages** (prototype length), ACL format.

## Milestones and course dates
| Date | What |
|---|---|
| Oct 25 | **M1:** corpus crawled and parsed; duplicate test set built; counts of issues with tracebacks per repo |
| Oct 28 / Nov 2 | Quiz 3 / HW3 due |
| Nov 4 | **M2:** BM25, dense and traceback similarity run end to end on the test set; first web page |
| Nov 14 | **M3:** fusion, fix linking, all result tables and ablations |
| Nov 18 / Nov 23 | Quiz 4 / HW4 due |
| Nov 23 – Dec 2 | Presentation with live demo |
| Dec 5 | Final report |

## Framing: what we claim and what we must not claim
- **Stack-trace similarity already exists.** Never write that nobody compares stack traces.
  - ReBucket (ICSE 2012) does it inside one product's crash reports, and so do TraceSim (arXiv 2009.12590),
    S3M (arXiv 2103.10526) and GPTrace (arXiv 2512.01609, ICSE'26).
  - Duplicate bug-report retrieval (Runeson et al. ICSE 2007; Sun et al. ASE 2011) works inside one tracker.
- **StacerBot** (arXiv 2209.14422) already searches Stack Overflow with a full stack trace. It reports up to
  50 seconds per query on a 300 GB RAM server.
- **What we add:**
  - searching **across projects**;
  - scoring the **structure** of Python tracebacks;
  - following each issue to its **fix and release**;
  - an evaluation on duplicate-marked GitHub issues.
- Don't claim the duplicate labels are complete. Unmarked duplicates exist, so measured recall is a lower bound.
- Re-check prior work before the report. Search for cross-project traceback search tools and for Python-specific work.

## Data
- **GitHub REST API** with a personal access token kept in `.env` as `GITHUB_TOKEN`. Never commit it, print it or paste it into notes.
  - Authenticated requests are limited to 5,000 per hour.
  - The issues endpoint also returns pull requests (items with a `pull_request` key).
- **Duplicate labels:**
  - When someone with write access comments "Duplicate of #N", GitHub records a marked-as-duplicate timeline event.
  - Also check the `duplicate` label and issues closed with a duplicate state reason.
  - Confirm the exact API event names in week 1.
- **BigCode `the-stack-github-issues`** (Hugging Face) is a bulk fallback.
  - About 31M threads; gated, so you must accept its terms.
  - Comment authors are masked.
  - It is older than a fresh crawl.
- Raw crawl output goes under `data/raw/<owner>__<repo>/` as JSON lines.
  - `issues.jsonl` holds every issue and PR.
  - `comments.jsonl` keeps only comments containing "duplicate"; pass `--keep-all-comments` to keep everything.
  - `pulls.jsonl` holds merged PRs with `merge_commit_sha`.
  - `state.json` stores the next cursor URL for resuming.
- **Cursor pagination is mandatory.** Page numbers past 1,000 results return HTTP 422 ("use cursor based
  pagination"), so `github.py` always follows the `Link: rel="next"` URL.
- Report how many issues per repo contain a parseable traceback, and how many are screenshots only (not parseable).
- Open files with `encoding='utf-8'`.

## Method conventions
- **Parsing:**
  - Handle Markdown code fences, quoted replies, truncated tracebacks and chained exceptions
    ("During handling of the above exception…", "The above exception was the direct cause…").
  - Handle Python 3.11+ caret lines and `ExceptionGroup`.
  - Normalize Windows and POSIX paths.
  - Strip line numbers, absolute paths, hex addresses and the `site-packages/` prefix.
  - Mark user-code frames as noise (frames outside installed packages).
- **BM25:** our own sparse-matrix BM25 in `bm25.py`, using bm25s-style eager scoring, k1=1.2, b=0.75 and the Lucene IDF.
  - It replaces the `bm25s` package named in the proposal, with the same method.
  - There are two indexes: `bm25_raw` on title + body words, and `bm25_tb` on traceback tokens
    (`t:<exception>`, message words, `f:<module>:<func>`, `m:<module>`).
- **Dense:** E5 with the `query: ` / `passage: ` prefixes, over title + body (first 2,000 characters).
  - Exact NumPy dot-product search; no FAISS at this scale.
  - Default model is `intfloat/e5-large-v2` (use HPRC); `e5-small-v2` works on a laptop.
- **Known packages:** top-level names seen at least 3 times in site-packages frames, plus the crawled repos' import
  names (`corpus.IMPORT_NAMES`). They map source-checkout and relative Cython paths to modules.
- **Traceback similarity:** TraceSim-style.
  - Frame weight = position weight (bottom frames, nearest the exception, count most) × IDF of the frame over the corpus.
  - Compare two frame sequences with a weighted global alignment (Needleman–Wunsch).
- **Fusion:** RRF first; LambdaMART (LightGBM, `lambdarank`) only if there's time, trained on the older part of the test set.
- **Fix linking:**
  - Path: closed / cross-referenced timeline events → closing PR → merge commit → earliest tag containing the commit.
  - Report "unknown" when there is no linked PR. Don't guess.
- **Evaluation:**
  - Metrics: MRR, Recall@1/10, nDCG@10, with a paired Wilcoxon test against BM25 on the raw text.
  - Split duplicate pairs by time: tune on older pairs and report on newer ones.
  - Ablate normalization, frame weighting and alignment one at a time.
- **No paid APIs.** Only open models, run on TAMU HPRC or a laptop.
- Every number in the report has to come from a script in `src/` that the README documents.

## Known pitfalls
- **Leakage:**
  - Remove the query issue from the index.
  - Comments on the original posted after the duplicate was filed often quote the duplicate's traceback; strip them.
  - Maintainers' "Duplicate of #N" comments must not be indexed as text.
- **Rate limits:** watch the `X-RateLimit-*` headers and back off on secondary limits. Cache every response under `data/raw/`.
- **Versions inside paths:** `site-packages/numpy-1.26.4…` paths carry versions. Normalize them for matching, but keep
  them as a separate field for fixed-in reasoning.
- **Screenshots:** issues that only have an image of the traceback can't be parsed. Count them, don't OCR them (out of scope).
- **Python prints the most recent call last.** Don't port position weights from Java/C# stack-trace papers without flipping the order.
- **Redacted paths:** reporters write paths like `<...>/venv/lib/python3.13/site-packages/pandas/...`. The
  site-packages rule must run before the `<stdin>`-style pseudo-file check. This bug was found on real data and fixed.
- **Comment listing cap:** `/repos/{o}/{r}/issues/comments` stops at page 300 (30,000 comments); page 301 is HTTP 422
  ("pagination is limited for this resource"). `crawl.crawl_comments` lists by `updated_at` and opens a new window
  with `since=` at each cap. Found Nov 11; before that every repo had only its oldest 30,000 comments.
- **Duplicate marks on PRs:** in recent pandas history every maintainer "Duplicate of #N" comment was on a PR, not an
  issue. `stats.json` counts these as `dropped_query_not_issue`.
- **Fixed-in on new fixes:** recent main-branch fixes are often in no tag yet (status `unreleased`) or only in a
  pre-release such as `3.1.0rc0`. Backported fixes may ship earlier than the first main-line tag says.
- **Windows:** `subprocess` can't resolve relative executables like `.venv/Scripts/python.exe`, so `app.cmd_run` uses
  `shutil.which`. Set `PYTHONIOENCODING=utf-8` in Git Bash so tqdm and Unicode output don't fail.

## Code we can reuse from ISR-670 (our own HW solutions)
- `../ISR-670/HW2/<UIN>_hw2.ipynb`: hand-written `bm25_scores()` / `bm25_idf()` (k1=1.2, b=0.75) for small sanity
  checks. Use `bm25s` at corpus scale.
- `../ISR-670/HW1/<UIN>_hw1.ipynb` `tokenize()`: specific to lyrics. **Don't** use it for tracebacks or code.

## Environment
- Windows 11. Two shells are available: Git Bash (POSIX) and PowerShell 5.1.
  `gh` is **not** installed, so publish and push through GitHub Desktop.
- Make a project-local `.venv` and install packages **only** into it: `.venv/Scripts/python.exe -m pip install <pkg>`.
  Never use the global Python.
- The default Python is 3.14, but faiss-cpu and lightgbm may not have 3.14 wheels.
  If an install fails, create the venv from Python 3.12 instead (`C:\Users\Varun\AppData\Local\Programs\Python\Python312\python.exe`).
- **HPRC:** Grace (A100) or ACES (H100) through Slurm. Put the venv or conda env and the HF cache in `$SCRATCH`, not `$HOME`.
  Only E5 encoding needs a GPU, and even that runs on a laptop for a subset.
- **LaTeX:** MiKTeX is installed (`C:\Users\Varun\AppData\Local\Programs\MiKTeX\miktex\bin\x64`).
  Build with `cd proposal && latexmk -pdf Traceback-Aware-Retrieval-of-Python-Bug-Reports.tex`.
  - ACL page limits exclude references.
  - After every build, check the page count and grep the log for `undefined`.

## Academic integrity (course policy)
- Outside help is allowed, but every place it shaped the code must be **cited in a code comment**.
  For example: `# Written with help from Claude (AI assistant)` or `# Based on a StackOverflow answer (search: "...")`.
  The proposal and report acknowledge AI help in a short paragraph.
- Don't share code with other teams and don't use other students' code.
- Only cite references we have verified on arXiv, the ACL Anthology or the publisher's site. Never invent bib entries or page numbers.

## Writing (report, slides, README)
- Write plainly in first person plural ("we"). Use concrete numbers from our own runs.
  No marketing language and no filler.
- Report failures and negative results next to the wins.
- When a deliverable states a format (ACL template, page limits, required questions), follow it exactly. Don't present it as optional.

## Explaining concepts
When asked to explain an IR concept, give an ELI5 version first and then a grad-level version (math and intuition).
