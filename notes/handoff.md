# Handoff: where things stand (updated Nov 28, 2026)

**Nov 28:** see the Nov 28 entry in CLAUDE.md "Status and next step" for the current state (leak-free
evaluation, backport-aware fix linking, slides). Everything below the line is the Nov 11 state.

---

Start a new chat with: *"Read CLAUDE.md and notes/handoff.md, then continue from 'Next steps'."*

## The project in one paragraph
**Traceback-Aware Retrieval of Python Bug Reports**, a CSCE 670 *prototype* project (not research).
- **What it does:** a developer pastes a Python traceback; the tool returns matching GitHub issues across about 58
  popular Python repos, with the fixing PR and the first release that contains the fix.
- **Team:** Varun Sadashive Gowda (varunsg11), Daivik Sujay Rao (Daivikrao), Surya Venkata Naga Sai Vignesh Guturu
  (saiguturu), Shri Harish Saravanan (shriharish).
- **Deadlines:** proposal Oct 17, 11:59pm CT (Canvas, one member submits); presentation with a 3–4 min live demo
  Nov 23 – Dec 2; report (3–5 pp, ACL) Dec 5.

## How we got here
- **First topic:** a research project on citation-graph PPR over LitSearch. That proposal is in git commit `fb35fcb`.
- **The switch:** after comparing about 19 prototype ideas (`notes/research.md`), the team picked traceback search for
  three reasons: every developer has the problem, duplicate marks give free labels, and the demo is a single paste.
- **Considered and kept as a fallback:** narrowing to the GPU/ML stack (PyTorch, CUDA, vLLM, flash-attention) with
  environment-aware ranking from `collect_env` output.
- **The user's preference:** when there are options, show them in a comparison table and let the user decide.

## Done so far
- **Proposal:** `proposal/Traceback-Aware-Retrieval-of-Python-Bug-Reports.{tex,pdf}`.
  - Answers the seven slide-64 prototype questions. Body is 2 pages; references run onto page 3.
  - 14 references, all checked; author names and NetIDs filled in.
  - I don't know whether it has been submitted on Canvas. Ask.
- **Code:** the whole pipeline is in `src/tbsearch/`, installed editable into `.venv` (Python 3.12).
  - Order: `crawl → build → fixlink → index → evaluate`, then `search`, `run` or `serve`.
  - Run with `.venv/Scripts/python -m tbsearch <cmd>`. In Git Bash, set `PYTHONIOENCODING=utf-8`.
- **Tests:** 19 pass (`.venv/Scripts/python -m pytest`), including an end-to-end test on a synthetic crawl that
  covers tuning and LambdaMART.
- **Live smoke test:** a pandas sample crawled without a token; local only, git-ignored.
  - Data: the newest 2,000 issues and PRs, 3,000 comments and 445 merged PRs.
  - 258 issues, 13 with tracebacks (all parsed; 12 with library frames).
  - `fixlink`: 270 issues linked to PRs (56 released, all `3.1.0rc0`; 213 unreleased; 1 unknown). The treeless clone
    is 20 MB.
  - `indexes/default` was built with `intfloat/e5-small-v2`.
  - `search`, `run` and `serve` all verified.
  - **0 usable duplicate pairs:** all 5 maintainer "Duplicate of" marks were on PRs. So there are **no real
    evaluation numbers yet**.
- **Bugs found on real data and fixed:**
  - GitHub returns HTTP 422 for page numbers past 1,000 results, so the crawler now uses cursor pagination via the
    `Link` header.
  - `<...>/venv/.../site-packages` paths were being misread as user code.
  - On Windows, relative executable paths failed in `tbsearch run`.

## Nov 11 update
- `tbsearch serve` is now a FastAPI app (`web.py`) with one hand-written page (`static/index.html`); Gradio is gone
  from the dependencies. 22 tests pass (`tests/test_web.py` is new).
- Nothing else moved: there is still no `.env` token, no full crawl, 0 duplicate pairs and no evaluation numbers.
  Steps 3–8 below are all still open, and M3 is due Nov 14.
- For the demo, re-pick the example tracebacks after the full crawl. On the pandas sample no result shares a library
  frame with the query, so the page cannot yet show its strongest evidence.

## Next steps (in order)
1. **Submit the proposal PDF tonight** if it hasn't been submitted.
   - It now uses the official ACL 2023 files (`acl2023.sty` and the 2023 `acl_natbib.bst`, from the user's
     `Downloads/acl2023.zip`).
   - It is written as a plan that matches the code, and every claim was checked against a source.
   - The Acknowledgements section was removed at the user's request (Oct 17). The proposal no longer mentions AI use.
     CLAUDE.md still says the report should acknowledge AI help; revisit before the final report.
2. **Commit through GitHub Desktop.** Nothing has been committed since `0c4b215`. Grading counts commits per person,
   so give each teammate modules to own from here on.
   - Optional: rename the GitHub repo, which is still `LitSearch-CitationPPR`.
3. **GitHub token:** each teammate creates a fine-grained, read-only public-repo token and puts it in `.env` as
   `GITHUB_TOKEN=` (git-ignored). Without one the limit is 60 requests per hour.
4. **Full crawl:** `tbsearch crawl`, or split repos between teammates with `--repo owner/repo`.
   - Resumable. Roughly an hour per big repo on one token.
   - Before deleting the smoke-test sample: `data/raw/pandas-dev__pandas` was crawled `--newest-first`. A full
     ascending crawl keeps separate state; duplicate rows are deduplicated in `build`.
5. `tbsearch build` → check `data/processed/stats.json` for duplicate-pair counts and drop reasons. That's milestone
   M1, due Oct 25.
6. `tbsearch fixlink` (`--duplicates-only` is faster), then `tbsearch index`: dense with `e5-large-v2` on HPRC,
   `--no-dense` or `e5-small-v2` on a laptop.
7. `tbsearch evaluate --ltr --name main`, optionally `--github` for the GitHub-search baseline.
   - Results go to `runs/main/report.md`. That's M2 (Nov 4) and M3 (Nov 14).
8. **Prepare the demo:**
   - pick a few real crashes that our corpus contains;
   - `tbsearch run script.py` for the crash-catching moment;
   - `tbsearch serve` for the web page;
   - a small timed user study with about 5 classmates.

## Open questions and risks
- **Test-set size is unknown until the full crawl.** The Oct 17 GitHub search found about 517 issues with a
  traceback that mention "duplicate of" across pandas, numpy, scikit-learn and transformers. That's an upper bound.
- **Cross-repo duplicates** (original in another repo) are kept only if both repos were crawled.
- **Fixed-in limits:** backports can ship earlier than the main-line tag; "unreleased" fixes show no version.
- **BigCode `the-stack-github-issues` fallback** is mentioned in the proposal but not implemented (gated dataset).
