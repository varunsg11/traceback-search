# CLAUDE.md

This is a CSCE 670 (Information Storage & Retrieval, Texas A&M, Fall 2026) **research project**.
**Research question:** Personalized PageRank (PPR) over the citation graph, seeded by a text retriever's top-k results.
Can it recover target papers that text retrieval misses on the LitSearch benchmark, and for which queries does it help or hurt?

- `proposal/`: the ACL-format proposal (LaTeX, `references.bib`, compiled PDF). Reuse this setup for the final report.
- `notes/research.md`: why this topic was picked, the other ideas we considered, numbers checked against the paper, and related work.
- `src/`: code (empty so far). `data/`, `indexes/` and `runs/` are git-ignored.

## Status and next step
- **Oct 17:** proposal written. The author block has `[Member N Name]` / `[netidN]` placeholders until the team roster is final,
  in both `proposal/proposal.tex` and `README.md`.
- **Next:** M1, reproducing the baselines (see Milestones). Update this section as phases finish.

## Course context
- **Instructor:** Yu Zhang (TAMU). He works on text mining and language models for scientific literature, and he is the last author of the
  DCI agentic-search paper (arXiv 2605.05242, NeurIPS'26). He knows scientific-IR work well, so be precise about prior work.
- **Course website:** https://yuzhang-teaching.github.io/CSCE670-F26.html
- **Lecture slides:** `../ISR-670/Docs/Week*.pdf`. Read them with pypdf or the Read tool. Don't copy them into this repo, since they're the instructor's material.
- **Grading:** the project is 20% of the course: proposal 2%, presentation 9%, report 9%.
  Individual contribution is judged through peer feedback and **commits to this repo**, so teammates should commit their own work.
- **Research-project rules** (Week 5, pp. 66–67):
  - Build on a recent top-venue paper with code. Ours is LitSearch, EMNLP 2024.
  - Contribute **one clean insight**.
  - We **don't need to show an improvement**, but we must report key findings.
  - Keep the code on GitHub with a detailed README. The repo is private and shared with the TA and the instructor.
- **Presentation:** Nov 23, Nov 30, Dec 1 or Dec 2, on Zoom, 8–10 min, any slide template.
- **Final report:** due **Dec 5**, 6–8 pages excluding references, ACL format.
  Example of the expected form: https://aclanthology.org/2024.findings-acl.11.pdf

## Milestones and course dates
| Date | What |
|---|---|
| Oct 25 | **M1:** BM25 and E5 reproduce the paper's Recall@5 within about 2 points; citation graph and its statistics built |
| Oct 28 / Nov 2 | Quiz 3 / HW3 due |
| Nov 4 | **M2:** PPR, fusion and all control methods run end to end on the dev split |
| Nov 14 | **M3:** test-set results, breakdowns, significance tests, figures |
| Nov 18 / Nov 23 | Quiz 4 / HW4 due |
| Nov 23 – Dec 2 | Presentation |
| Dec 5 | Final report |

## Framing: what we claim and what we must not claim
- LitSearch **does** use citations once, in its "one-hop" method:
  - Take the top m=50 retrieved papers and interleave each one with the papers it cites (cited direction only).
  - Skip duplicates and cap the list at 200, then GPT-4o reranks it.
  - **Never** write that LitSearch or prior work ignores citations.
- The gap we fill:
  - an **LLM-free, training-free structural score** (PPR) instead of one-hop expansion plus GPT-4o;
  - an analysis of **when** the graph helps, broken down by first-stage strength, graph distance and popularity.
  - The LitSearch authors only guess why one-hop hurts with GritLM.
- Hypothesis:
  - PPR helps when the first stage has already found papers adjacent to the target, e.g. the citing paper for inline-citation questions.
  - It hurts when the walk drifts to generic, highly cited papers.
- How we differ from related work:
  - Kurland & Lee (SIGIR'05) and GAR (MacAvaney et al., CIKM'22) use *similarity* graphs; we use author-made citations.
  - SPECTER and SciNCL use citations at *training* time; we use them at *query* time.
  - SemRank (Findings of EMNLP'25) uses LLM concept indexes and no graph.
- As of Oct 17 we found no published work that runs PPR or other citation-graph propagation on LitSearch. Re-check before the report.

## Data (Hugging Face `princeton-nlp/LitSearch`)
- `query`: 597 rows.
  - Fields: `query_set`, `query`, `specificity`, `quality`, `corpusids` (gold papers).
  - `query_set` values: `inline_acl`, `inline_nonacl`, `manual_acl`, `manual_iclr`.
  - Breakdown: 351 inline-citation and 246 author-written; 155 broad and 442 specific.
  - Check the label direction in the data: specificity 1 is believed to mean specific (at most 5 fitting papers), 0 broad (at most 20).
- `corpus_clean`: 64,183 rows (59,383 ACL Anthology + 4,807 ICLR, from S2ORC 2024-03-26).
  - Fields: `corpusid`, `title`, `abstract`, `citations` (**outgoing** corpus IDs, i.e. paper → cited paper), `full_paper`.
- Retrieval uses **title + abstract** only, which is the paper's default setting.
- Keep only citation edges whose target is inside the corpus. Report how many edges get dropped.
- Open files with `encoding='utf-8'`. Large downloads, indexes and run files go under `data/`, `indexes/` or `runs/` and are never committed.

## Reference numbers from LitSearch (Table 3)
Average Recall@5 on specific questions:

| Method | Recall@5 |
|---|---|
| BM25 | 50.0 |
| E5-large-v2 | 56.2 |
| Instructor-XL | 52.3 |
| GritLM-7B | 74.8 |
| GPT-4o rerank, over BM25 | 68.0 |
| GPT-4o one-hop, over BM25 | 68.6 |
| GPT-4o rerank, over GritLM | 79.2 |
| GPT-4o one-hop, over GritLM | 77.0 |

Average Recall@20 on broad questions: BM25 39.9, E5 55.4, GritLM 70.8.
The full table and the search-engine comparison are in `notes/research.md`. Quote these numbers exactly in the writing.

## Method conventions
- **First stage:**
  - BM25 via Pyserini, or `bm25s` as a pure-Python fallback.
  - E5-large-v2, with the `query: ` / `passage: ` prefixes.
  - GritLM-7B on an HPRC GPU.
  - Match the LitSearch repo's settings when reproducing (its BM25 parameters and its instruction prompts).
- **PPR, Week 3 topic-sensitive form:** `r = β·M·r + (1−β)·s`.
  - `s` is the normalized top-k text scores.
  - Dead ends teleport back to `s`.
  - β is the **link-follow** probability.
  - Grid: k ∈ {10, 50, 100}, β ∈ {0.5, 0.7, 0.85}.
  - Run on two graph variants: cited-only and undirected.
- **Fusion:** `α·norm(text) + (1−α)·norm(r)`, plus RRF as a parameter-free alternative.
- **Controls:**
  - text only;
  - text + global PageRank prior, which tests popularity;
  - one-hop expansion without an LLM;
  - bge-reranker cross-encoder on the top 100, alone and combined with PPR.
- **Splits:** a 20% dev split, stratified by `query_set`, with a fixed random seed saved in the repo. Tune only on dev and report the other 80% (about 478 questions).
  Also report on all 597 queries for comparison with the paper.
- **Metrics:** Recall@5 (specific), Recall@20 (broad), nDCG@10 and MRR, plus a paired Wilcoxon signed-rank test against text-only on per-query scores.
- **Breakdowns** (the core of the insight):
  - `query_set`;
  - specificity;
  - first-stage retriever;
  - hop distance from the top-k set to the gold paper (0, 1, 2+, unreachable);
  - the gold paper's in-corpus citation count.
- **No paid APIs.** Only open models, run on TAMU HPRC or a laptop.
- Every number in the report has to come from a script in `src/` that the README documents.

## Known pitfalls
- **Seed mass dominates PPR.** In ISR-670 HW2 the seed node got 0.150 and the next artist 0.00076. With top-k seeding, the seeds get
  their own teleport mass back, so raw PPR mostly re-encodes the text ranking. Normalize before fusing, and check whether
  non-seed papers actually move up. Also look at the propagated part `r − (1−β)·s` on its own.
- **networkx naming.** `nx.pagerank(G, alpha=…)`: `alpha` is the link-follow probability, which is β in the slides.
  `personalization=` takes the seed distribution.
- **Edge direction.** One-hop follows *cited* edges. Inline-citation targets are reached *from* the citing paper,
  so in the cited-only graph the walk must go paper → cited paper.
- **Multiple gold papers.** `corpusids` is a list, so some questions have more than one gold paper. Recall@k counts each gold paper (follow the LitSearch eval script).

## Code we can reuse from ISR-670 (our own HW solutions)
- `../ISR-670/HW2/<UIN>_hw2.ipynb`:
  - `bm25_scores()` / `bm25_idf()`: hand-written BM25 with k1=1.2, b=0.75. Useful for small checks; use Pyserini or bm25s at corpus scale.
  - Global and personalized PageRank with networkx.
  - The HITS cells.
- `../ISR-670/HW1/<UIN>_hw1.ipynb` `tokenize()`: specific to lyrics (drops `[...]` headers and digit-only tokens). **Don't** use it for scientific text.

## Environment
- Windows 11. Two shells are available: Git Bash (POSIX) and PowerShell 5.1.
  `gh` is **not** installed, so publish and push through GitHub Desktop.
- Make a project-local `.venv` and install packages **only** into it: `.venv/Scripts/python.exe -m pip install <pkg>`.
  Never use the global Python.
- The default Python is 3.14, but Pyserini (which needs Java 21) and faiss-cpu may not have 3.14 wheels.
  If an install fails, create the venv from Python 3.12 instead (`C:\Users\Varun\AppData\Local\Programs\Python\Python312\python.exe`).
  Use `bm25s` if Java is a hassle.
- **HPRC:** Grace (A100) or ACES (H100) through Slurm. Put the venv or conda env and the HF cache in `$SCRATCH`, not `$HOME`.
- **LaTeX:** MiKTeX is installed (`C:\Users\Varun\AppData\Local\Programs\MiKTeX\miktex\bin\x64`).
  Build with `cd proposal && latexmk -pdf proposal.tex`.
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
- Report failures and negative results next to the wins. A flat average with a clear map of where the method helps and hurts counts as a finding.
- When a deliverable states a format (ACL template, page limits, required questions), follow it exactly. Don't present it as optional.

## Explaining concepts
When asked to explain an IR concept, give an ELI5 version first and then a grad-level version (math and intuition).
