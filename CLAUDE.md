# CLAUDE.md

CSCE 670 (Information Storage & Retrieval, Texas A&M, Fall 2026) research project:
**personalized PageRank over the citation graph to rerank scientific literature search results on LitSearch.**
The proposal is in `proposal/`. Background and the reasons for picking this topic are in `notes/research.md`.

## Key dates
- Quiz 3: Oct 28. HW3: Nov 2. Quiz 4: Nov 18. HW4: Nov 23.
- Milestones:
  - M1 (Oct 25): baselines reproduced.
  - M2 (Nov 4): all methods run end to end.
  - M3 (Nov 14): all analyses done.
- Presentations: Nov 23, Nov 30, Dec 1, Dec 2 on Zoom, 8–10 min.
- Final report: **Dec 5**, 6–8 pages excluding references, ACL format (reuse the setup in `proposal/`).

## Data
- Hugging Face `princeton-nlp/LitSearch`:
  - `query`: 597 rows, with fields `query_set`, `query`, `specificity`, `quality`, `corpusids`.
  - `corpus_clean`: 64,183 rows, with fields `corpusid`, `title`, `abstract`, `citations`, `full_paper`.
- Retrieval uses title + abstract, as in the paper's default setting.
- Store downloads, indexes and runs under `data/`, `indexes/` or `runs/`. They are git-ignored, and nothing large gets committed.
- Open files with `encoding='utf-8'`.

## Method conventions
- Use the formulas exactly as the course slides give them. The slides are at `../ISR-670/Docs/Week*.pdf`; reference them there and don't copy them into this repo, since they're the instructor's material.
- PageRank follows the Week 3 topic-sensitive form `r = β·M·r + (1−β)·s`.
- Metrics follow the paper: Recall@5 for specific questions, Recall@20 for broad ones, plus nDCG@10 and MRR. Significance uses a paired Wilcoxon test (Week 4).
- Use only open models, run on TAMU HPRC or locally. **No paid APIs.**
- Every result must be reproducible from a script in `src/`, and the README lists the commands.

## Environment
- Use a project-local `.venv` and install packages **only** into it: `.venv/Scripts/python.exe -m pip install <pkg>`. Never use the global Python.
- On HPRC, use a venv or conda env in `$SCRATCH` and submit GPU jobs through Slurm.

## Academic integrity (course policy)
- Outside help is allowed, but every place it shaped the code must be **cited in a code comment**.
  For example: `# Written with help from Claude (AI assistant)` or `# Based on a StackOverflow answer (search: "...")`.
- Don't share code with other teams and don't use other students' code.
- The repo stays private and is shared with the TA and the instructor.

## Writing (proposal, report, slides)
- Write plainly in first person plural ("we"). Use concrete numbers from our actual runs. No marketing language and no filler.
- Quote numbers from the LitSearch paper exactly. The checked values are in `notes/research.md`.
- Report where the method fails as well as where it works. Negative findings count for this project.

## Explaining concepts
When asked to explain an IR concept, give an ELI5 version first and then a grad-level version (math and intuition).
