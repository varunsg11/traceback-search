# When Text Fails, Follow the Citations

**Personalized PageRank reranking for scientific literature search**
CSCE 670 (Information Storage & Retrieval, Texas A&M, Fall 2026) research project.

Team: [Member 1 Name] ([netid1]), [Member 2 Name] ([netid2]), [Member 3 Name] ([netid3]), [Member 4 Name] ([netid4])

## Research question
Every paper in [LitSearch](https://github.com/princeton-nlp/LitSearch) (597 questions, 64,183 ACL Anthology + ICLR papers)
comes with its outgoing citations, but the benchmark's retrievers score papers by text alone. We test whether a
training-free, LLM-free graph score (personalized PageRank seeded by a text retriever's top-k results) recovers target
papers that text retrieval misses. We also map which queries it helps and which it hurts: queries whose targets sit
next to already-retrieved papers versus queries where the walk drifts toward generic, highly cited papers.

The full proposal is in [`proposal/proposal.pdf`](proposal/proposal.pdf).

## Planned pipeline
1. **First stage:** BM25 (Pyserini) and E5-large-v2 over titles and abstracts. GritLM-7B on a TAMU HPRC GPU.
2. **Citation graph:** directed edges from `corpus_clean.citations`, keeping only edges inside the corpus.
   Two variants: cited-only and undirected.
3. **Personalized PageRank:** `r = β·M·r + (1−β)·s`, where `s` is the normalized top-k text scores and dead ends teleport to `s`.
   Solved by power iteration with sparse matrices.
4. **Fusion:** `α·norm(text) + (1−α)·norm(r)`, with reciprocal rank fusion as a parameter-free alternative.
5. **Controls:** text-only, a global PageRank prior, one-hop expansion without an LLM, and the bge-reranker cross-encoder.
6. **Evaluation:**
   - Metrics: Recall@5 (specific questions), Recall@20 (broad questions), nDCG@10 and MRR, with a paired Wilcoxon test against text-only.
   - Breakdowns: question source, specificity, first-stage strength, graph distance to the gold paper, and the gold paper's citation count.

## Layout
```
proposal/   ACL-format proposal (LaTeX source, references.bib, compiled PDF)
notes/      research notes: idea shortlist, related work, why we picked this topic
src/        code (retrieval, graph, PPR, evaluation) -- in progress
data/       LitSearch downloads, indexes, run files (git-ignored)
```

## Setup
```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # Windows
# .venv/bin/python -m pip install -r requirements.txt       # Linux / HPRC
```
The data loads from Hugging Face:
```python
from datasets import load_dataset
queries = load_dataset("princeton-nlp/LitSearch", "query", split="full")
corpus  = load_dataset("princeton-nlp/LitSearch", "corpus_clean", split="full")
```

To build the proposal, run `cd proposal && latexmk -pdf proposal.tex`.

## Status
- [x] Proposal (due Oct 17)
- [ ] M1 (Oct 25): BM25 / E5 baselines reproduce the paper's Recall@5 (50.0 / 56.2 on specific questions) within about 2 points
- [ ] M2 (Nov 4): PPR, fusion and all controls run end to end on the dev split
- [ ] M3 (Nov 14): test-set results, breakdowns, significance tests
- [ ] Presentation (Nov 23 – Dec 2), final report (Dec 5)

## AI use
Per the course policy, every place an AI assistant shaped the code is marked with a comment in that file.
The proposal and research notes were drafted with help from Claude (AI assistant). Every number was checked against the cited papers.
