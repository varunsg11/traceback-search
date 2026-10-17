# Research notes: how we picked the project (Oct 17, 2026)

## What the course asks for (Week 5 slides, pp. 60–76)
- Teams of 3–4. Three options: a **prototype** (search engine or recommender), a **research** project, or a **survey**.
- **Proposal** (2%): due Oct 17, 11:59pm CT. ACL 2023 template, at most 2 pages plus references, all names and NetIDs.
  One teammate submits it on Canvas.
- **Presentation** (9%): Nov 23, Nov 30, Dec 1, Dec 2 on Zoom, 8–10 min per group.
- **Report** (9%): Dec 5. Prototype 3–5 pp, research or survey 6–8 pp, ACL format.
- **Research questions** (p. 66):
  1. The research question.
  2. Why it's interesting.
  3. Prior work and what's still unknown.
  4. A method sketch.
  5. Evaluation.
  6. A timeline with milestones.
- **Research extras** (p. 67):
  - Build on a recent top-venue paper (SIGIR, WWW, KDD, WSDM, RecSys, ACL, EMNLP, NAACL), ideally one with code.
  - Contribute **one clean insight**. We don't need to show an improvement, but we must report key findings.
  - Code on GitHub, public or private and shared with the TA and the instructor, with a detailed README.
- **Suggestions** (p. 70): make clear what we add beyond existing work ("we evaluate what you add, rather than what you use"),
  keep a sharp focus, and use an LLM as a data augmenter or judge if data is thin (slides 71–73).
- **Course themes:**
  - Search: Boolean retrieval, TF-IDF/BM25, PageRank/HITS, evaluation, learning to rank.
  - Recommendation: collaborative filtering, matrix factorization, BPR.
  - Neural: word2vec, DPR, BERT, ColBERT.
  - LLMs: RAG, LLM ranking and recommendation, agentic search.

## Ideas we considered
| | Idea | Type | Upside | Main risk |
|---|---|---|---|---|
| A | Add a BM25 or dense `search` tool to DCI-Agent-Lite (grep-based agentic search) | Research | Builds on the instructor's own paper ([arXiv 2605.05242](https://arxiv.org/abs/2605.05242), NeurIPS'26), which is the example repo on the research slide. Its RQ3 shows low recall (28.0 vs 56.7) but better localization (48.4 vs 21.7). The paper has no hybrid tool, no open-model backbone and no vocabulary-mismatch analysis. | Heavy infrastructure. Small open models on HPRC may score near zero on long bash-agent runs (Search-R1 + BM25 gets 3.86% on BrowseComp-Plus), and we have no API budget. |
| **B** | **Citation-graph personalized PageRank reranking on LitSearch** | **Research** | No GPU or API needed for the core method. Ties to Weeks 2, 3, 4, 8 and 9. The citation graph ships with the data. Matches the instructor's interest in scientific text plus graph signals. | Average gains may be small. That's acceptable, because findings are what's required. |
| C | Aggie course finder: semantic search, collaborative filtering and prerequisite PageRank over the TAMU catalog and anex.us grades | Prototype | Strong live demo; 3–5 pp report. Existing tools ([AggieSB+](https://chromewebstore.google.com/detail/glckdcnecomhlmlegmjdceblibmaljpm), [AgRate](https://chromewebstore.google.com/detail/bckpmobgaebkjnfpmbfocaliamlofcce), anex.us) only show grades and ratings. | Crawling and UI work; less research credit |
| D | Survey: LLMs as evaluators for search and recommendation | Survey | Lowest risk | Lowest ceiling, and a crowded topic ([2412.05579](https://arxiv.org/abs/2412.05579), [2503.19092](https://arxiv.org/abs/2503.19092)) |

Ideas we dropped:
- **Lyric "vibe" search:** too close to the HW domain, and [AIMS](https://www.aimsapi.com/blog/lyrics-search-by-aims-find-music-by-lyrical-topics-sentiment) already does it.
- **Advisor finder:** ApexApply and a recent preprint already do it.
- **Survey of agentic search:** at least four surveys from 2025 already exist (2508.05668, 2510.16724, 2509.06733, 2508.12752).
- **Search-R1 retraining:** needs several A100s.

**Picked B.** The team has HPRC access but wants no paid APIs, and B is the best risk-to-reward research option under that constraint.

## LitSearch facts (checked against the paper, arXiv 2407.18940 / EMNLP 2024)
- **Questions:** 597 in total.
  - 351 are inline-citation questions, rewritten by GPT-4 from citation sentences.
  - 246 are written by the papers' own authors.
  - 155 are broad (at most 20 fitting papers) and 442 specific (at most 5).
- **Corpus:** 64,183 papers from S2ORC (2024-03-26): 59,383 from the ACL Anthology and 4,807 from ICLR.
- **Hugging Face `princeton-nlp/LitSearch` configs:**
  - `query`: `query_set`, `query`, `specificity`, `quality`, `corpusids`.
    The `query_set` values are `inline_acl`, `inline_nonacl`, `manual_acl` and `manual_iclr`.
  - `corpus_clean`: `corpusid`, `title`, `abstract`, **`citations`** (outgoing citation IDs), `full_paper`.
  - `corpus_s2orc`.
- **Average Recall@5 on specific questions** (Table 3):

  | Method | Recall@5 |
  |---|---|
  | BM25 | 50.0 |
  | GTR-T5-large | 39.6 |
  | Instructor-XL | 52.3 |
  | E5-large-v2 | 56.2 |
  | GritLM-7B | 74.8 |
  | GPT-4o rerank over BM25 | 68.0 |
  | GPT-4o one-hop over BM25 | 68.6 |
  | GPT-4o rerank over GritLM | 79.2 |
  | GPT-4o one-hop over GritLM | 77.0 |

- **One-hop method:**
  - Take the top m=50 seed papers.
  - Interleave each seed with the papers it cites (cited direction only), skip duplicates and cap the list at n=200.
  - GPT-4o reranks the list listwise.
  - On ACL-sourced specific questions with BM25, one-hop gets 71.2 vs 59.8 for plain reranking.
  - With GritLM, one-hop is worse than plain reranking. The authors guess the targets are already in the top results.
- **Search engines** (Table 7, R@5 on 80 specific questions, inline / author-written):

  | Engine | Inline | Author-written |
  |---|---|---|
  | Google Search | 23.1 | 62.5 |
  | Google Scholar | 20.5 | 17.5 |
  | Elicit | 23.1 | 17.5 |

  Overall they trail the best dense retriever by up to 32 points.
- **What the paper doesn't cover:** no PageRank and no graph-based scoring anywhere. Citations are used only for one-hop candidate expansion.

## Related work to position against
- **Structural reranking on similarity graphs:**
  - Kurland & Lee, SIGIR 2005: PageRank without hyperlinks.
  - MacAvaney et al., CIKM 2022: GAR, adaptive reranking with a corpus graph ([2208.08942](https://arxiv.org/abs/2208.08942)).
- **Citations used at training time:** SPECTER (ACL 2020) and SciNCL (EMNLP 2022).
- **Citation recommendation:** Färber & Jatowt, IJDL 2020 (survey).
- **Scientific paper retrieval with LLMs:** SemRank, Zhang et al., Findings of EMNLP 2025 ([2505.21815](https://arxiv.org/abs/2505.21815)). It uses concept indexes, not citations.
- An extended web search (Oct 17) found no work that evaluates citation-graph propagation or PPR on LitSearch.

## Open questions to settle in week 1
- Share of gold papers that have at least one in-corpus citing paper, and their in-degree and out-degree. This decides how much the graph *can* help.
- Whether `quality` should filter questions, as in the paper's setup. Check the LitSearch repo's eval script.
- GritLM-7B encoding time for 64K abstracts on a Grace A100. E5-large-v2 is the fallback.
