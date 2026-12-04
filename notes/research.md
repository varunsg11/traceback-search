# Research notes: how we picked the project (Oct 17, 2026)

## What the course asks for (Week 5 slides, pp. 60–70)
- Teams of 3–4. Three options: a **prototype** (search engine or recommender), a **research** project, or a **survey**.
  The topic is our choice as long as it fits the course themes.
- **Proposal** (2%): due Oct 17, 11:59pm CT. ACL 2023 template, at most 2 pages plus references, all names and NetIDs.
  One teammate submits it on Canvas.
- **Presentation** (9%): Nov 23, Nov 30, Dec 1, Dec 2 on Zoom, 8–10 min per group.
- **Report** (9%): Dec 5. Prototype 3–5 pp, research or survey 6–8 pp, ACL format.
- **Prototype proposal questions** (p. 64):
  1. What exactly does the tool do?
  2. Why do we need it, and who would use it and benefit from it?
  3. Does it already exist? If so, how is ours different, would people care, how hard is it to build, and what's the challenge?
  4. How will we build it (data and core algorithm)?
  5. What existing resources can we use?
  6. How will we demonstrate that it's useful?
  7. A timeline with milestones.
- **Prototype requirements** (p. 65):
  - Non-trivial data: an API, a downloaded collection or a crawler. Writing 3 queries and 10 sentences doesn't count.
  - A 3–4 minute live demo in the final presentation.
- **Suggestions** (p. 70):
  - Make clear what we add beyond existing work ("we evaluate what you add, rather than what you use").
  - Keep a sharp focus.
  - Use an LLM as a data augmenter if data is thin.
- **Slide topics so far** (Weeks 1–9):
  - Boolean retrieval, wildcard queries (B-tree, permuterm), stemming, spelling correction (extra material);
  - BM25, Rocchio, PageRank/HITS, evaluation (incl. MRR);
  - learning to rank (incl. LambdaMART);
  - recommenders;
  - embeddings (incl. fastText), bi-encoders vs cross-encoders.

## How we got here
- **First topic:** a research project on citation-graph personalized PageRank over LitSearch (EMNLP 2024).
  That proposal and its notes are in git commit `fb35fcb`.
- **Why we moved:** we wanted a niche topic with a real use case that we could demo live.
- **What we compared** (Oct 17): five research ideas, then about 19 prototype ideas, checking for existing tools for each.

| Idea | Why it was dropped or kept |
|---|---|
| Hubness of dense retrievers on LitSearch (research) | New, but not a prototype; no demo |
| Equation search for ML papers | Math-only engines exist (MathWebSearch, Tangent, zbMATH) |
| Tip-of-the-tongue paper finder | Ai2 Paper Finder has a known-paper mode |
| OCR-tolerant search over historical Texas newspapers | Most original, but heaviest data work |
| Recall matcher for purchase histories | Strong, but less IR depth |
| Fake-review checker (Fakespot shut down July 2025) | Labels only from Yelp's filter; Amazon has none |
| Look-through news for fund holdings | N-PORT holdings lag about 60 days; noisy evaluation |
| Theme search for stocks | AlphaSense and Valyu cover it (paid); noisy evaluation |
| **Traceback search over GitHub issues** | **Picked:** every developer has the problem, labels come free from duplicate marks, and the demo is a single paste |

- **Ideas we found already done:**
  - embedding-instruction sensitivity (arXiv 2605.22544, 2610.10508);
  - conference program recommenders (Scholar Inbox);
  - Hugging Face dataset search (librarian-bots Spaces);
  - hallucinated-citation checkers (GPTZero, CiteTracer, RefChecker);
  - daycare inspection search;
  - ghost-job detectors;
  - Kubernetes explainers (k8sgpt).
- **A narrower option we kept in reserve:** restrict to the GPU/ML stack (PyTorch, CUDA, vLLM, flash-attention) and add
  environment-aware ranking that uses the `collect_env` output.
  - vLLM's bug template has a "Your current environment" section for it.
  - cuda-doctor checks a local setup but doesn't search issues.

## Related work (checked Oct 17)
- **Duplicate bug-report retrieval inside one tracker:**
  - Runeson, Alexandersson & Nyholm, ICSE 2007 (NLP);
  - Sun, Lo, Khoo & Jiang, ASE 2011 (BM25F-based).
- **Crash and stack-trace similarity inside one product:**
  - ReBucket: Dang, Wu, Zhang, Zhang & Nobel, ICSE 2012. Windows Error Reporting, five Microsoft products, average F-measure about 0.88.
  - TraceSim: Vasiliev et al., arXiv 2009.12590. TF-IDF + Levenshtein + ML, JetBrains crash reports.
  - S3M: Khvorov et al., arXiv 2103.10526. Siamese biLSTM.
  - GPTrace: Herter et al., arXiv 2512.01609, to appear at ICSE'26. LLM embeddings for deduplicating fuzzing crashes.
  - Not to be confused with a second "TraceSim" (Rodrigues et al., an alignment method in a journal); check before citing.
- **Stack-trace search over Q&A:** StacerBot (Md Abdullah Al Alamin, arXiv 2209.14422). It searches Stack Overflow with a
  full trace, takes up to 50 s per query on a 300 GB RAM server, and says ordinary search engines are "not very helpful"
  for this.
- **Tools seen in search but not checked in detail:**
  - `fixedin`: an npm CLI that maps an error to an upstream issue and the release that fixes it, with keyword matching;
  - Sentry, which groups only your own app's crashes.
- **IR building blocks:**
  - BM25 (Robertson & Zaragoza 2009) and bm25s (Lù 2024, arXiv 2407.03618);
  - E5 (arXiv 2212.03533);
  - RRF (Cormack et al., SIGIR 2009);
  - LambdaMART (Burges, MSR-TR-2010-82);
  - Needleman–Wunsch alignment (1970).

## Facts checked
- **GitHub duplicate marking:** a comment "Duplicate of #N" by someone with write access creates a timeline entry
  "marked this as a duplicate of #N". It can be undone, which adds an "unmarked" event.
- **BigCode `the-stack-github-issues`:**
  - About 31M rows; gated on Hugging Face.
  - Each row concatenates a conversation and masks comment authors.
  - Released Dec 2022 with SantaCoder.

## Week-1 questions, answered (full crawl of pandas, NumPy, scikit-learn, Transformers)
- **Share of issues with a parseable traceback:** 12.0% (scikit-learn) to 17.3% (NumPy), 14.5% overall
  (10,899 of 75,050). We crawled 4 of the 58 repositories in `configs/repos.txt`.
- **Duplicate labels:** we read maintainers' "Duplicate of #N" comments (and unhedged "closing as duplicate of #N"
  comments) instead of timeline events. Releases come from local treeless clones (`git rev-list` per tag), not from
  the compare API, so they cost no API calls.
- **Test-set size:** 121 usable pairs (47 strict + 74 closing). Most marks are dropped because the duplicate has no
  traceback (911).
- **Cross-repo duplicates:** none among the 121 pairs, so cross-project retrieval is built but not evaluated.
