# Phase 5 - search on real text

Goal: type a question, get the best passages from the 10 papers, each with paper title, page and section.
Everything below is measured by `scripts/eval_retrieval.py`; no number in this file is a result.

## Pipeline in one picture
parsed_blocks -> **chunker** -> chunks (+ parents) -> **embedder** -> vectors on disk
question -> BM25 list + dense list -> **RRF fusion** -> (optional) **cross-encoder rerank** -> top-k passages

## Modules (what / how / interview questions)

### app/services/chunker.py
- Takes paragraph + caption blocks, merges consecutive blocks of the same section until ~180 words
  (about 240 tokens), never more than ~260 words. This also repairs paragraphs the parser cut at column/page breaks.
- Drops junk (lone numbers, table cells, tiny fragments) and counts what it dropped. Skips references, front matter, acknowledgments.
- Tiny leftover at the end of a section is glued to the previous chunk. Captions are their own chunks.
- Parent-child: children (~200 words) are searched; parents (same section, ~650 words) give an LLM more context later.
- Each chunk stores page range, a list of bounding boxes and block ids, so a citation can later open the exact PDF page.
- Only the newest version of a file (same name_key) is chunked.
- Q: Why chunk by words and not tokens? A: cheap and good enough; build_index then reports the REAL token lengths and how many chunks exceed 512.
- Q: Why parent-child? A: small chunks match queries precisely, big chunks give the answer-writer context.
- Q: What does the parser's column splitting do to chunking? A: merging consecutive blocks in a section repairs it; footnotes still leak in (known limit).

### app/services/ml_models.py
- `BgeEmbedder`: bge-small-en-v1.5 on CPU, vectors normalised, queries get the bge instruction prefix, documents do not.
- `CrossEncoderReranker`: ms-marco-MiniLM-L-6-v2 reads (query, passage) together and gives a relevance score.
- `HashingEmbedder`: a fake used only in tests so they run without downloads. Never used for reported numbers.
- Q: Bi-encoder vs cross-encoder? A: bi-encoder embeds query and passage separately (fast, searchable index); cross-encoder reads both together (accurate, too slow for the whole corpus, so it only re-scores the top 30).

### app/services/indexer.py
- Embeds `title | section` + chunk text (can be switched off with `--no-prefix`). Saves vectors as a numpy file, chunk ids, text hashes, meta.json.
- Re-uses old vectors when model, prefix setting and text are unchanged, so rebuilding is fast.
- Search is exact (numpy matrix product), not approximate. With a few thousand vectors it takes well under a millisecond; FAISS/Qdrant would be the production path at millions.
- Q: Why no vector database? A: at this scale exact search is faster to build, has no recall loss and no server to run on an 8 GB laptop.

### app/services/search.py
- BM25 (bm25s, with English stemming and stop words) and dense search each return their top 50.
- **RRF**: score = sum over lists of 1/(60 + rank). Uses ranks, not raw scores, so BM25 and cosine scores never have to be put on one scale.
- Rerank: top 30 fused results re-scored by the cross-encoder, then sorted by that score.
- Metadata filters (paper, section text, kind, page range) are applied before ranking in both retrievers.
- The index remembers chunk ids and text hashes; if chunks changed, search refuses with "rebuild the index" instead of returning wrong passages.
- Q: Why is hybrid better than dense alone? A: dense handles paraphrase, BM25 handles exact names and numbers (e.g. "RAG-Token", "nDCG@10"). The eval shows whether that is true here.
- Q: Why k=60 in RRF? A: the constant from the original paper; it stops the top few ranks dominating. It is a setting, not tuned.

### app/services/metrics.py + evaluation.py
- Hit@K: at least one relevant chunk in the top K. Recall@K: relevant found / all relevant. P@K, MRR@10, nDCG@10 (binary gains).
- DocHit@5: right paper in the top 5. Doc coverage@10: for multi-paper questions, share of the needed papers present.
- Latency per query is wall-clock for the whole call (query embedding, scoring, fusion, rerank). p50/p95 over the queries.
- 95% confidence intervals come from resampling the queries 2000 times.
- Q: How were relevance labels made? A: each query lists the paper(s) and evidence phrases; a chunk is relevant if it is from that paper and contains a phrase.
- Q: What is the weakness of that labelling? A: it can favour keyword matching, and it only marks chunks containing the phrase, so a good passage worded differently counts as a miss. Always say this when quoting numbers.
- Q: Is 43 queries enough? A: not for small gaps. Look at the confidence intervals before claiming one system beats another.

## Commands
```
python scripts/build_index.py
python scripts/search_cli.py "your question" --mode hybrid --rerank -k 5
python scripts/audit_queries.py --show
python scripts/eval_retrieval.py --show-misses
```

## Known limits (honest list)
- Table cells, equations and figure text are weak or missing (Phase 4).
- Footnotes can sit inside chunks.
- The query set was drafted from knowledge of the papers, not from the parsed text; the audit script exists to catch bad labels.
- Reranker input is limited to 512 tokens.
