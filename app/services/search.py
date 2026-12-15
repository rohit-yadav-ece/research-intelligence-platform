"""Hybrid search: BM25 + dense vectors, fused with Reciprocal Rank Fusion, optionally re-scored by a cross-encoder."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from sqlalchemy import select

from ..models_chunks import ParentChunk
from ..search_config import search_settings
from .indexer import ChunkRecord, SearchError, index_text, load_chunk_records, load_index, text_hash
from .ml_models import make_embedder, CrossEncoderReranker

MODES = ("bm25", "dense", "hybrid")

_STOP = set("""a an and are as at be been but by can could did do does for from had has have how i if in into is it its
may might of on or our so than that the their them then there these they this those to was we were what when where which
while who whom why will with would you your also such not no than""".split())

try:  # optional: stemming makes "retrieve / retrieval / retrieving" match each other
    import Stemmer as _pystemmer
    _STEMMER = _pystemmer.Stemmer("english")
except Exception:  # pragma: no cover
    _STEMMER = None


def tokenize(text: str) -> list[str]:
    toks = [t for t in re.findall(r"[^\W_]+", text.lower()) if t not in _STOP]
    return _STEMMER.stemWords(toks) if _STEMMER else toks


def rrf_fuse(rank_lists, k_rrf: int = 60):
    """rank_lists: lists of item ids, best first. Returns [(id, rrf_score)] best first (ties: first seen wins)."""
    scores: dict[int, float] = {}
    order: dict[int, int] = {}
    for lst in rank_lists:
        pos = 0
        while pos < len(lst):
            item = lst[pos]
            scores[item] = scores.get(item, 0.0) + 1.0 / (k_rrf + pos + 1)
            order.setdefault(item, len(order))
            pos += 1
    return sorted(scores.items(), key=lambda kv: (-kv[1], order[kv[0]]))


def top_indices(scores: np.ndarray, k: int, mask=None, positive_only: bool = False) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64).copy()
    if mask is not None:
        s[~mask] = -np.inf
    if positive_only:
        s[s <= 0] = -np.inf
    order = np.lexsort((np.arange(len(s)), -s))[:k]  # ties -> lower index first, so results are deterministic
    return order[np.isfinite(s[order])]


@dataclass
class Filters:
    doc_ids: set[int] | None = None
    section_contains: str | None = None
    kinds: set[str] | None = None
    page_min: int | None = None
    page_max: int | None = None


@dataclass
class SearchHit:
    rank: int
    chunk_id: int
    document_id: int
    title: str
    section: str
    page_start: int
    page_end: int
    kind: str
    text: str
    parent_id: int | None
    bboxes: list
    score: float
    scores: dict = field(default_factory=dict)  # bm25 / dense / rrf / rerank details


class SearchEngine:
    def __init__(self, records, embeddings, meta, session_factory=None, embedder=None, reranker=None):
        self.records: list[ChunkRecord] = records
        self.embeddings: np.ndarray = embeddings
        self.meta: dict = meta
        self.session_factory = session_factory
        self._embedder = embedder
        self._reranker = reranker
        self.cfg = search_settings

        with_prefix = bool(meta.get("with_prefix", True))
        self.index_texts = [index_text(r.title, r.section, r.text, with_prefix) for r in records]
        self._doc_ids = np.array([r.document_id for r in records], dtype=np.int64)
        self._kinds = np.array([r.kind for r in records])
        self._p_start = np.array([r.page_start for r in records])
        self._p_end = np.array([r.page_end for r in records])
        self._sections_lower = [r.section.lower() for r in records]

        import bm25s
        self._bm25 = bm25s.BM25()
        self._bm25.index([tokenize(t) or ["_empty_"] for t in self.index_texts], show_progress=False)

    # ------------------------------------------------------------ loading
    @classmethod
    def from_db(cls, session_factory, index_dir=None, embedder=None, reranker=None):
        emb, ids, hashes, meta = load_index(index_dir)
        with session_factory() as session:
            records = load_chunk_records(session)
        with_prefix = bool(meta.get("with_prefix", True))
        current = [text_hash(index_text(r.title, r.section, r.text, with_prefix)) for r in records]
        if [r.id for r in records] != ids.tolist() or current != hashes:
            raise SearchError("The search index is out of date (chunks changed since it was built). "
                              "Rebuild it:  python scripts/build_index.py")
        return cls(records, emb, meta, session_factory, embedder, reranker)

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = make_embedder(self.meta["embed_model"])  # same model that built the index
        return self._embedder

    @property
    def reranker(self):
        if self._reranker is None:
            self._reranker = CrossEncoderReranker(self.cfg.rerank_model)
        return self._reranker

    # ------------------------------------------------------------ helpers
    def _mask(self, f: Filters | None):
        if f is None:
            return None
        mask = np.ones(len(self.records), dtype=bool)
        if f.doc_ids:
            mask &= np.isin(self._doc_ids, list(f.doc_ids))
        if f.kinds:
            mask &= np.isin(self._kinds, list(f.kinds))
        if f.section_contains:
            needle = f.section_contains.lower()
            mask &= np.array([needle in s for s in self._sections_lower])
        if f.page_min is not None:
            mask &= self._p_end >= f.page_min
        if f.page_max is not None:
            mask &= self._p_start <= f.page_max
        return mask

    def _bm25_scores(self, query: str) -> np.ndarray:
        toks = tokenize(query)
        if not toks:
            return np.zeros(len(self.records))
        return np.asarray(self._bm25.get_scores(toks))

    def _dense_scores(self, query: str) -> np.ndarray:
        qv = self.embedder.encode_queries([query])[0]
        return self.embeddings @ qv

    def parent_text(self, parent_id: int | None) -> str | None:
        if parent_id is None or self.session_factory is None:
            return None
        with self.session_factory() as session:
            return session.execute(select(ParentChunk.text).where(ParentChunk.id == parent_id)).scalar_one_or_none()

    # ------------------------------------------------------------ main entry
    def search(self, query: str, mode: str = "hybrid", k: int = 10, rerank: bool = False,
               filters: Filters | None = None, candidates: int | None = None,
               rerank_top_n: int | None = None) -> list[SearchHit]:
        query = (query or "").strip()
        if not query:
            raise SearchError("The query is empty.")
        if mode not in MODES:
            raise SearchError(f"mode must be one of {MODES}")
        cand = max(candidates or self.cfg.candidates, k)
        mask = self._mask(filters)

        detail: dict[int, dict] = {}
        if mode == "bm25":
            s = self._bm25_scores(query)
            ranked = top_indices(s, cand, mask, positive_only=True).tolist()
            for r, i in enumerate(ranked, 1):
                detail[i] = {"bm25": float(s[i]), "bm25_rank": r}
        elif mode == "dense":
            s = self._dense_scores(query)
            ranked = top_indices(s, cand, mask).tolist()
            for r, i in enumerate(ranked, 1):
                detail[i] = {"dense": float(s[i]), "dense_rank": r}
        else:
            sb, sd = self._bm25_scores(query), self._dense_scores(query)
            lb = top_indices(sb, cand, mask, positive_only=True).tolist()
            ld = top_indices(sd, cand, mask).tolist()
            for r, i in enumerate(lb, 1):
                detail.setdefault(i, {}).update(bm25=float(sb[i]), bm25_rank=r)
            for r, i in enumerate(ld, 1):
                detail.setdefault(i, {}).update(dense=float(sd[i]), dense_rank=r)
            fused = rrf_fuse([lb, ld], self.cfg.rrf_k)
            ranked = [i for i, _ in fused]
            for i, sc in fused:
                detail[i]["rrf"] = sc

        final_score = {i: next(v for key, v in detail[i].items() if not key.endswith("_rank")) for i in ranked}
        if mode == "hybrid":
            final_score = {i: detail[i]["rrf"] for i in ranked}

        if rerank and ranked:
            top_n = max(rerank_top_n or self.cfg.rerank_top_n, k)
            pool = ranked[:top_n]
            rs = self.reranker.score(query, [self.records[i].text for i in pool])
            for i, sc in zip(pool, rs):
                detail[i]["rerank"] = sc
            order = sorted(range(len(pool)), key=lambda n: (-rs[n], n))
            ranked = [pool[n] for n in order] + ranked[top_n:]
            final_score.update({i: detail[i]["rerank"] for i in pool})

        hits = []
        for rank, i in enumerate(ranked[:k], 1):
            r = self.records[i]
            hits.append(SearchHit(rank=rank, chunk_id=r.id, document_id=r.document_id, title=r.title,
                                  section=r.section, page_start=r.page_start, page_end=r.page_end, kind=r.kind,
                                  text=r.text, parent_id=r.parent_id, bboxes=r.bboxes,
                                  score=float(final_score[i]), scores=detail[i]))
        return hits
