"""Retrieval evaluation: compares BM25, dense, hybrid (RRF) and hybrid + rerank on a hand-written query set.

A chunk counts as RELEVANT for a query when:
  * it comes from one of the query's papers, AND
  * it contains at least one of the query's `evidence` phrases (no evidence listed = any chunk of that paper).
Phrase matching ignores case and punctuation ("in-batch negatives" matches "in batch negatives").
"""
from __future__ import annotations

import json
import re
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from . import metrics as M
from .search import SearchEngine

SYSTEMS = {
    "bm25": dict(mode="bm25", rerank=False),
    "dense": dict(mode="dense", rerank=False),
    "hybrid": dict(mode="hybrid", rerank=False),
    "hybrid_rerank": dict(mode="hybrid", rerank=True),
}


def norm(text: str) -> str:
    return " " + re.sub(r"[^0-9a-z]+", " ", text.lower()).strip() + " "


def load_queries(path) -> list[dict]:
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            q = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path} line {n}: not valid JSON ({e})") from e
        for key in ("id", "query", "papers"):
            if key not in q:
                raise ValueError(f"{path} line {n}: missing '{key}'")
        q.setdefault("evidence", [])
        out.append(q)
    return out


def paper_to_doc_ids(engine: SearchEngine, papers) -> set[int]:
    """'2004.04906' -> the document whose filename contains it."""
    found = set()
    for r in engine.records:
        if any(p in r.filename for p in papers):
            found.add(r.document_id)
    return found


def relevant_chunk_ids(engine: SearchEngine, q: dict, norm_cache: dict) -> tuple[set[int], set[int]]:
    docs = paper_to_doc_ids(engine, q["papers"])
    phrases = [norm(e) for e in q["evidence"]]
    rel = set()
    for r in engine.records:
        if r.document_id not in docs:
            continue
        if not phrases:
            rel.add(r.id)
            continue
        text = norm_cache.get(r.id)
        if text is None:
            text = norm_cache[r.id] = norm(r.text)
        if any(p in text for p in phrases):
            rel.add(r.id)
    return docs, rel


def run_eval(engine: SearchEngine, queries: list[dict], systems=None, k: int = 10, candidates: int = 50,
             rerank_top_n: int = 30, log=print) -> dict:
    systems = systems or list(SYSTEMS)
    norm_cache: dict = {}
    prepared, skipped = [], []
    for q in queries:
        docs, rel = relevant_chunk_ids(engine, q, norm_cache)
        if not docs or not rel:
            skipped.append({"id": q["id"], "reason": "paper not in index" if not docs else "no chunk matches the evidence"})
            continue
        prepared.append((q, docs, rel))
    if skipped:
        log(f"WARNING: {len(skipped)} queries skipped (fix them with scripts/audit_queries.py): "
            + ", ".join(s["id"] for s in skipped))
    if not prepared:
        raise ValueError("No usable queries.")

    results = {}
    for name in systems:
        cfg = SYSTEMS[name]
        kwargs = dict(mode=cfg["mode"], rerank=cfg["rerank"], k=k, candidates=candidates, rerank_top_n=rerank_top_n)
        engine.search(prepared[0][0]["query"], **kwargs)  # warm-up (model loading), not timed
        per_query, lat = [], []
        for q, docs, rel in prepared:
            t0 = time.perf_counter()
            hits = engine.search(q["query"], **kwargs)
            lat.append((time.perf_counter() - t0) * 1000.0)
            rels = [1 if h.chunk_id in rel else 0 for h in hits]
            doc_rels = [1 if h.document_id in docs else 0 for h in hits]
            row = {
                "id": q["id"], "n_relevant": len(rel),
                "hit@5": M.hit_at_k(rels, 5), "hit@10": M.hit_at_k(rels, 10),
                "recall@5": M.recall_at_k(rels, 5, len(rel)), "recall@10": M.recall_at_k(rels, 10, len(rel)),
                "p@5": M.precision_at_k(rels, 5), "p@10": M.precision_at_k(rels, 10),
                "mrr@10": M.reciprocal_rank(rels, 10), "ndcg@10": M.ndcg_at_k(rels, 10, len(rel)),
                "doc_hit@5": M.hit_at_k(doc_rels, 5),
                "first_relevant_rank": M.first_relevant_rank(rels),
                "top_chunk_ids": [h.chunk_id for h in hits],
            }
            if len(docs) > 1:
                row["doc_coverage@10"] = len({h.document_id for h in hits[:10]} & docs) / len(docs)
            per_query.append(row)
            log_dot = "." if row["hit@10"] else "x"
            print(log_dot, end="", flush=True)
        print()

        def mean(key):
            vals = [r[key] for r in per_query if key in r]
            return statistics.fmean(vals) if vals else None

        agg = {key: mean(key) for key in ("hit@5", "hit@10", "recall@5", "recall@10", "p@5", "p@10",
                                           "mrr@10", "ndcg@10", "doc_hit@5", "doc_coverage@10")}
        agg["ci95"] = {key: M.bootstrap_ci([r[key] for r in per_query]) for key in ("hit@5", "mrr@10", "ndcg@10")}
        agg["latency_ms"] = {"p50": M.percentile(lat, 50), "p95": M.percentile(lat, 95), "mean": statistics.fmean(lat)}
        results[name] = {"aggregate": agg, "per_query": per_query}

    return {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_queries_used": len(prepared), "n_queries_skipped": len(skipped), "skipped": skipped,
        "k": k, "candidates": candidates, "rerank_top_n": rerank_top_n,
        "index_meta": engine.meta,
        "rerank_model": engine.cfg.rerank_model if "hybrid_rerank" in systems else None,
        "queries": {q["id"]: {"query": q["query"], "papers": q["papers"], "evidence": q["evidence"],
                              "n_relevant": len(rel)} for q, _, rel in prepared},
        "systems": results,
    }


def _f(x, pct=False):
    return "  -  " if x is None else f"{x:.3f}"


def format_table(result: dict) -> str:
    cols = ["hit@5", "hit@10", "recall@5", "recall@10", "p@5", "p@10", "mrr@10", "ndcg@10", "doc_hit@5"]
    head = f"{'system':<15}" + "".join(f"{c:>10}" for c in cols) + f"{'p50 ms':>9}{'p95 ms':>9}"
    lines = [head, "-" * len(head)]
    for name, res in result["systems"].items():
        a = res["aggregate"]
        lines.append(f"{name:<15}" + "".join(f"{_f(a[c]):>10}" for c in cols)
                     + f"{a['latency_ms']['p50']:>9.1f}{a['latency_ms']['p95']:>9.1f}")
    lines.append("")
    lines.append("95% bootstrap confidence intervals (resampling the queries):")
    for name, res in result["systems"].items():
        ci = res["aggregate"]["ci95"]
        lines.append(f"  {name:<15}" + "   ".join(f"{k} [{lo:.3f}, {hi:.3f}]" for k, (lo, hi) in ci.items()))
    multi = [(n, r["aggregate"]["doc_coverage@10"]) for n, r in result["systems"].items()
             if r["aggregate"]["doc_coverage@10"] is not None]
    if multi:
        lines.append("")
        lines.append("multi-paper queries, share of the needed papers present in the top 10: "
                     + ", ".join(f"{n} {v:.2f}" for n, v in multi))
    return "\n".join(lines)


def format_markdown(result: dict) -> str:
    cols = ["hit@5", "hit@10", "recall@5", "recall@10", "p@5", "p@10", "mrr@10", "ndcg@10", "doc_hit@5"]
    m = result["index_meta"]
    out = [f"# Retrieval evaluation ({result['created_at']})", "",
           f"- queries used: {result['n_queries_used']} (skipped: {result['n_queries_skipped']})",
           f"- chunks in index: {m.get('n_chunks')} from {m.get('n_documents')} papers",
           f"- embedding model: `{m.get('embed_model')}`  | reranker: `{result.get('rerank_model')}`",
           f"- K={result['k']}, candidates per retriever={result['candidates']}, rerank top-n={result['rerank_top_n']}", "",
           "| system | " + " | ".join(cols) + " | p50 ms | p95 ms |",
           "|---|" + "---|" * (len(cols) + 2)]
    for name, res in result["systems"].items():
        a = res["aggregate"]
        out.append(f"| {name} | " + " | ".join(_f(a[c]) for c in cols)
                   + f" | {a['latency_ms']['p50']:.1f} | {a['latency_ms']['p95']:.1f} |")
    out += ["", "```", format_table(result).split("\n\n", 1)[1] if "\n\n" in format_table(result) else "", "```"]
    return "\n".join(out) + "\n"
