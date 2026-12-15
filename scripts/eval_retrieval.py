"""Measure BM25 vs dense vs hybrid vs hybrid+rerank on the labelled query set.

  python scripts/eval_retrieval.py
  python scripts/eval_retrieval.py --systems bm25,dense,hybrid     (skip the reranker)
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import _common  # noqa: F401
from app.db import SessionLocal
from app.services.evaluation import SYSTEMS, format_markdown, format_table, load_queries, run_eval
from app.services.indexer import SearchError
from app.services.search import SearchEngine


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="eval/queries.jsonl")
    ap.add_argument("--systems", default=",".join(SYSTEMS))
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--candidates", type=int, default=50)
    ap.add_argument("--rerank-top-n", type=int, default=30)
    ap.add_argument("--out", default="eval/results")
    ap.add_argument("--show-misses", action="store_true", help="list queries where the best system found nothing in the top 10")
    args = ap.parse_args()

    systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    unknown = [s for s in systems if s not in SYSTEMS]
    if unknown:
        print(f"ERROR: unknown systems {unknown}; choose from {list(SYSTEMS)}")
        return 1
    try:
        engine = SearchEngine.from_db(SessionLocal)
        queries = load_queries(args.queries)
        print(f"{len(queries)} queries | index: {engine.meta['embed_model']} | {engine.meta['n_chunks']} chunks")
        result = run_eval(engine, queries, systems, k=args.k, candidates=args.candidates, rerank_top_n=args.rerank_top_n)
    except (SearchError, ValueError) as e:
        print(f"ERROR: {e}")
        return 1

    print()
    print(format_table(result))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    (out_dir / f"retrieval_{stamp}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out_dir / f"retrieval_{stamp}.md").write_text(format_markdown(result), encoding="utf-8")
    print(f"\nsaved: {out_dir / ('retrieval_' + stamp + '.json')}  and .md")

    if args.show_misses:
        best = list(result["systems"])[-1]
        print(f"\nqueries where '{best}' found nothing relevant in the top {args.k}:")
        for row in result["systems"][best]["per_query"]:
            if row["first_relevant_rank"] is None:
                print(f"  {row['id']}: {result['queries'][row['id']]['query']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
