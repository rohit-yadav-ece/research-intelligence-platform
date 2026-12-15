"""Check the hand-labelled queries against the REAL parsed text, before you trust any metric.

  python scripts/audit_queries.py          (one line per query: how many chunks count as relevant)
  python scripts/audit_queries.py --show   (also prints the matching passages so you can eyeball them)
"""
import argparse
import sys

import _common  # noqa: F401
from app.db import SessionLocal
from app.services.evaluation import load_queries, relevant_chunk_ids
from app.services.indexer import SearchError
from app.services.search import SearchEngine


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="eval/queries.jsonl")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--max-show", type=int, default=2)
    ap.add_argument("--loose", type=int, default=25, help="warn when more chunks than this match")
    args = ap.parse_args()
    try:
        engine = SearchEngine.from_db(SessionLocal)
    except SearchError as e:
        print(f"ERROR: {e}")
        return 1
    by_id = {r.id: r for r in engine.records}
    cache: dict = {}
    bad = 0
    for q in load_queries(args.queries):
        docs, rel = relevant_chunk_ids(engine, q, cache)
        flag = ""
        if not docs:
            flag, bad = "  <-- PAPER NOT IN INDEX", bad + 1
        elif not rel:
            flag, bad = "  <-- NO CHUNK MATCHES THE EVIDENCE (fix the phrase)", bad + 1
        elif len(rel) > args.loose:
            flag = "  <-- very loose (many chunks match)"
        print(f"{q['id']}  relevant chunks: {len(rel):>3}  | {q['query']}{flag}")
        if args.show and rel:
            for cid in sorted(rel)[:args.max_show]:
                r = by_id[cid]
                print(f"      p.{r.page_start} [{r.section}] {' '.join(r.text.split())[:240]}")
    print(f"\n{bad} queries need fixing before you run the evaluation." if bad else "\nAll queries have at least one relevant chunk.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
