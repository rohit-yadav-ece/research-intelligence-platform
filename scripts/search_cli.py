"""Search the papers from the terminal.

  python scripts/search_cli.py "why do models ignore the middle of long contexts"
  python scripts/search_cli.py "in-batch negatives" --mode bm25 -k 5
  python scripts/search_cli.py "late interaction" --rerank --doc 2 --parent
"""
import argparse
import json
import sys
import textwrap

import _common  # noqa: F401
from app.db import SessionLocal
from app.services.indexer import SearchError
from app.services.search import Filters, SearchEngine


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    ap.add_argument("--rerank", action="store_true", help="re-score the top results with the cross-encoder")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--doc", type=int, action="append", help="only this document id (repeatable)")
    ap.add_argument("--section", help="only sections whose name contains this text")
    ap.add_argument("--kind", choices=["paragraph", "caption"], action="append")
    ap.add_argument("--page-min", type=int)
    ap.add_argument("--page-max", type=int)
    ap.add_argument("--parent", action="store_true", help="also print the bigger parent passage")
    ap.add_argument("--chars", type=int, default=420, help="how much of each passage to print")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    try:
        engine = SearchEngine.from_db(SessionLocal)
        filters = Filters(doc_ids=set(args.doc) if args.doc else None, section_contains=args.section,
                          kinds=set(args.kind) if args.kind else None, page_min=args.page_min, page_max=args.page_max)
        hits = engine.search(args.query, mode=args.mode, k=args.k, rerank=args.rerank, filters=filters)
    except SearchError as e:
        print(f"ERROR: {e}")
        return 1

    if args.json:
        print(json.dumps([h.__dict__ for h in hits], indent=2, ensure_ascii=False))
        return 0
    if not hits:
        print("No results.")
        return 0
    label = args.mode + (" + rerank" if args.rerank else "")
    print(f"query: {args.query!r}   mode: {label}   index: {engine.meta['embed_model']}\n")
    for h in hits:
        pages = f"p.{h.page_start}" if h.page_start == h.page_end else f"p.{h.page_start}-{h.page_end}"
        print(f"[{h.rank}] {h.title}  (doc {h.document_id}, {pages}, section: {h.section}, {h.kind})")
        parts = []
        for key in ("rerank", "rrf", "bm25", "dense"):
            if key in h.scores:
                extra = f" (#{h.scores[key + '_rank']})" if (key + "_rank") in h.scores else ""
                parts.append(f"{key} {h.scores[key]:.3f}{extra}")
        print("    " + " | ".join(parts))
        snippet = " ".join(h.text.split())
        snippet = snippet[:args.chars] + ("..." if len(snippet) > args.chars else "")
        print(textwrap.fill(snippet, width=110, initial_indent="    ", subsequent_indent="    "))
        if args.parent:
            parent = engine.parent_text(h.parent_id)
            if parent:
                print("    --- parent passage ---")
                print(textwrap.fill(" ".join(parent.split())[:1500], width=110, initial_indent="    ", subsequent_indent="    "))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
