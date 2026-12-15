"""Chunk every parsed paper, embed the chunks, save the index.

  python scripts/build_index.py                 (real model: bge-small-en-v1.5, downloads ~130 MB the first time)
  python scripts/build_index.py --skip-chunking (only re-embed)
"""
import argparse
import sys
import time

import _common  # noqa: F401
from app.db import SessionLocal
from app.models_chunks import ensure_tables
from app.search_config import search_settings
from app.services.chunker import rebuild_all_chunks
from app.services.indexer import SearchError, build_index
from app.services.ml_models import make_embedder


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default=None, help="model name (default from settings); 'hashing' = test stub")
    ap.add_argument("--no-prefix", action="store_true", help="do not add 'title | section' in front of each chunk")
    ap.add_argument("--skip-chunking", action="store_true")
    args = ap.parse_args()

    ensure_tables()
    if not args.skip_chunking:
        t0 = time.perf_counter()
        with SessionLocal() as session:
            per_doc = rebuild_all_chunks(session)
        if not per_doc:
            print("No parsed documents found. Run:  python -m app.worker")
            return 1
        print(f"chunked {len(per_doc)} papers in {time.perf_counter() - t0:.1f}s")
        total = {}
        for doc_id, st in per_doc.items():
            print(f"  doc {doc_id:>3}: {st['chunks']:>4} chunks, {st['parents']:>3} parents | dropped noise {st['dropped_noise']}, "
                  f"short captions {st['dropped_short_caption']}, tiny {st['dropped_tiny_chunk']}, tail-merged {st['tail_merged']}")
            for key, val in st.items():
                total[key] = total.get(key, 0) + val
        print(f"  total: {total.get('chunks', 0)} chunks, {total.get('parents', 0)} parents")

    print(f"loading embedding model: {args.embedder or search_settings.embed_model} ...")
    embedder = make_embedder(args.embedder)
    try:
        meta = build_index(SessionLocal, embedder, with_prefix=not args.no_prefix)
    except SearchError as e:
        print(f"ERROR: {e}")
        return 1
    print(f"index saved to {search_settings.index_dir}")
    print(f"  chunks {meta['n_chunks']} | dim {meta['dim']} | encoded {meta['vectors_encoded']} "
          f"(reused {meta['vectors_reused']}) in {meta['encode_seconds']}s | total {meta['total_seconds']}s")
    ts = meta.get("token_stats")
    if ts:
        print(f"  real token length per chunk: p50 {ts['p50']}, p95 {ts['p95']}, max {ts['max']}, "
              f"chunks over 512 tokens (cut off by the model): {ts['over_512']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
