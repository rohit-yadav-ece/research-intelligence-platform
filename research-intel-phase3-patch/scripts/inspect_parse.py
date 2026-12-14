"""Eyeball parser quality on a stored paper.

    python scripts/inspect_parse.py 3         (3 = document id)
    python scripts/inspect_parse.py 3 --show  (also print the first 3 paragraphs of every section)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so "import app" works from scripts/
from collections import Counter

from sqlalchemy import select

from app.db import SessionLocal
from app.models import Document, DocumentMeta, ParsedBlock


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        return
    doc_id = int(sys.argv[1])
    show = "--show" in sys.argv
    with SessionLocal() as db:
        doc = db.get(Document, doc_id)
        meta = db.get(DocumentMeta, doc_id)
        if not doc:
            print("no such document")
            return
        print(f"file    : {doc.filename}  (status: {doc.status})")
        if not meta:
            print("not parsed yet. Run: python -m app.worker")
            return
        print(f"title   : {meta.title}")
        print(f"authors : {meta.authors}")
        print(f"pages   : {meta.num_pages}")
        blocks = db.scalars(
            select(ParsedBlock).where(ParsedBlock.document_id == doc_id).order_by(ParsedBlock.block_index)
        ).all()
        print(f"blocks  : {len(blocks)}  kinds: {dict(Counter(b.kind for b in blocks))}")
        print("\nOUTLINE (section -> first page, paragraph count)")
        seen: dict[str, list] = {}
        for b in blocks:
            s = seen.setdefault(b.section, [b.page, 0])
            if b.kind == "paragraph":
                s[1] += 1
        for name, (pg, n) in seen.items():
            print(f"  p{pg:<3} {name[:70]:<70} {n} paragraphs")
        if show:
            print("\nSAMPLES")
            shown: Counter = Counter()
            for b in blocks:
                if b.kind == "paragraph" and shown[b.section] < 3:
                    shown[b.section] += 1
                    print(f"[p{b.page} | {b.section[:30]}] {b.text[:160]}")


if __name__ == "__main__":
    main()
