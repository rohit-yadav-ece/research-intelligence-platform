"""Build and load the on-disk search index (vectors + metadata). BM25 is rebuilt in memory at load time (about a second)."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import Document, DocumentMeta
from ..models_chunks import Chunk
from ..search_config import search_settings
from .chunker import CHUNKER_VERSION


class SearchError(Exception):
    """Problems the user can fix (missing index, empty query...). Scripts print the message instead of a traceback."""


@dataclass
class ChunkRecord:
    id: int
    document_id: int
    parent_id: int | None
    title: str
    filename: str
    section: str
    kind: str
    page_start: int
    page_end: int
    text: str
    bboxes: list = field(default_factory=list)


def index_text(title: str, section: str, text: str, with_prefix: bool) -> str:
    """The string that is embedded AND fed to BM25. With the prefix, the paper title and section name come along."""
    if not with_prefix:
        return text
    head = " | ".join(p for p in (title, section) if p)
    return f"{head}\n{text}" if head else text


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def load_chunk_records(session: Session) -> list[ChunkRecord]:
    rows = session.execute(
        select(Chunk, Document.filename, DocumentMeta.title)
        .join(Document, Document.id == Chunk.document_id)
        .outerjoin(DocumentMeta, DocumentMeta.document_id == Chunk.document_id)
        .order_by(Chunk.id)
    ).all()
    out = []
    for ch, filename, title in rows:
        out.append(ChunkRecord(
            id=ch.id, document_id=ch.document_id, parent_id=ch.parent_id,
            title=(title or filename or f"document {ch.document_id}").strip(),
            filename=filename or "", section=ch.section, kind=ch.kind,
            page_start=ch.page_start, page_end=ch.page_end, text=ch.text,
            bboxes=json.loads(ch.bboxes or "[]"),
        ))
    return out


def _paths(index_dir: Path) -> dict[str, Path]:
    return {k: index_dir / f for k, f in
            {"emb": "embeddings.npy", "ids": "chunk_ids.npy", "hashes": "text_hashes.json", "meta": "meta.json"}.items()}


def read_meta(index_dir: Path | None = None) -> dict:
    p = _paths(index_dir or search_settings.index_dir)
    if not p["meta"].exists() or not p["emb"].exists():
        raise SearchError("No search index found. Build it first:  python scripts/build_index.py")
    return json.loads(p["meta"].read_text(encoding="utf-8"))


def load_index(index_dir: Path | None = None):
    """Returns (embeddings, chunk_ids, text_hashes, meta)."""
    index_dir = index_dir or search_settings.index_dir
    meta = read_meta(index_dir)
    p = _paths(index_dir)
    emb = np.load(p["emb"])
    ids = np.load(p["ids"])
    hashes = json.loads(p["hashes"].read_text(encoding="utf-8"))
    return emb, ids, hashes, meta


def build_index(session_factory, embedder, index_dir: Path | None = None, with_prefix: bool = True,
                log=print) -> dict:
    index_dir = Path(index_dir or search_settings.index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    with session_factory() as session:
        records = load_chunk_records(session)
    if not records:
        raise SearchError("There are no chunks yet. Run chunking first (build_index.py does it unless you used --skip-chunking).")

    texts = [index_text(r.title, r.section, r.text, with_prefix) for r in records]
    hashes = [text_hash(t) for t in texts]

    # re-use vectors from the previous build when the model, the prefix setting and the text are unchanged
    cache: dict[str, np.ndarray] = {}
    try:
        old_emb, _, old_hashes, old_meta = load_index(index_dir)
        if old_meta.get("embed_model") == embedder.name and old_meta.get("with_prefix") == with_prefix:
            cache = {h: old_emb[i] for i, h in enumerate(old_hashes)}
    except SearchError:
        pass

    todo = [i for i, h in enumerate(hashes) if h not in cache]
    log(f"chunks: {len(records)}  | vectors reused: {len(records) - len(todo)}  | to encode: {len(todo)}")

    t_enc = time.perf_counter()
    new_vecs = embedder.encode_docs([texts[i] for i in todo]) if todo else None
    encode_seconds = time.perf_counter() - t_enc

    dim = new_vecs.shape[1] if new_vecs is not None else next(iter(cache.values())).shape[0]
    matrix = np.zeros((len(records), dim), dtype=np.float32)
    new_pos = {i: n for n, i in enumerate(todo)}
    for i, h in enumerate(hashes):
        matrix[i] = new_vecs[new_pos[i]] if i in new_pos else cache[h]

    token_stats = None
    lengths = embedder.token_lengths(texts) if hasattr(embedder, "token_lengths") else None
    if lengths:
        arr = np.array(lengths)
        token_stats = {
            "p50": int(np.percentile(arr, 50)), "p95": int(np.percentile(arr, 95)), "max": int(arr.max()),
            "over_512": int((arr > 512).sum()),
        }

    p = _paths(index_dir)
    np.save(p["emb"], matrix)
    np.save(p["ids"], np.array([r.id for r in records], dtype=np.int64))
    p["hashes"].write_text(json.dumps(hashes), encoding="utf-8")
    meta = {
        "embed_model": embedder.name, "dim": int(dim), "with_prefix": with_prefix,
        "n_chunks": len(records), "n_documents": len({r.document_id for r in records}),
        "chunker_version": CHUNKER_VERSION,
        "chunk_params": {"target_words": search_settings.chunk_target_words, "max_words": search_settings.chunk_max_words,
                         "min_words": search_settings.chunk_min_words, "parent_max_words": search_settings.parent_max_words},
        "vectors_reused": len(records) - len(todo), "vectors_encoded": len(todo),
        "encode_seconds": round(encode_seconds, 1),
        "token_stats": token_stats,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "total_seconds": round(time.perf_counter() - t_start, 1),
    }
    p["meta"].write_text(json.dumps(meta, indent=2), encoding="utf-8")  # written last = index is complete
    return meta
