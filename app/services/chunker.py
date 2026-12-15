"""Turn parsed blocks into searchable chunks.

Rules (all measured in words, 1 word ~ 1.3 tokens):
  * only paragraph + caption blocks are used (headings give the section name, references are skipped;
    text the parser left under "Front matter" is kept and labelled "Unsectioned")
  * consecutive paragraph blocks of the SAME section are merged until the chunk reaches ~target words
    (this also repairs paragraphs the parser split across columns/pages)
  * obvious junk (lone numbers, table cells, 'Input Context Input Context') is dropped and counted
  * a tiny leftover at the end of a section is glued to the previous chunk of that section
  * captions are their own chunks
  * children are grouped into bigger parents (same section, ~650 words)
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from ..models import Document, ParsedBlock
from ..models_chunks import Chunk, ParentChunk
from ..search_config import search_settings

CHUNKER_VERSION = "0.1"

SKIP_SECTIONS = {
    "references", "reference", "bibliography",
    "acknowledgments", "acknowledgements", "acknowledgment", "acknowledgement",
}
_PARA_END = (".", "!", "?", ":", '"', "\u201d")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\u201c\"(\[])")
_ABBREV = re.compile(r"(?:et al|e\.g|i\.e|Fig|Figs|Eq|Eqs|vs|cf|Sec|Tab|No)\.$", re.I)
_WS = re.compile(r"\s+")


def nwords(text: str) -> int:
    return len(text.split())


def parse_bbox(raw) -> list[float] | None:
    try:
        vals = [round(float(x), 1) for x in str(raw).split(",")]
    except ValueError:
        return None
    return vals if len(vals) == 4 else None


def is_noise(text: str) -> bool:
    """True for lone numbers, table cells and tiny label fragments."""
    words = text.split()
    if len(words) < 2:
        return True
    compact = text.replace(" ", "")
    letters = sum(ch.isalpha() for ch in compact)
    if letters < 0.5 * max(len(compact), 1):
        return True
    digit_words = sum(1 for w in words if any(ch.isdigit() for ch in w) and not any(ch.isalpha() for ch in w))
    if digit_words / len(words) > 0.4:
        return True
    if len(words) <= 5 and not text.rstrip().endswith((".", "?", "!", ":")):
        return True
    return False


def split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for part in _SENT_SPLIT.split(text):
        if out and _ABBREV.search(out[-1]):
            out[-1] += " " + part
        else:
            out.append(part)
    return out


def split_long(text: str, target: int, max_words: int) -> list[str]:
    """Cut one huge block into pieces of at most max_words, on sentence borders where possible."""
    if nwords(text) <= max_words:
        return [text]
    pieces: list[str] = []
    cur: list[str] = []
    cur_w = 0
    for sent in split_sentences(text):
        sw = nwords(sent)
        if sw > max_words:  # one monster sentence (a table dump): cut by words
            if cur:
                pieces.append(" ".join(cur))
                cur, cur_w = [], 0
            words = sent.split()
            pos = 0
            while pos < len(words):
                pieces.append(" ".join(words[pos:pos + max_words]))
                pos += max_words
            continue
        if cur and cur_w + sw > max_words:
            pieces.append(" ".join(cur))
            cur, cur_w = [], 0
        cur.append(sent)
        cur_w += sw
        if cur_w >= target:
            pieces.append(" ".join(cur))
            cur, cur_w = [], 0
    if cur:
        pieces.append(" ".join(cur))
    return pieces


@dataclass
class ChunkDraft:
    kind: str
    section: str
    parts: list = field(default_factory=list, repr=False)  # [(block, piece_text)]
    text: str = ""
    page_start: int = 0
    page_end: int = 0
    bboxes: list = field(default_factory=list)
    block_ids: list = field(default_factory=list)
    first_block_index: int = 0
    n_words: int = 0
    parent_index: int = -1

    def refresh(self) -> None:
        text = ""
        prev = ""
        for _, piece in self.parts:
            if not text:
                text = piece
            else:
                # no full stop before the break -> the sentence continues in the next block
                text += ("\n" if prev.endswith(_PARA_END) else " ") + piece
            prev = piece
        self.text = text
        self.n_words = nwords(text)
        pages = [b.page for b, _ in self.parts]
        self.page_start, self.page_end = min(pages), max(pages)
        self.first_block_index = min(b.block_index for b, _ in self.parts)
        self.bboxes, self.block_ids = [], []
        seen: set[int] = set()
        for b, _ in self.parts:
            if b.id in seen:
                continue
            seen.add(b.id)
            self.block_ids.append(b.id)
            box = parse_bbox(b.bbox)
            if box:
                self.bboxes.append({"page": b.page, "bbox": box, "block_id": b.id})


@dataclass
class ParentDraft:
    section: str
    page_start: int
    page_end: int
    text: str
    n_words: int


def chunk_blocks(blocks, target_words=None, max_words=None, min_words=None, parent_words=None):
    """blocks: objects with id, page, block_index, kind, section, text, bbox. Returns (parents, chunks, stats)."""
    cfg = search_settings
    target = target_words or cfg.chunk_target_words
    max_w = max_words or cfg.chunk_max_words
    min_w = min_words or cfg.chunk_min_words
    parent_max = parent_words or cfg.parent_max_words

    stats: Counter = Counter()
    chunks: list[ChunkDraft] = []
    ordered = sorted(blocks, key=lambda b: b.block_index)

    acc: ChunkDraft | None = None
    last_para: ChunkDraft | None = None

    def close(section_end: bool) -> None:
        nonlocal acc, last_para
        if acc is None:
            return
        acc.refresh()
        if (section_end and acc.n_words < min_w and last_para is not None
                and last_para.section == acc.section and last_para.n_words + acc.n_words <= max_w + 60):
            last_para.parts.extend(acc.parts)
            last_para.refresh()
            stats["tail_merged"] += 1
        else:
            chunks.append(acc)
            last_para = acc
        acc = None

    i = 0
    while i < len(ordered):
        b = ordered[i]
        i += 1
        if b.kind not in ("paragraph", "caption"):
            stats["skipped_kind"] += 1
            continue
        section = (b.section or "").strip()
        if section.lower() in SKIP_SECTIONS:
            stats["skipped_section"] += 1
            continue
        if section.lower() == "front matter":
            # the parser found no heading before this text (e.g. papers with Roman-numeral headings): keep the text,
            # but do not cite it as "Front matter". Title/author blocks are skipped by kind above.
            section = "Unsectioned"
            stats["unsectioned_blocks"] += 1
        text = _WS.sub(" ", b.text or "").strip()

        if b.kind == "caption":
            if nwords(text) < 4:
                stats["dropped_short_caption"] += 1
                continue
            for piece in split_long(text, target, max_w):
                cap = ChunkDraft(kind="caption", section=section, parts=[(b, piece)])
                cap.refresh()
                chunks.append(cap)
            continue

        if is_noise(text):
            stats["dropped_noise"] += 1
            continue
        if acc is not None and acc.section != section:
            close(section_end=True)
        if last_para is not None and last_para.section != section:
            last_para = None
        for piece in split_long(text, target, max_w):
            w = nwords(piece)
            if acc is not None:
                acc.refresh()
                if acc.n_words + w > max_w and acc.n_words >= min_w:
                    close(section_end=False)
            if acc is None:
                acc = ChunkDraft(kind="paragraph", section=section)
            acc.parts.append((b, piece))
            acc.refresh()
            if acc.n_words >= target:
                close(section_end=False)
    close(section_end=True)

    kept = []
    for ch in chunks:
        if ch.kind == "paragraph" and ch.n_words < 12:
            stats["dropped_tiny_chunk"] += 1
            continue
        kept.append(ch)
    kept.sort(key=lambda c: c.first_block_index)

    parents: list[ParentDraft] = []
    members: list[list[ChunkDraft]] = []
    for ch in kept:
        if (not members or members[-1][0].section != ch.section
                or sum(m.n_words for m in members[-1]) + ch.n_words > parent_max):
            members.append([])
        members[-1].append(ch)
        ch.parent_index = len(members) - 1
    for group in members:
        parents.append(ParentDraft(
            section=group[0].section,
            page_start=min(c.page_start for c in group),
            page_end=max(c.page_end for c in group),
            text="\n\n".join(c.text for c in group),
            n_words=sum(c.n_words for c in group),
        ))
    stats["chunks"] = len(kept)
    stats["parents"] = len(parents)
    return parents, kept, stats


# ---------------------------------------------------------------- database side

def active_document_ids(session: Session) -> list[int]:
    """Parsed documents only, and for versioned files (same name_key) only the newest version."""
    docs = session.execute(select(Document).where(Document.status == "parsed")).scalars().all()
    newest: dict[str, Document] = {}
    for d in docs:
        cur = newest.get(d.name_key)
        if cur is None or d.version > cur.version:
            newest[d.name_key] = d
    return sorted(d.id for d in newest.values())


def rebuild_document_chunks(session: Session, document_id: int) -> Counter:
    blocks = session.execute(
        select(ParsedBlock).where(ParsedBlock.document_id == document_id).order_by(ParsedBlock.block_index)
    ).scalars().all()
    parents, chunks, stats = chunk_blocks(blocks)

    session.execute(delete(Chunk).where(Chunk.document_id == document_id))
    session.execute(delete(ParentChunk).where(ParentChunk.document_id == document_id))
    session.flush()

    parent_rows = [
        ParentChunk(document_id=document_id, section=p.section, page_start=p.page_start,
                    page_end=p.page_end, text=p.text, n_words=p.n_words)
        for p in parents
    ]
    session.add_all(parent_rows)
    session.flush()  # gives every parent row its id

    session.add_all([
        Chunk(
            document_id=document_id,
            parent_id=parent_rows[c.parent_index].id if c.parent_index >= 0 else None,
            chunk_index=n, section=c.section, kind=c.kind,
            page_start=c.page_start, page_end=c.page_end, text=c.text, n_words=c.n_words,
            bboxes=json.dumps(c.bboxes), block_ids=json.dumps(c.block_ids),
            chunker_version=CHUNKER_VERSION,
        )
        for n, c in enumerate(chunks)
    ])
    session.flush()
    return stats


def rebuild_all_chunks(session: Session) -> dict[int, Counter]:
    """Chunk every active document; remove chunks of documents that are no longer active."""
    active = active_document_ids(session)
    stale_docs = session.execute(select(Chunk.document_id).distinct()).scalars().all()
    for doc_id in stale_docs:
        if doc_id not in active:
            session.execute(delete(Chunk).where(Chunk.document_id == doc_id))
            session.execute(delete(ParentChunk).where(ParentChunk.document_id == doc_id))
    per_doc = {doc_id: rebuild_document_chunks(session, doc_id) for doc_id in active}
    session.commit()
    return per_doc
