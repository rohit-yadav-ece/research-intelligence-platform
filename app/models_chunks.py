"""Tables added in Phase 5. Kept in their own file so the Phase 1-3 models stay untouched."""
from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from .db import Base
from .models import utcnow


class ParentChunk(Base):
    """Bigger piece of one section (~650 words). Children are searched, parents give the LLM more context."""

    __tablename__ = "parent_chunks"

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id"), index=True)
    section: Mapped[str] = mapped_column(String(300))
    page_start: Mapped[int] = mapped_column(Integer)
    page_end: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    n_words: Mapped[int] = mapped_column(Integer)


class Chunk(Base):
    """The unit that gets searched (~200-300 tokens), with everything needed to cite it."""

    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id"), index=True)
    parent_id: Mapped[int | None] = mapped_column(ForeignKey("parent_chunks.id"), index=True, nullable=True)
    chunk_index: Mapped[int] = mapped_column(Integer)  # order inside the document
    section: Mapped[str] = mapped_column(String(300))
    kind: Mapped[str] = mapped_column(String(16))  # paragraph | caption
    page_start: Mapped[int] = mapped_column(Integer)
    page_end: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    n_words: Mapped[int] = mapped_column(Integer)
    bboxes: Mapped[str] = mapped_column(Text)  # JSON: [{"page":1,"bbox":[x0,y0,x1,y1],"block_id":12}, ...]
    block_ids: Mapped[str] = mapped_column(Text)  # JSON list of parsed_blocks.id
    chunker_version: Mapped[str] = mapped_column(String(16))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


def ensure_tables() -> None:
    """Create the two new tables if they are missing (safe to call every time)."""
    from .db import engine

    Base.metadata.create_all(engine, tables=[ParentChunk.__table__, Chunk.__table__])
