import hashlib
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..config import settings
from ..models import Document, ProcessingJob


class InvalidUpload(Exception):
    pass


def save_upload(db: Session, filename: str, data: bytes) -> tuple[Document, bool]:
    """Store one PDF. Returns (document, created). created=False means exact duplicate."""
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise InvalidUpload(f"file larger than {settings.max_upload_mb} MB")
    if not data.startswith(b"%PDF-"):
        raise InvalidUpload("not a PDF (missing %PDF- header)")

    digest = hashlib.sha256(data).hexdigest()

    existing = db.scalar(select(Document).where(Document.sha256 == digest))
    if existing:
        return existing, False

    clean_name = Path(filename).name or "unnamed.pdf"
    name_key = clean_name.lower()
    latest = db.scalar(select(func.max(Document.version)).where(Document.name_key == name_key)) or 0

    path = settings.raw_dir / f"{digest}.pdf"
    path.write_bytes(data)

    doc = Document(
        sha256=digest,
        filename=clean_name,
        name_key=name_key,
        version=latest + 1,
        size_bytes=len(data),
        storage_path=str(path),
    )
    db.add(doc)
    try:
        db.flush()  # assigns doc.id, trips the unique constraint if another request won the race
        db.add(ProcessingJob(document_id=doc.id))
        db.commit()
    except IntegrityError:
        db.rollback()
        existing = db.scalar(select(Document).where(Document.sha256 == digest))
        if existing:
            return existing, False
        raise
    db.refresh(doc)
    return doc, True
