from fastapi import APIRouter, Depends, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Document, DocumentMeta, ParsedBlock
from ..schemas import BlockOut, DocumentOut, MetaOut, UploadResult
from ..services.ingest import InvalidUpload, save_upload

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", response_model=list[UploadResult])
async def upload_documents(files: list[UploadFile], db: Session = Depends(get_db)):
    results: list[UploadResult] = []
    for f in files:
        name = f.filename or "unnamed.pdf"
        data = await f.read()
        try:
            doc, created = save_upload(db, name, data)
        except InvalidUpload as e:
            results.append(UploadResult(filename=name, outcome="rejected", detail=str(e)))
            continue
        results.append(
            UploadResult(
                filename=name,
                outcome="created" if created else "duplicate",
                document_id=doc.id,
                version=doc.version,
            )
        )
    return results


@router.get("", response_model=list[DocumentOut])
def list_documents(db: Session = Depends(get_db)):
    return db.scalars(select(Document).order_by(Document.id)).all()


@router.get("/{doc_id}", response_model=DocumentOut)
def get_document(doc_id: int, db: Session = Depends(get_db)):
    doc = db.get(Document, doc_id)
    if not doc:
        raise HTTPException(404, "document not found")
    return doc


@router.get("/{doc_id}/file")
def download_original(doc_id: int, db: Session = Depends(get_db)):
    doc = db.get(Document, doc_id)
    if not doc:
        raise HTTPException(404, "document not found")
    return FileResponse(doc.storage_path, media_type="application/pdf", filename=doc.filename)


@router.get("/{doc_id}/meta", response_model=MetaOut)
def get_meta(doc_id: int, db: Session = Depends(get_db)):
    if not db.get(Document, doc_id):
        raise HTTPException(404, "document not found")
    meta = db.get(DocumentMeta, doc_id)
    if not meta:
        raise HTTPException(404, "document not parsed yet")
    return meta


@router.get("/{doc_id}/blocks", response_model=list[BlockOut])
def list_blocks(doc_id: int, page: int | None = None, kind: str | None = None, db: Session = Depends(get_db)):
    if not db.get(Document, doc_id):
        raise HTTPException(404, "document not found")
    q = select(ParsedBlock).where(ParsedBlock.document_id == doc_id)
    if page is not None:
        q = q.where(ParsedBlock.page == page)
    if kind is not None:
        q = q.where(ParsedBlock.kind == kind)
    return db.scalars(q.order_by(ParsedBlock.block_index)).all()
