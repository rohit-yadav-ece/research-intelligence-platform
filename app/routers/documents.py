from fastapi import APIRouter, Depends, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Document
from ..schemas import DocumentOut, UploadResult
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
