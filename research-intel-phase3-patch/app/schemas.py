from datetime import datetime

from pydantic import BaseModel, ConfigDict


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    sha256: str
    filename: str
    version: int
    size_bytes: int
    status: str
    error: str | None
    created_at: datetime


class UploadResult(BaseModel):
    filename: str
    outcome: str  # created | duplicate | rejected
    document_id: int | None = None
    version: int | None = None
    detail: str | None = None


class MetaOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    document_id: int
    title: str | None
    authors: str | None
    num_pages: int
    parser_version: str


class BlockOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    page: int
    block_index: int
    kind: str
    section: str
    text: str
    bbox: str
