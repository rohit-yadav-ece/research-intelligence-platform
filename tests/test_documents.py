from sqlalchemy import select

from app.db import SessionLocal
from app.models import ProcessingJob

from .conftest import pdf_bytes


def upload(client, files):
    return client.post("/documents", files=[("files", f) for f in files])


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_upload_creates_document_and_job(client):
    r = upload(client, [("paper.pdf", pdf_bytes("1"), "application/pdf")])
    assert r.status_code == 200
    item = r.json()[0]
    assert item["outcome"] == "created" and item["version"] == 1

    doc = client.get(f"/documents/{item['document_id']}").json()
    assert doc["status"] == "queued" and doc["filename"] == "paper.pdf"

    with SessionLocal() as db:
        jobs = db.scalars(select(ProcessingJob)).all()
    assert len(jobs) == 1 and jobs[0].document_id == item["document_id"]


def test_exact_duplicate_is_detected_by_hash(client):
    first = upload(client, [("a.pdf", pdf_bytes("same"), "application/pdf")]).json()[0]
    # same bytes, different filename -> still a duplicate
    second = upload(client, [("renamed.pdf", pdf_bytes("same"), "application/pdf")]).json()[0]
    assert second["outcome"] == "duplicate"
    assert second["document_id"] == first["document_id"]
    assert len(client.get("/documents").json()) == 1


def test_same_filename_new_content_becomes_version_2(client):
    upload(client, [("paper.pdf", pdf_bytes("v1"), "application/pdf")])
    r = upload(client, [("Paper.PDF", pdf_bytes("v2"), "application/pdf")]).json()[0]
    assert r["outcome"] == "created" and r["version"] == 2


def test_non_pdf_is_rejected(client):
    r = upload(client, [("notes.pdf", b"hello world", "application/pdf")]).json()[0]
    assert r["outcome"] == "rejected"
    assert client.get("/documents").json() == []


def test_batch_upload_mixed_results(client):
    r = upload(
        client,
        [
            ("a.pdf", pdf_bytes("a"), "application/pdf"),
            ("b.pdf", pdf_bytes("b"), "application/pdf"),
            ("a_copy.pdf", pdf_bytes("a"), "application/pdf"),
            ("bad.pdf", b"nope", "application/pdf"),
        ],
    ).json()
    assert [x["outcome"] for x in r] == ["created", "created", "duplicate", "rejected"]
    assert len(client.get("/documents").json()) == 2


def test_original_file_is_preserved_byte_for_byte(client):
    data = pdf_bytes("keep")
    item = upload(client, [("keep.pdf", data, "application/pdf")]).json()[0]
    got = client.get(f"/documents/{item['document_id']}/file")
    assert got.status_code == 200 and got.content == data


def test_missing_document_404(client):
    assert client.get("/documents/999").status_code == 404
    assert client.get("/documents/999/file").status_code == 404


def test_oversized_upload_rejected(client, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "max_upload_mb", 0)
    r = upload(client, [("big.pdf", pdf_bytes("x"), "application/pdf")]).json()[0]
    assert r["outcome"] == "rejected" and "larger" in r["detail"]
