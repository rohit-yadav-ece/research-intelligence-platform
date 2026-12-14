from sqlalchemy import select

from app.db import SessionLocal
from app.models import Document, ProcessingJob
from app.worker import MAX_ATTEMPTS, requeue_all, run_pending

from .make_pdf import make_paper


def upload(client, name, data):
    return client.post("/documents", files=[("files", (name, data, "application/pdf"))]).json()[0]


def test_worker_parses_and_api_serves_results(client):
    item = upload(client, "paper.pdf", make_paper())
    with SessionLocal() as db:
        assert run_pending(db) == {"parsed": 1, "failed_attempts": 0}

    doc_id = item["document_id"]
    assert client.get(f"/documents/{doc_id}").json()["status"] == "parsed"
    meta = client.get(f"/documents/{doc_id}/meta").json()
    assert meta["title"] == "Hybrid Retrieval for Research Papers" and meta["num_pages"] == 2

    p2 = client.get(f"/documents/{doc_id}/blocks", params={"page": 2}).json()
    assert p2 and all(b["page"] == 2 for b in p2)
    heads = client.get(f"/documents/{doc_id}/blocks", params={"kind": "heading"}).json()
    assert [h["text"] for h in heads][:2] == ["Abstract", "1 Introduction"]


def test_meta_before_parsing_is_404(client):
    item = upload(client, "paper.pdf", make_paper())
    assert client.get(f"/documents/{item['document_id']}/meta").status_code == 404


def test_bad_pdf_retries_then_goes_to_dead_letter(client):
    item = upload(client, "broken.pdf", b"%PDF-1.4\nthis is not really a pdf")
    with SessionLocal() as db:
        result = run_pending(db)
    assert result["parsed"] == 0 and result["failed_attempts"] == MAX_ATTEMPTS

    with SessionLocal() as db:
        job = db.scalar(select(ProcessingJob).where(ProcessingJob.document_id == item["document_id"]))
        doc = db.get(Document, item["document_id"])
        assert job.stage == "dead" and job.attempts == MAX_ATTEMPTS and job.last_error
        assert doc.status == "failed" and doc.error


def test_reprocessing_does_not_duplicate_blocks(client):
    item = upload(client, "paper.pdf", make_paper())
    with SessionLocal() as db:
        run_pending(db)
    first = len(client.get(f"/documents/{item['document_id']}/blocks").json())
    with SessionLocal() as db:
        requeue_all(db)
        run_pending(db)
    assert len(client.get(f"/documents/{item['document_id']}/blocks").json()) == first


def test_one_bad_file_does_not_block_good_ones(client):
    client.post("/documents", files=[("files", ("bad.pdf", b"%PDF-1.4\nnope", "application/pdf"))])
    good = upload(client, "good.pdf", make_paper())
    with SessionLocal() as db:
        run_pending(db)
    assert client.get(f"/documents/{good['document_id']}").json()["status"] == "parsed"
