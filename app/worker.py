"""Background worker: takes queued documents, parses them, stores blocks.

    python -m app.worker              process everything queued, then exit
    python -m app.worker --watch      keep polling every 5 seconds
    python -m app.worker --requeue    send every document back to the queue (after a parser change)
"""
import argparse
import time
from pathlib import Path

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from .db import SessionLocal, init_db
from .models import Document, DocumentMeta, ParsedBlock, ProcessingJob
from .services.parser import PARSER_VERSION, parse_pdf

MAX_ATTEMPTS = 3


def claim_next_job(db: Session) -> ProcessingJob | None:
    return db.scalar(
        select(ProcessingJob)
        .where(ProcessingJob.stage == "queued", ProcessingJob.attempts < MAX_ATTEMPTS)
        .order_by(ProcessingJob.id)
        .limit(1)
    )


def process_job(db: Session, job: ProcessingJob) -> bool:
    """Run one job. Returns True on success. Failures are recorded, never raised."""
    job_id, doc_id = job.id, job.document_id
    doc = db.get(Document, doc_id)
    job.stage = "parsing"
    job.attempts += 1
    doc.status = "parsing"
    db.commit()  # attempt count is saved even if parsing blows up below

    try:
        parsed = parse_pdf(Path(doc.storage_path))
        # delete-then-insert makes reprocessing safe to repeat (idempotent)
        db.execute(delete(ParsedBlock).where(ParsedBlock.document_id == doc_id))
        db.execute(delete(DocumentMeta).where(DocumentMeta.document_id == doc_id))
        db.add(
            DocumentMeta(
                document_id=doc_id,
                title=(parsed.title or doc.filename)[:500],
                authors=parsed.authors,
                num_pages=parsed.num_pages,
                parser_version=PARSER_VERSION,
            )
        )
        db.add_all(
            ParsedBlock(document_id=doc_id, block_index=i, **blk) for i, blk in enumerate(parsed.blocks)
        )
        doc.status = "parsed"
        doc.error = None
        job.stage = "done"
        job.last_error = None
        db.commit()
        return True
    except Exception as e:
        db.rollback()
        job = db.get(ProcessingJob, job_id)
        doc = db.get(Document, doc_id)
        job.last_error = f"{type(e).__name__}: {e}"[:2000]
        if job.attempts >= MAX_ATTEMPTS:
            job.stage = "dead"  # dead-letter: stays here until someone looks at it
            doc.status = "failed"
            doc.error = job.last_error
        else:
            job.stage = "queued"
            doc.status = "queued"
        db.commit()
        return False


def run_pending(db: Session) -> dict:
    done = failed = 0
    while (job := claim_next_job(db)) is not None:
        if process_job(db, job):
            done += 1
        else:
            failed += 1
    return {"parsed": done, "failed_attempts": failed}


def requeue_all(db: Session) -> int:
    res = db.execute(update(ProcessingJob).values(stage="queued", attempts=0, last_error=None))
    db.execute(update(Document).values(status="queued", error=None))
    db.commit()
    return res.rowcount


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--requeue", action="store_true")
    args = ap.parse_args()

    init_db()  # creates the new tables if this is the first run after an upgrade
    while True:
        with SessionLocal() as db:
            if args.requeue:
                print(f"requeued {requeue_all(db)} job(s)")
                args.requeue = False
            print(run_pending(db))
        if not args.watch:
            break
        time.sleep(5)


if __name__ == "__main__":
    main()
