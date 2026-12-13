# Phase 1-2 notes: how it works and how to explain it

## Flow
Upload -> check %PDF header and size -> SHA-256 of the bytes -> hash already in DB? return the existing record
-> else save original as data/raw/<hash>.pdf -> insert Document row (+ version number) -> insert ProcessingJob row (status "queued").

## Decisions
- **Hash of the bytes, not the filename, defines a duplicate.** Same file renamed is still a duplicate.
- **Versioning:** same filename (case-insensitive) with different bytes = version N+1. Simple on purpose. Real versioning
  would also compare title/DOI, which needs metadata extraction from Phase 3.
- **Original stored untouched under its hash.** Reprocessing later never depends on a parsed copy.
- **Unique constraint on sha256 plus an IntegrityError handler.** Two simultaneous uploads of one file cannot create two rows.
- **ProcessingJob table now, workers later.** Status tracking exists from day one; Phase 3 adds the worker that consumes it.
- **SQLite via SQLAlchemy.** One file, no server, fits the 8 GB laptop. Changing DATABASE_URL moves it to Postgres.

## Likely interview questions
1. How do you detect duplicate uploads, and what race condition did you handle?
2. Why keep the original PDF untouched?
3. How does your versioning work, and what are its limits?
4. Why a job table instead of just processing during the request?
5. What would change when moving from SQLite to Postgres?
