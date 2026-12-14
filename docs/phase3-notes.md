# Phase 3 notes: parsing

## Flow
worker picks a `queued` job -> marks it `parsing`, attempts+1 -> PyMuPDF reads every page -> blocks are ordered
(two-column aware) -> each block gets a kind (title, authors, heading, paragraph, caption, reference) and the
section it sits in -> rows written to `parsed_blocks` and `document_meta` -> document status `parsed`.

## Decisions
- **Heuristics, not ML, for structure.** Body font size = the most common size by character count. A heading is a short
  block that is bigger than body text, or bold and numbered, or has a known name (Abstract, Introduction, References...).
- **Two-column reading order.** Blocks wider than 60% of the page split the page into bands. Inside a band, the left column
  is read fully, then the right column. Without this, text from the two columns interleaves line by line.
- **Noise removal.** Rotated margin text (the arXiv stamp) and bare page numbers are dropped.
- **Retries and dead-letter.** A failing job is retried until MAX_ATTEMPTS (3). After that its stage becomes `dead` and the
  document `failed`, with the error stored. One bad file never blocks the queue.
- **Idempotent reprocessing.** Old blocks are deleted before new ones are inserted, so `--requeue` after improving the parser is safe.
- **Blocks keep page number and bbox.** Later, a citation can jump to the page and highlight the exact region.

## Known limits (be honest about these)
- Title/author detection is heuristic. It fails on papers with unusual first pages.
- Scanned PDFs have no text layer. They are rejected with a clear error (OCR is a later phase).
- Short blocks sitting under a two-column section (a lone heading, for example) can be ordered before the right column.
- Tables, figures and equations are only text fragments for now. Phase 4 handles them properly.
- Tested on synthetic PDFs. Real-paper quality is checked with `scripts/inspect_parse.py`.

## Likely interview questions
1. How do you decide what is a heading, and where does that fail?
2. How do you keep two-column papers in the right reading order?
3. What happens when one PDF crashes the parser?
4. Why store the page number and bounding box with every block?
5. Why delete-then-insert when reprocessing?
