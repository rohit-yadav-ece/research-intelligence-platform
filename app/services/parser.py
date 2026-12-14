"""PDF -> ordered text blocks with page number, section and kind.

Uses PyMuPDF only. Tables, figures and equations are Phase 4.
Everything here is heuristic (font size, bold, position), so it will be wrong on some
papers. scripts/inspect_parse.py exists so you can eyeball the result on real PDFs.
"""
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf

PARSER_VERSION = "0.2"

KNOWN_HEADINGS = {
    "abstract", "introduction", "background", "related work", "preliminaries", "method", "methods",
    "methodology", "approach", "model", "experiments", "experimental setup", "results", "evaluation",
    "analysis", "discussion", "limitations", "conclusion", "conclusions", "future work", "references",
    "bibliography", "acknowledgements", "acknowledgments", "appendix",
}
NUM_PREFIX = re.compile(r"^(?:\d+(?:\.\d+)*|[A-Z]|[IVX]+)\.?\s+")
CAPTION = re.compile(r"^(figure|fig\.|table)\s*\d+", re.I)
PAGE_NUMBER = re.compile(r"^\d{1,4}$")


@dataclass
class Blk:
    page: int
    bbox: tuple
    text: str
    size: float
    bold: bool
    n_lines: int
    full_width: bool
    rel_y0: float = 0.0  # y position as a fraction of page height
    rel_y1: float = 0.0


@dataclass
class ParsedDoc:
    title: str | None
    authors: str | None
    num_pages: int
    blocks: list  # list of dicts: page, kind, section, text, bbox


def _join_lines(lines: list[str]) -> str:
    out = ""
    for ln in lines:
        if not out:
            out = ln
        elif out.endswith("-") and ln[:1].islower():
            last_word = out.split(" ")[-1]
            if "-" in last_word[:-1]:
                out += ln  # already a compound ("state-of-" + "the-art"): keep the hyphen
            else:
                out = out[:-1] + ln  # line-break hyphen: "retrie-" + "val" -> "retrieval"
        else:
            out += " " + ln
    out = unicodedata.normalize("NFKC", out)  # ligatures: "\ufb01" -> "fi", so BM25 can match "fine"
    return re.sub(r"\s+", " ", out).strip()


def _extract_page_blocks(page, page_no: int) -> list[Blk]:
    W, H = page.rect.width, page.rect.height
    blocks: list[Blk] = []
    for b in page.get_text("dict")["blocks"]:
        if b.get("type") != 0:
            continue
        lines, sizes, bold_chars, total = [], Counter(), 0, 0
        for ln in b["lines"]:
            if abs(ln["dir"][0]) < 0.9:  # rotated text, e.g. the arXiv stamp in the margin
                continue
            t = "".join(s["text"] for s in ln["spans"]).strip()
            if not t:
                continue
            lines.append(t)
            for s in ln["spans"]:
                n = len(s["text"].strip())
                if n:
                    sizes[round(s["size"], 1)] += n
                    total += n
                    if (s["flags"] & 16) or "bold" in s["font"].lower():
                        bold_chars += n
        if not lines:
            continue
        text = _join_lines(lines)
        x0, y0, x1, y1 = b["bbox"]
        if PAGE_NUMBER.match(text) and (y0 > 0.9 * H or y1 < 0.08 * H):
            continue  # page number in header/footer
        blocks.append(
            Blk(
                page=page_no,
                bbox=(round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)),
                text=text,
                size=sizes.most_common(1)[0][0],
                bold=total > 0 and bold_chars / total > 0.6,
                n_lines=len(lines),
                full_width=(x1 - x0) > 0.6 * W,
                rel_y0=y0 / H,
                rel_y1=y1 / H,
            )
        )
    return _reading_order(blocks, W)


def _reading_order(blocks: list[Blk], W: float) -> list[Blk]:
    """Two-column aware: full-width blocks split the page into bands; inside a band the
    left column is read first, then the right column."""
    ordered: list[Blk] = []
    left: list[Blk] = []
    right: list[Blk] = []

    def flush():
        ordered.extend(sorted(left, key=lambda b: b.bbox[1]))
        ordered.extend(sorted(right, key=lambda b: b.bbox[1]))
        left.clear()
        right.clear()

    for b in sorted(blocks, key=lambda b: (b.bbox[1], b.bbox[0])):
        if b.full_width:
            flush()
            ordered.append(b)
        elif b.bbox[0] < W / 2 - 10:
            left.append(b)
        else:
            right.append(b)
    flush()
    return ordered


def _strip_number(text: str) -> str:
    return NUM_PREFIX.sub("", text).strip().rstrip(":").lower()


def _is_known_heading(blk: Blk) -> bool:
    return len(blk.text) < 60 and _strip_number(blk.text) in KNOWN_HEADINGS


def _is_heading(blk: Blk, body: float) -> bool:
    t = blk.text
    if len(t) > 110 or blk.n_lines > 2:
        return False
    numbered = bool(NUM_PREFIX.match(t)) and bool(re.match(r"^\S+\s+[A-Z]", t))
    if _is_known_heading(blk) and (blk.bold or blk.size >= body * 1.1 or numbered or len(t) < 30):
        return True
    if blk.size >= body * 1.12 and not t.endswith("."):
        return True
    return bool(blk.bold and numbered)


def _drop_running_headers(pages: list[list[Blk]]) -> list[list[Blk]]:
    """Remove text that repeats in the top/bottom margin on many pages (running titles, page numbers)."""
    n = len(pages)
    if n < 3:
        return pages

    def sig(b: Blk) -> str:
        return re.sub(r"\d+", "#", b.text.lower())[:80]

    def in_margin(b: Blk) -> bool:
        return b.rel_y0 < 0.10 or b.rel_y1 > 0.92

    counts: Counter = Counter()
    for pg in pages:
        counts.update({sig(b) for b in pg if in_margin(b)})
    repeated = {k for k, c in counts.items() if c >= max(3, 0.3 * n)}
    return [[b for b in pg if not (in_margin(b) and sig(b) in repeated)] for pg in pages]


def parse_pdf(path: Path) -> ParsedDoc:
    with pymupdf.open(path) as pdf:
        num_pages = len(pdf)
        if num_pages == 0:
            raise ValueError("PDF has no pages")
        pages = [_extract_page_blocks(p, i + 1) for i, p in enumerate(pdf)]
        pdf_title = ((pdf.metadata or {}).get("title") or "").strip()
    pages = _drop_running_headers(pages)

    all_blocks = [b for pg in pages for b in pg]
    if not all_blocks:
        raise ValueError("no extractable text (scanned PDF? OCR is a later phase)")

    chars_by_size: Counter = Counter()
    for b in all_blocks:
        chars_by_size[b.size] += len(b.text)
    body = chars_by_size.most_common(1)[0][0]

    # --- title: biggest text near the top of page 1 -----------------------------------
    title_ids: set[int] = set()
    first = pages[0] if pages else []
    top = first[:6]  # first blocks in reading order on page 1
    if top:
        biggest = max(b.size for b in top)
        if biggest >= body * 1.25:
            title_ids = {id(b) for b in top if b.size >= biggest * 0.95}
    title_text = " ".join(b.text for b in first if id(b) in title_ids) or None
    if not title_text and 5 < len(pdf_title) < 300:
        title_text = pdf_title

    # --- walk blocks, assign kind + section -------------------------------------------
    out: list[dict] = []
    section = "Front matter"
    in_refs = False
    in_front = bool(title_ids)  # authors/affiliations sit between the title and Abstract
    author_parts: list[str] = []

    for b in all_blocks:
        if id(b) in title_ids:
            kind = "title"
        elif b.page == 1 and in_front and not _is_known_heading(b) and len(b.text) < 200 and len(author_parts) < 4:
            kind = "authors"
            author_parts.append(b.text)
        elif _is_heading(b, body):
            in_front = False
            kind = "heading"
            section = NUM_PREFIX.sub("", b.text).strip() or b.text
            in_refs = _strip_number(b.text) in {"references", "bibliography"}
        else:
            in_front = False
            if CAPTION.match(b.text):
                kind = "caption"
            elif in_refs:
                kind = "reference"
            else:
                kind = "paragraph"
        out.append(
            {"page": b.page, "kind": kind, "section": section, "text": b.text, "bbox": ",".join(map(str, b.bbox))}
        )

    authors = "; ".join(author_parts) if author_parts else None
    return ParsedDoc(title=title_text, authors=authors, num_pages=num_pages, blocks=out)
