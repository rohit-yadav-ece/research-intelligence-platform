from pathlib import Path

import pytest

from app.services.parser import parse_pdf

from .make_pdf import make_paper


@pytest.fixture()
def parsed(tmp_path):
    f = tmp_path / "paper.pdf"
    f.write_bytes(make_paper())
    return parse_pdf(f)


def by_kind(parsed, kind):
    return [b for b in parsed.blocks if b["kind"] == kind]


def test_title_authors_pages(parsed):
    assert parsed.title == "Hybrid Retrieval for Research Papers"
    assert parsed.authors == "Jane Doe, John Smith"
    assert parsed.num_pages == 2


def test_headings_found_and_sections_assigned(parsed):
    heads = [b["text"] for b in by_kind(parsed, "heading")]
    assert heads == ["Abstract", "1 Introduction", "2 Method", "References"]
    intro = [b for b in by_kind(parsed, "paragraph") if b["section"] == "Introduction"]
    assert intro and all(b["page"] == 1 for b in intro)
    method = [b for b in by_kind(parsed, "paragraph") if b["section"] == "Method"]
    assert method and all(b["page"] == 2 for b in method)


def test_two_columns_read_left_then_right(parsed):
    intro = [b["text"] for b in by_kind(parsed, "paragraph") if b["section"] == "Introduction"]
    assert intro[0].startswith("Dense retrieval")
    assert intro[1].startswith("Sparse retrieval")


def test_page_numbers_are_dropped(parsed):
    assert all(b["text"] not in {"1", "2"} for b in parsed.blocks)


def test_caption_and_references(parsed):
    caps = by_kind(parsed, "caption")
    assert len(caps) == 1 and caps[0]["text"].startswith("Figure 1")
    refs = by_kind(parsed, "reference")
    assert len(refs) == 1 and refs[0]["text"].startswith("[1] Lewis")


def test_empty_pdf_raises(tmp_path):
    import pymupdf

    d = pymupdf.open()
    d.new_page()
    f = tmp_path / "blank.pdf"
    f.write_bytes(d.tobytes())
    with pytest.raises(ValueError, match="no extractable text"):
        parse_pdf(f)
