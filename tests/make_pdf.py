"""Builds small synthetic research-paper PDFs so parser tests need no downloads."""
import pymupdf

_orig = pymupdf.Page.insert_textbox


def _checked(self, rect, text, **kw):
    rc = _orig(self, rect, text, **kw)
    assert rc >= 0, f"text did not fit in box: {text[:30]!r}"
    return rc


pymupdf.Page.insert_textbox = _checked

BODY_L = ("Dense retrieval encodes queries and passages into vectors and ranks passages by similarity score. "
          "This works well for paraphrases but can miss exact technical terms and identifiers. ") * 3
BODY_R = ("Sparse retrieval such as BM25 matches exact words and is strong on rare terms. "
          "Combining both signals with rank fusion improves recall on many benchmarks in practice. ") * 3


def make_paper() -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page(width=595, height=842)
    R = pymupdf.Rect
    p1.insert_textbox(R(50, 40, 545, 110), "Hybrid Retrieval for Research Papers", fontsize=20, fontname="hebo", align=1)
    p1.insert_textbox(R(50, 115, 545, 145), "Jane Doe, John Smith", fontsize=11, fontname="helv", align=1)
    p1.insert_textbox(R(50, 165, 545, 189), "Abstract", fontsize=12, fontname="hebo")
    p1.insert_textbox(R(50, 190, 545, 260), "We study how to combine dense and sparse retrieval. " * 6, fontsize=9, fontname="helv")
    p1.insert_textbox(R(50, 290, 290, 314), "1 Introduction", fontsize=12, fontname="hebo")
    p1.insert_textbox(R(50, 320, 290, 560), BODY_L, fontsize=9, fontname="helv")
    p1.insert_textbox(R(320, 320, 545, 560), BODY_R, fontsize=9, fontname="helv")
    p1.insert_textbox(R(290, 815, 310, 835), "1", fontsize=9, fontname="helv")  # page number

    p2 = doc.new_page(width=595, height=842)
    p2.insert_textbox(R(50, 50, 290, 74), "2 Method", fontsize=12, fontname="hebo")
    p2.insert_textbox(R(50, 80, 290, 300), BODY_L, fontsize=9, fontname="helv")
    p2.insert_textbox(R(320, 80, 545, 300), BODY_R, fontsize=9, fontname="helv")
    p2.insert_textbox(R(50, 330, 545, 354), "Figure 1: Overview of the hybrid pipeline that combines dense retrieval, BM25 keyword search, rank fusion and a cross-encoder reranker.", fontsize=8, fontname="helv")
    p2.insert_textbox(R(50, 400, 545, 424), "References", fontsize=12, fontname="hebo")
    p2.insert_textbox(R(50, 430, 545, 470), "[1] Lewis et al. Retrieval-augmented generation for knowledge-intensive NLP tasks. In Advances in Neural Information Processing Systems, 2020.", fontsize=9, fontname="helv")
    p2.insert_textbox(R(290, 815, 310, 835), "2", fontsize=9, fontname="helv")
    data = doc.tobytes()
    doc.close()
    return data


def make_noisy_paper() -> bytes:
    """3 pages with a running header on each page and a ligature character in the body."""
    doc = pymupdf.open()
    R = pymupdf.Rect
    for i in range(3):
        p = doc.new_page(width=595, height=842)
        p.insert_textbox(R(50, 20, 545, 44), "Running Title of the Paper", fontsize=14, fontname="hebo")
        if i == 0:
            p.insert_textbox(R(50, 100, 545, 150), "Noisy Paper Title", fontsize=20, fontname="hebo", align=1)
            p.insert_textbox(R(50, 200, 545, 224), "1 Introduction", fontsize=12, fontname="hebo")
        body = "We use a \ufb01ne-tuned model and compare it with several baselines on every benchmark. " * 4
        p.insert_textbox(R(50, 240, 545, 400), body, fontsize=9, fontname="helv")
        p.insert_textbox(R(250, 815, 350, 835), f"Page {i + 1}", fontsize=9, fontname="helv")
    data = doc.tobytes()
    doc.close()
    return data
