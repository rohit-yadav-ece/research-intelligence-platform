from dataclasses import dataclass

from app.services.chunker import chunk_blocks, is_noise, split_long


@dataclass
class B:
    id: int
    page: int
    block_index: int
    kind: str
    section: str
    text: str
    bbox: str = "10,10,200,40"


def _letters(i):
    out = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        out = chr(97 + r) + out
    return out


def para(n_words, tag):
    """n_words made of letters only (real text is not full of digits); tag keeps paragraphs distinguishable."""
    return " ".join(f"{tag}{_letters(i)}" for i in range(n_words - 1)) + " end."


def make(spec):
    return [B(i + 1, p, i, kind, sec, text) for i, (p, kind, sec, text) in enumerate(spec)]


def test_merges_paragraphs_into_chunks_near_target():
    blocks = make([(1, "paragraph", "Intro", para(40, f"w{_letters(n)}x")) for n in range(12)])
    parents, chunks, stats = chunk_blocks(blocks, target_words=100, max_words=160, min_words=40, parent_words=300)
    assert len(chunks) >= 3
    assert all(c.n_words <= 160 + 60 for c in chunks)
    assert all(c.section == "Intro" and c.bboxes and c.block_ids for c in chunks)
    assert stats["chunks"] == len(chunks)


def test_section_change_always_breaks_a_chunk():
    blocks = make([
        (1, "paragraph", "A", para(30, "alpha")), (1, "paragraph", "A", para(30, "alphb")),
        (2, "paragraph", "B", para(30, "beta")), (2, "paragraph", "B", para(30, "beta2")),
    ])
    _, chunks, _ = chunk_blocks(blocks, target_words=100, max_words=160, min_words=20)
    assert {c.section for c in chunks} == {"A", "B"}
    for c in chunks:
        assert not ("alpha" in c.text and "beta" in c.text)


def test_skips_headings_references_acknowledgments_and_noise():
    blocks = make([
        (1, "title", "Front matter", "A Big Title For A Paper"),
        (1, "paragraph", "Front matter", para(30, "front")),
        (1, "heading", "Intro", "Introduction"),
        (1, "paragraph", "Intro", para(40, "keep")),
        (1, "paragraph", "Intro", "56"),
        (1, "paragraph", "Intro", "Input Context Input Context"),
        (1, "paragraph", "Intro", "Model Index 0 Index 4 Index 9"),
        (2, "reference", "References", para(30, "ref")),
        (2, "paragraph", "Acknowledgments", para(30, "thanks")),
    ])
    _, chunks, stats = chunk_blocks(blocks, target_words=100, max_words=160, min_words=20)
    text = " ".join(c.text for c in chunks)
    assert "keepa" in text
    for bad in ("refa", "thanksa", "Input Context", "Index 4"):
        assert bad not in text
    assert stats["dropped_noise"] == 3
    assert is_noise("56") and not is_noise("This is a normal sentence about retrieval.")


def test_captions_are_separate_chunks_and_do_not_break_paragraphs():
    blocks = make([
        (1, "paragraph", "Intro", "The model reads the passages and then continues with a long sentence that"),
        (1, "caption", "Intro", "Figure 1: The accuracy of the model for each document position."),
        (2, "paragraph", "Intro", "keeps going across the page break until it finally ends here."),
    ])
    _, chunks, _ = chunk_blocks(blocks, target_words=100, max_words=160, min_words=5)
    kinds = sorted(c.kind for c in chunks)
    assert kinds == ["caption", "paragraph"]
    para_chunk = next(c for c in chunks if c.kind == "paragraph")
    assert "that keeps going" in para_chunk.text  # joined with a space, not a newline
    assert (para_chunk.page_start, para_chunk.page_end) == (1, 2)


def test_long_block_is_split_on_sentence_borders():
    sentence = "Word " + " ".join(f"word{_letters(i)}" for i in range(23)) + "."
    big = " ".join([sentence] * 30)  # 750 words
    pieces = split_long(big, 180, 260)
    assert len(pieces) >= 3 and all(len(p.split()) <= 260 for p in pieces)
    assert all(p.rstrip().endswith(".") for p in pieces)
    assert split_long("short text", 180, 260) == ["short text"]


def test_tail_of_a_section_is_merged_into_previous_chunk():
    blocks = make([(1, "paragraph", "A", para(200, "big")), (1, "paragraph", "A", para(20, "tail"))])
    _, chunks, stats = chunk_blocks(blocks, target_words=180, max_words=260, min_words=60)
    assert len(chunks) == 1 and "taila" in chunks[0].text and stats["tail_merged"] == 1


def test_parents_group_children_of_same_section():
    blocks = make([(1, "paragraph", "A", para(120, f"a{_letters(n)}x")) for n in range(8)]
                  + [(3, "paragraph", "B", para(120, f"b{_letters(n)}x")) for n in range(2)])
    parents, chunks, _ = chunk_blocks(blocks, target_words=100, max_words=160, min_words=40, parent_words=400)
    assert len(parents) >= 3
    for c in chunks:
        p = parents[c.parent_index]
        assert p.section == c.section and c.text in p.text
        assert p.n_words <= 400 + 160


def test_text_under_front_matter_is_kept_as_unsectioned():
    blocks = make([
        (1, "title", "Front matter", "A Big Title For A Paper"),
        (1, "authors", "Front matter", "Some Author, Another Author"),
        (1, "paragraph", "Front matter", para(80, "survey")),
        (2, "paragraph", "Front matter", para(80, "surveyb")),
    ])
    _, chunks, stats = chunk_blocks(blocks, target_words=100, max_words=160, min_words=20)
    assert chunks and all(c.section == "Unsectioned" for c in chunks)
    assert "Big Title" not in " ".join(c.text for c in chunks)
    assert stats["unsectioned_blocks"] == 2
