import json

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app import models, models_chunks  # noqa: F401  (register tables)
from app.db import Base
from app.models import Document, DocumentMeta, ParsedBlock
from app.models_chunks import Chunk
from app.services.chunker import active_document_ids, rebuild_all_chunks
from app.services.evaluation import SYSTEMS, load_queries, run_eval
from app.services.indexer import SearchError, build_index
from app.services.ml_models import HashingEmbedder
from app.services.search import Filters, SearchEngine

DENSE_TEXT = ("Dense retrieval encodes questions and passages with two separate encoders. Training uses in-batch negatives "
              "so every other passage in the batch acts as a negative example, and similarity is the dot product. ") * 3
LATE_TEXT = ("Late interaction keeps one vector per token and scores a document with the MaxSim operator, summing the best "
             "match of every query token. Vectors are stored in an index for fast search. ") * 3
OTHER_TEXT = ("Evaluation of generation measures faithfulness of the answer to the context and the relevance of the context. "
              "A small annotated dataset checks the metrics against people. ") * 3


class FakeReranker:
    def score(self, query, texts):
        return [float(i) for i in range(len(texts))]  # last candidate wins


@pytest.fixture()
def factory(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 't.db'}")
    Base.metadata.create_all(engine)
    Session = sessionmaker(engine, autoflush=False)
    with Session() as s:
        def add_doc(filename, title, version, sections, name_key=None):
            d = Document(sha256=f"{filename}{version}".ljust(64, "0")[:64], filename=filename,
                         name_key=name_key or filename.lower(), version=version, size_bytes=1,
                         storage_path="x", status="parsed")
            s.add(d)
            s.flush()
            s.add(DocumentMeta(document_id=d.id, title=title, authors="", num_pages=3, parser_version="t"))
            idx = 0
            for page, section, text in sections:
                s.add(ParsedBlock(document_id=d.id, page=page, block_index=idx, kind="heading", section=section,
                                  text=section, bbox="0,0,1,1"))
                idx += 1
                s.add(ParsedBlock(document_id=d.id, page=page, block_index=idx, kind="paragraph", section=section,
                                  text=text, bbox="10,10,300,200"))
                idx += 1
            return d

        add_doc("arxiv_1111.0001.pdf", "Dense passage retrieval", 1, [(1, "Method", DENSE_TEXT), (2, "Results", DENSE_TEXT + " Results table.")])
        add_doc("arxiv_1111.0002.pdf", "Late interaction ranking", 1, [(1, "Method", LATE_TEXT), (3, "Setup", LATE_TEXT)])
        add_doc("arxiv_1111.0003.pdf", "Evaluating generation", 1, [(2, "Metrics", OTHER_TEXT)])
        add_doc("Papers.pdf", "Old version", 1, [(1, "Body", "oldversionmarker " * 40 + "text.")], name_key="papers.pdf")
        add_doc("Papers.pdf", "New version", 2, [(1, "Body", "newversionmarker " * 40 + "text.")], name_key="papers.pdf")
        s.commit()
    return Session


@pytest.fixture()
def built(factory, tmp_path):
    with factory() as s:
        rebuild_all_chunks(s)
    emb = HashingEmbedder()
    meta = build_index(factory, emb, index_dir=tmp_path / "index", log=lambda *_: None)
    engine = SearchEngine.from_db(factory, index_dir=tmp_path / "index", embedder=emb, reranker=FakeReranker())
    return engine, meta, factory, tmp_path


def test_only_newest_version_is_active(factory):
    with factory() as s:
        ids = active_document_ids(s)
        names = [s.get(DocumentMeta, i).title for i in ids]
    assert "New version" in names and "Old version" not in names


def test_chunks_carry_citation_data(built):
    engine, meta, factory, _ = built
    assert meta["n_chunks"] == len(engine.records) > 0
    with factory() as s:
        chunk = s.execute(select(Chunk).where(Chunk.section == "Results")).scalars().first()
        assert chunk.page_start == 2 and json.loads(chunk.bboxes)[0]["bbox"] == [10.0, 10.0, 300.0, 200.0]
        assert chunk.parent_id is not None


def test_bm25_dense_hybrid_find_the_right_paper(built):
    engine = built[0]
    assert engine.search("in-batch negatives dot product", mode="bm25", k=3)[0].title == "Dense passage retrieval"
    assert engine.search("MaxSim late interaction", mode="dense", k=3)[0].title == "Late interaction ranking"
    hybrid = engine.search("faithfulness of the answer", mode="hybrid", k=3)
    assert hybrid[0].title == "Evaluating generation"
    assert "rrf" in hybrid[0].scores and "bm25_rank" in hybrid[0].scores and "dense_rank" in hybrid[0].scores
    assert [h.rank for h in hybrid] == [1, 2, 3][:len(hybrid)]


def test_superseded_version_is_not_searchable(built):
    engine = built[0]
    assert engine.search("oldversionmarker", mode="bm25") == []
    assert engine.search("newversionmarker", mode="bm25")[0].title == "New version"


def test_filters(built):
    engine = built[0]
    docs = {r.title: r.document_id for r in engine.records}
    only = engine.search("retrieval", mode="hybrid", k=20, filters=Filters(doc_ids={docs["Late interaction ranking"]}))
    assert only and {h.document_id for h in only} == {docs["Late interaction ranking"]}
    sec = engine.search("retrieval", mode="dense", k=20, filters=Filters(section_contains="results"))
    assert sec and all("results" in h.section.lower() for h in sec)
    pages = engine.search("retrieval", mode="dense", k=20, filters=Filters(page_min=3))
    assert pages and all(h.page_end >= 3 for h in pages)
    assert engine.search("retrieval", mode="hybrid", filters=Filters(doc_ids={99999})) == []


def test_rerank_reorders_the_candidate_pool(built):
    engine = built[0]
    plain = engine.search("retrieval vectors", mode="hybrid", k=4, rerank=False, candidates=10)
    pool = engine.search("retrieval vectors", mode="hybrid", k=4, rerank=False, candidates=10, rerank_top_n=4)
    reranked = engine.search("retrieval vectors", mode="hybrid", k=4, rerank=True, candidates=10, rerank_top_n=4)
    assert [h.chunk_id for h in reranked] == [h.chunk_id for h in reversed(pool)]
    assert "rerank" in reranked[0].scores and plain


def test_bad_input_gives_friendly_errors(built):
    engine = built[0]
    with pytest.raises(SearchError):
        engine.search("   ")
    with pytest.raises(SearchError):
        engine.search("x", mode="nope")
    assert engine.search("the of and", mode="bm25") == []  # only stop-words


def test_stale_index_is_detected_and_vectors_are_reused(factory, tmp_path):
    with factory() as s:
        rebuild_all_chunks(s)
    emb = HashingEmbedder()
    idx = tmp_path / "index"
    first = build_index(factory, emb, index_dir=idx, log=lambda *_: None)
    with factory() as s:
        rebuild_all_chunks(s)  # new chunk ids, same text
    with pytest.raises(SearchError):
        SearchEngine.from_db(factory, index_dir=idx, embedder=emb)
    second = build_index(factory, emb, index_dir=idx, log=lambda *_: None)
    assert second["vectors_encoded"] == 0 and second["vectors_reused"] == first["n_chunks"]
    SearchEngine.from_db(factory, index_dir=idx, embedder=emb)
    with pytest.raises(SearchError):
        SearchEngine.from_db(factory, index_dir=tmp_path / "missing")


def test_run_eval_end_to_end(built):
    engine = built[0]
    queries = [
        {"id": "a", "query": "how are negatives chosen in training", "papers": ["1111.0001"], "evidence": ["in batch negatives"]},
        {"id": "b", "query": "per-token vectors scored by best match", "papers": ["1111.0002"], "evidence": ["maxsim"]},
        {"id": "m", "query": "dot product versus maxsim", "papers": ["1111.0001", "1111.0002"], "evidence": ["dot product", "maxsim"]},
        {"id": "bad", "query": "nothing here", "papers": ["9999.9999"], "evidence": []},
    ]
    res = run_eval(engine, queries, list(SYSTEMS), k=10, candidates=20, rerank_top_n=10, log=lambda *_: None)
    assert res["n_queries_used"] == 3 and res["n_queries_skipped"] == 1
    assert set(res["systems"]) == set(SYSTEMS)
    bm = res["systems"]["bm25"]["aggregate"]
    assert bm["hit@5"] == 1.0 and 0 < bm["mrr@10"] <= 1.0
    assert res["systems"]["hybrid"]["aggregate"]["doc_coverage@10"] == 1.0
    assert res["systems"]["bm25"]["aggregate"]["latency_ms"]["p95"] >= res["systems"]["bm25"]["aggregate"]["latency_ms"]["p50"]


def test_shipped_query_file_is_valid():
    qs = load_queries("eval/queries.jsonl")
    assert 30 <= len(qs) <= 50
    assert len({q["id"] for q in qs}) == len(qs)
    assert all(q["papers"] and q["evidence"] for q in qs)
