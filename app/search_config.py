"""Phase 5 settings. Every value can be overridden in .env (e.g. RERANK_MODEL=BAAI/bge-reranker-base)."""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from .config import settings


class SearchSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # bge models like short queries to start with this sentence (documents get no prefix)
    query_prefix: str = "Represent this sentence for searching relevant passages: "

    # chunk sizes are in WORDS (1 word is roughly 1.3 tokens); build_index reports the real token counts
    chunk_target_words: int = 180
    chunk_max_words: int = 260
    chunk_min_words: int = 60
    parent_max_words: int = 650

    rrf_k: int = 60  # the usual constant from the RRF paper
    candidates: int = 50  # how many results each retriever hands to the fusion step
    rerank_top_n: int = 30  # how many fused results the cross-encoder re-scores

    @property
    def index_dir(self) -> Path:
        return settings.data_dir / "index"


search_settings = SearchSettings()
