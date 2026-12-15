"""Thin wrappers around the two ML models, so the rest of the code never touches sentence-transformers directly."""
from __future__ import annotations

import logging
import os
import re
import zlib

import numpy as np

from ..search_config import search_settings

HASHING_NAME = "hashing-test-embedder"


class HashingEmbedder:
    """Word-hashing stand-in used ONLY for tests and offline smoke runs. It is not a real embedding model."""

    name = HASHING_NAME

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        toks = re.findall(r"[^\W_]+", text.lower())
        feats = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
        v = np.zeros(self.dim, dtype=np.float32)
        for f in feats:
            h = zlib.crc32(f.encode("utf-8"))
            v[h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        n = float(np.linalg.norm(v))
        return v / n if n else v

    def encode_docs(self, texts, show_progress: bool = False) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if len(texts) else np.zeros((0, self.dim), np.float32)

    def encode_queries(self, texts) -> np.ndarray:
        return self.encode_docs(texts)

    def token_lengths(self, texts):
        return None


class BgeEmbedder:
    """bge-small-en-v1.5 (or any sentence-transformers model) on CPU, vectors normalised to length 1."""

    def __init__(self, name: str | None = None, batch_size: int = 32):
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from sentence_transformers import SentenceTransformer

        self.name = name or search_settings.embed_model
        self.batch_size = batch_size
        self.query_prefix = search_settings.query_prefix
        self.model = SentenceTransformer(self.name, device="cpu")

    def encode_docs(self, texts, show_progress: bool = True) -> np.ndarray:
        vecs = self.model.encode(list(texts), batch_size=self.batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=show_progress)
        return np.asarray(vecs, dtype=np.float32)

    def encode_queries(self, texts) -> np.ndarray:
        prefixed = [self.query_prefix + t for t in texts]
        return self.encode_docs(prefixed, show_progress=False)

    def token_lengths(self, texts):
        """Real token counts, to see how many chunks the model would cut off. None if unavailable."""
        try:
            logging.getLogger("transformers.tokenization_utils_base").setLevel(logging.ERROR)
            enc = self.model.tokenizer(list(texts), add_special_tokens=True, truncation=False)
            return [len(ids) for ids in enc["input_ids"]]
        except Exception:
            return None


class CrossEncoderReranker:
    """ms-marco MiniLM cross-encoder: reads (query, passage) together and gives one relevance score."""

    def __init__(self, name: str | None = None, batch_size: int = 16):
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from sentence_transformers import CrossEncoder

        self.name = name or search_settings.rerank_model
        self.batch_size = batch_size
        self.model = CrossEncoder(self.name, device="cpu", max_length=512)

    def score(self, query: str, texts) -> list[float]:
        if not len(texts):
            return []
        pairs = [(query, t) for t in texts]
        out = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        return [float(x) for x in np.asarray(out).reshape(-1)]


def make_embedder(name: str | None = None):
    name = name or search_settings.embed_model
    if name == HASHING_NAME or name == "hashing":
        return HashingEmbedder()
    return BgeEmbedder(name)
