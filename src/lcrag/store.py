"""Embeddings and vector stores, chosen by configuration.

Embeddings
  * "hf"       - HuggingFaceEmbeddings (sentence-transformers), multilingual by default.
  * "hashing"  - a tiny bag-of-words embedding with no model. It needs no download, so the
                 tests and CI run anywhere, and it gives a lexical baseline to compare against.
Vector stores
  * "memory"   - LangChain InMemoryVectorStore (cosine similarity).
  * "pinecone" - Pinecone serverless index via langchain-pinecone (needs PINECONE_API_KEY).
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Sequence

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore, VectorStore

from .normalize import STOPWORDS, normalize

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
_TOKEN = re.compile(r"\w+")


class HashingEmbeddings(Embeddings):
    """Hashed bag of words + character trigrams, L2-normalised. Deterministic, no model."""

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def _bucket(self, feature: str) -> int:
        return int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little") % self.dim

    def _embed(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in _TOKEN.findall(normalize(text)):
            if tok in STOPWORDS:
                continue
            vec[self._bucket("w:" + tok)] += 1.0
            padded = f"#{tok}#"
            for i in range(len(padded) - 2):
                vec[self._bucket("c:" + padded[i : i + 3])] += 0.3
        norm = np.linalg.norm(vec)
        return (vec / norm if norm else vec).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def build_embeddings(kind: str | None = None, model: str | None = None) -> Embeddings:
    kind = (kind or os.getenv("LCRAG_EMBEDDINGS", "hashing")).lower()
    if kind == "hashing":
        return HashingEmbeddings()
    if kind == "hf":
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError as exc:
            raise ImportError('Hugging Face embeddings need: pip install -e ".[hf]"') from exc
        name = model or os.getenv("LCRAG_EMBED_MODEL", DEFAULT_MODEL)
        # E5 models are trained with "query: " / "passage: " prefixes and lose accuracy without them.
        e5 = "e5" in name.lower()
        return HuggingFaceEmbeddings(
            model_name=name,
            encode_kwargs={"normalize_embeddings": True, **({"prompt": "passage: "} if e5 else {})},
            query_encode_kwargs={"normalize_embeddings": True, **({"prompt": "query: "} if e5 else {})},
        )
    raise ValueError(f"unknown embeddings '{kind}' (use 'hf' or 'hashing')")


def build_vector_store(
    docs: Sequence[Document],
    embeddings: Embeddings,
    kind: str | None = None,
    index_name: str | None = None,
    retriever: str | None = None,
) -> VectorStore:
    """retriever="hybrid" wraps the vector store with BM25 + Reciprocal Rank Fusion (see hybrid.py)."""
    retriever = (retriever or os.getenv("LCRAG_RETRIEVER", "dense")).lower()
    if retriever == "hybrid":
        from .hybrid import HybridStore

        return HybridStore(docs, build_vector_store(docs, embeddings, kind, index_name, "dense"))
    if retriever != "dense":
        raise ValueError(f"unknown retriever '{retriever}' (use 'dense' or 'hybrid')")
    kind = (kind or os.getenv("LCRAG_VECTOR_STORE", "memory")).lower()
    if kind == "memory":
        store = InMemoryVectorStore(embeddings)
        store.add_documents(list(docs))
        return store
    if kind == "pinecone":
        return _pinecone_store(docs, embeddings, index_name or os.getenv("LCRAG_PINECONE_INDEX", "lcrag-docs"))
    raise ValueError(f"unknown vector store '{kind}' (use 'memory' or 'pinecone')")


def _pinecone_store(docs: Sequence[Document], embeddings: Embeddings, index_name: str) -> VectorStore:
    if not os.getenv("PINECONE_API_KEY"):
        raise RuntimeError("Pinecone needs PINECONE_API_KEY (see .env.example)")
    try:
        from langchain_pinecone import PineconeVectorStore
        from pinecone import Pinecone, ServerlessSpec
    except ImportError as exc:
        raise ImportError('Pinecone needs: pip install -e ".[pinecone]"') from exc

    pc = Pinecone()
    dim = len(embeddings.embed_query("dimension probe"))
    if not pc.has_index(index_name):
        pc.create_index(
            name=index_name, dimension=dim, metric="cosine", spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
    store = PineconeVectorStore(index=pc.Index(index_name), embedding=embeddings)
    # Stable ids make re-ingestion an upsert instead of creating duplicates.
    ids = [f"{d.metadata['source']}#{i}" for i, d in enumerate(docs)]
    store.add_documents(list(docs), ids=ids)
    return store
