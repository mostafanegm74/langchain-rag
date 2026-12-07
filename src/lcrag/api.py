"""FastAPI service: POST /ask returns an answer (or an abstention) with its sources."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .chain import RagChain, build_llm
from .ingest import load_documents
from .store import build_embeddings, build_vector_store

DEFAULT_MIN_SCORE = {"hashing": 0.10, "hf": 0.35}

app = FastAPI(title="langchain-rag", version="0.1.0")


@lru_cache(maxsize=1)
def get_chain() -> RagChain:
    kind = os.getenv("LCRAG_EMBEDDINGS", "hashing").lower()
    store = build_vector_store(load_documents(), build_embeddings(kind))
    min_score = float(os.getenv("LCRAG_MIN_SCORE") or DEFAULT_MIN_SCORE.get(kind, 0.35))
    return RagChain(store, llm=build_llm(), min_score=min_score)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


@app.get("/health")
def health() -> dict[str, Any]:
    chain = get_chain()
    return {
        "status": "ok",
        "embeddings": os.getenv("LCRAG_EMBEDDINGS", "hashing"),
        "vector_store": os.getenv("LCRAG_VECTOR_STORE", "memory"),
        "llm": chain.generate is not None,
        "min_score": chain.min_score,
    }


@app.post("/ask")
def ask(req: AskRequest) -> dict[str, Any]:
    a = get_chain().ask(req.question)
    return {"answer": a.answer, "answered": a.answered, "mode": a.mode, "sources": a.sources}
