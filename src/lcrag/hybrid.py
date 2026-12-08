"""Hybrid retrieval: BM25 (keywords) + dense embeddings, fused with Reciprocal Rank Fusion.

Dense embeddings understand paraphrases; BM25 nails exact terms, numbers and names. RRF combines
the two rankings without tuning weights: score(d) = sum over retrievers of 1 / (k + rank(d)),
with the standard k = 60. Abstention still uses the dense cosine score of the fused top passage,
because RRF scores are rank-based and not comparable across questions.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from .normalize import STOPWORDS, normalize

_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(normalize(text)) if t not in STOPWORDS]


class BM25:
    """Okapi BM25 over normalised Arabic/English tokens (k1=1.5, b=0.75)."""

    def __init__(self, docs: Sequence[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = list(docs)
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d.page_content)) for d in self.docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg = sum(self.lens) / len(self.lens) if self.lens else 0.0
        df = Counter(t for tf in self.tfs for t in tf)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, length in zip(self.tfs, self.lens, strict=True):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / self.avg))
            out.append(s)
        return out


class HybridStore:
    """Duck-types the part of a LangChain VectorStore that the chain and evaluation use."""

    def __init__(self, docs: Sequence[Document], dense: VectorStore, rrf_k: int = 60, depth: int = 20) -> None:
        self.docs = list(docs)
        self.dense = dense
        self.bm25 = BM25(self.docs)
        self.rrf_k, self.depth = rrf_k, depth

    def similarity_search_with_score(self, query: str, k: int = 4) -> list[tuple[Document, float]]:
        dense_hits = self.dense.similarity_search_with_score(query, k=min(self.depth, len(self.docs)))
        cosine = {d.page_content: float(s) for d, s in dense_hits}
        fused: dict[str, float] = {}
        by_text = {d.page_content: d for d in self.docs}
        for rank, (d, _) in enumerate(dense_hits, start=1):
            fused[d.page_content] = fused.get(d.page_content, 0.0) + 1 / (self.rrf_k + rank)
        bm = self.bm25.scores(query)
        order = sorted((i for i, s in enumerate(bm) if s > 0), key=lambda i: -bm[i])[: self.depth]
        for rank, i in enumerate(order, start=1):
            text = self.docs[i].page_content
            fused[text] = fused.get(text, 0.0) + 1 / (self.rrf_k + rank)
        top = sorted(fused, key=lambda t: -fused[t])[:k]
        # Report the dense cosine (0 if the passage was found by BM25 only) so abstention keeps one scale.
        top_cos = cosine.get(top[0], 0.0) if top else 0.0
        return [(by_text[t], cosine.get(t, top_cos) if i == 0 else cosine.get(t, 0.0)) for i, t in enumerate(top)]

    def similarity_search(self, query: str, k: int = 4) -> list[Document]:
        return [d for d, _ in self.similarity_search_with_score(query, k)]
