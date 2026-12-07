"""Retrieve, decide whether to answer, then answer with an LCEL chain (or extractively)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import VectorStore

NOT_FOUND = {
    "en": "I couldn't find this in the documents.",
    "ar": "لم أجد إجابة لهذا السؤال في المستندات.",
}

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer questions about company policies using ONLY the numbered passages. "
            "Cite passages like [1]. If the passages do not contain the answer, say you could not find it. "
            "Answer in the language of the question.",
        ),
        ("human", "Passages:\n{context}\n\nQuestion: {question}"),
    ]
)


def is_arabic(text: str) -> bool:
    return any("؀" <= ch <= "ۿ" for ch in text)


@dataclass
class Answer:
    answer: str
    answered: bool
    mode: str  # "llm" | "extractive" | "abstained"
    sources: list[dict[str, Any]] = field(default_factory=list)


class RagChain:
    def __init__(
        self, store: VectorStore, llm: BaseChatModel | None = None, k: int = 3, min_score: float | None = None
    ) -> None:
        self.store = store
        self.k = k
        self.min_score = 0.10 if min_score is None else min_score
        self.generate = (PROMPT | llm | StrOutputParser()) if llm is not None else None

    def retrieve(self, question: str) -> list[tuple[Any, float]]:
        return self.store.similarity_search_with_score(question, k=self.k)

    def ask(self, question: str) -> Answer:
        hits = self.retrieve(question)
        sources = [
            {"source": d.metadata["source"], "section": d.metadata.get("section", ""), "score": round(float(s), 3),
             "text": d.page_content}
            for d, s in hits
        ]  # fmt: skip
        if not hits or hits[0][1] < self.min_score:
            return Answer(NOT_FOUND["ar" if is_arabic(question) else "en"], False, "abstained", sources)
        if self.generate is None:
            return Answer(hits[0][0].page_content, True, "extractive", sources)
        context = "\n\n".join(f"[{i + 1}] ({h['source']}) {h['text']}" for i, h in enumerate(sources))
        return Answer(self.generate.invoke({"context": context, "question": question}), True, "llm", sources)


def build_llm() -> BaseChatModel | None:
    if not os.getenv("ANTHROPIC_API_KEY"):
        return None
    try:
        from langchain_anthropic import ChatAnthropic
    except ImportError:
        return None
    return ChatAnthropic(model=os.getenv("LCRAG_MODEL", "claude-sonnet-4-5"), max_tokens=512, temperature=0)
