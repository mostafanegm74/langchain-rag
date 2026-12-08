import math

import pytest

from lcrag.store import HashingEmbeddings, build_embeddings, build_vector_store


def test_documents_are_split_by_section_with_metadata(docs):
    assert len(docs) == 48
    langs = {d.metadata["lang"] for d in docs}
    assert langs == {"en", "ar"}
    d = next(d for d in docs if d.metadata["source"] == "remote_work.en")
    assert d.metadata["section"] and d.page_content.startswith(d.metadata["title"])
    assert all(len(d.page_content) < 900 for d in docs)


def test_hashing_embeddings_are_deterministic_and_normalised():
    e = HashingEmbeddings(dim=256)
    a, b = e.embed_query("annual leave days"), e.embed_query("annual leave days")
    assert a == b and math.isclose(sum(x * x for x in a), 1.0, rel_tol=1e-5)
    assert e.embed_query("the of is") == [0.0] * 256  # only stopwords -> zero vector


def test_hashing_embeddings_normalise_arabic_spelling():
    e = HashingEmbeddings()
    assert e.embed_query("إجازة") == e.embed_query("اجازه")


def test_retrieval_finds_the_right_policy(store):
    top = store.similarity_search("How many remote days per week are allowed?", k=1)[0]
    assert top.metadata["source"] == "remote_work.en"
    top = store.similarity_search("كم يوم إجازة سنوية؟", k=1)[0]
    assert top.metadata["source"] == "annual_leave.ar"


def test_factory_errors_are_clear(docs, monkeypatch):
    with pytest.raises(ValueError):
        build_embeddings("word2vec")
    with pytest.raises(ValueError):
        build_vector_store(docs, HashingEmbeddings(), "chroma")
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="PINECONE_API_KEY"):
        build_vector_store(docs, HashingEmbeddings(), "pinecone")


def test_hf_embeddings_need_the_extra(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "langchain_huggingface":
            raise ImportError("not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match=r"\.\[hf\]"):
        build_embeddings("hf")


def test_hybrid_retriever_finds_exact_terms(docs):
    from lcrag.hybrid import HybridStore

    store = build_vector_store(docs, HashingEmbeddings(), "memory", retriever="hybrid")
    assert isinstance(store, HybridStore)
    hits = store.similarity_search_with_score("How many remote days per week are allowed?", k=3)
    assert len(hits) == 3
    assert "remote" in hits[0][0].metadata["source"]
    assert hits[0][1] >= hits[1][1] or hits[1][1] == 0.0


def test_unknown_retriever_rejected(docs):
    with pytest.raises(ValueError):
        build_vector_store(docs, HashingEmbeddings(), "memory", retriever="sparse")
