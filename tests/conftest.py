import pytest

from lcrag.ingest import load_documents
from lcrag.store import HashingEmbeddings, build_vector_store


@pytest.fixture(scope="session")
def docs():
    return load_documents()


@pytest.fixture(scope="session")
def store(docs):
    return build_vector_store(docs, HashingEmbeddings(), "memory")
