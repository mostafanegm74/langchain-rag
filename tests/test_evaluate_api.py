from fastapi.testclient import TestClient

from lcrag.evaluate import auc, evaluate, load_questions, main, suggest_min_score


def test_auc_and_threshold():
    assert auc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert auc([0.5], [0.5]) == 0.5
    assert suggest_min_score([0.4, 0.6], [0.1, 0.2]) == 0.3
    assert suggest_min_score([0.1], [0.2]) is None


def test_hashing_baseline_does_not_regress(store):
    r = evaluate(store, load_questions())
    assert r["answerable"] == 31 and r["out_of_scope"] == 4
    assert r["hit@3"] >= 0.95 and r["hit@1"] >= 0.8


def test_main_writes_report(tmp_path, monkeypatch, capsys):
    import lcrag.evaluate as ev

    monkeypatch.setattr(ev, "REPORTS", tmp_path)
    main(["--embeddings", "hashing"])
    assert (tmp_path / "eval_hashing_dense_memory.json").exists()
    assert "TF-IDF hybrid (rag-docs-qa)" in capsys.readouterr().out


def test_api(monkeypatch):
    monkeypatch.setenv("LCRAG_EMBEDDINGS", "hashing")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    from lcrag.api import app, get_chain

    get_chain.cache_clear()
    client = TestClient(app)
    assert client.get("/health").json()["min_score"] == 0.10
    body = client.post("/ask", json={"question": "How many remote days per week are allowed?"}).json()
    assert body["answered"] and body["sources"][0]["source"] == "remote_work.en"
    assert client.post("/ask", json={"question": "What is the capital of France?"}).json()["answered"] is False
    assert client.post("/ask", json={"question": ""}).status_code == 422
