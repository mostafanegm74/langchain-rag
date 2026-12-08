# langchain-rag

[![CI](https://github.com/mostafanegm74/langchain-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/mostafanegm74/langchain-rag/actions/workflows/ci.yml)

Arabic and English document Q&A built with **LangChain**, **Hugging Face embeddings** and **Pinecone**, measured on the same 35 labelled questions as my TF-IDF project [rag-docs-qa](https://github.com/mostafanegm74/rag-docs-qa), so the two approaches can be compared with numbers instead of opinions.

The documents are fictional HR policies of a made-up company (12 files, Arabic and English).

## What it shows

- **LangChain pipeline**: `MarkdownHeaderTextSplitter` + `RecursiveCharacterTextSplitter`, a `VectorStore` retriever with scores, and an LCEL chain (`prompt | ChatAnthropic | StrOutputParser`) that answers only from cited passages.
- **Swappable parts** chosen by environment variables:
  - embeddings: Hugging Face `paraphrase-multilingual-MiniLM-L12-v2` (`hf`) or a no-model hashing baseline (`hashing`);
  - vector store: LangChain `InMemoryVectorStore` (`memory`) or a **Pinecone** serverless index (`pinecone`, created on first run, idempotent upserts).
- **Abstention**: if the best passage scores below a threshold, it says it could not find the answer (in the question's language) instead of guessing.
- **Evaluation**: Hit@1, Hit@3, MRR and abstention AUC, printed next to the TF-IDF baseline, plus a suggested threshold from the data.
- **Runs without keys or downloads**: the hashing embeddings make tests and CI self-contained.

## Results

Same 48 chunks, 31 answerable questions (direct and paraphrased, Arabic and English, including Egyptian dialect) and 4 out-of-scope questions.

| Retriever | Hit@1 | Hit@3 | MRR | Abstain AUC |
|---|---|---|---|---|
| TF-IDF hybrid ([rag-docs-qa](https://github.com/mostafanegm74/rag-docs-qa)) | 0.90 | 1.00 | 0.95 | 1.00 |
| LangChain + hashing embeddings (no model) | 0.87 | 1.00 | 0.93 | 0.95 |
| LangChain + Hugging Face multilingual embeddings | 0.52 | 0.87 | 0.68 | 1.00 |
| ... + Pinecone | not measured yet | | | |

Honest notes:
- **Dense embeddings lost to TF-IDF here.** The small multilingual MiniLM model ranks the right chunk first only about half the time on this corpus (Hit@1 0.52), while keyword matching gets 0.90. The questions share exact terms with the documents and the corpus is small, so lexical retrieval wins; the dense model still separates out-of-scope questions perfectly (AUC 1.00). The next step is hybrid retrieval (BM25 + embeddings) or a stronger multilingual model such as `multilingual-e5`.
- The Hugging Face row is produced by the `Eval (Hugging Face embeddings)` GitHub Actions workflow; the report is in `reports/eval_hf_memory.json`. The Pinecone row needs an API key and is not measured yet.
- The hashing baseline is lexical, so it mostly confirms the pipeline and the evaluation work; it is not expected to beat TF-IDF.
- 35 self-written questions over fictional documents show the method, not production accuracy.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q                                            # 14 tests
python -m lcrag.evaluate --embeddings hashing        # offline baseline
```

Real embeddings and Pinecone:

```bash
pip install -e ".[hf,pinecone,llm]"
python -m lcrag.evaluate --embeddings hf                     # downloads the model once (~470 MB)
export PINECONE_API_KEY=...                                  # Windows: set PINECONE_API_KEY=...
python -m lcrag.evaluate --embeddings hf --store pinecone
```

Run the API (`cp .env.example .env` and set what you need):

```bash
uvicorn lcrag.api:app --reload      # http://localhost:8000/docs
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "How many remote days per week are allowed?"}'
```

The response contains `answer`, `answered`, `mode` (`llm`, `extractive` or `abstained`) and the scored `sources`. With `ANTHROPIC_API_KEY` set, Claude writes the answer from the passages; without it the best passage is returned.

After switching to Hugging Face embeddings, set `LCRAG_MIN_SCORE` to the "suggested min score" printed by the evaluation, because similarity scales differ between embedding models.

## Project layout

```
src/lcrag/
  ingest.py     markdown -> LangChain Documents (section split + windows, metadata)
  store.py      embeddings (hf | hashing) and vector stores (memory | pinecone)
  chain.py      retrieval, abstention, LCEL answer chain
  evaluate.py   35-question benchmark and comparison with the TF-IDF baseline
  api.py        FastAPI: /ask, /health
data/           documents, labelled questions, baseline numbers from rag-docs-qa
tests/          14 tests (ingestion, embeddings, retrieval, abstention, chain with a fake LLM, API)
```

## Docker

```bash
docker build -t langchain-rag .
docker run -p 8000:8000 --env-file .env langchain-rag
```

## License

MIT
