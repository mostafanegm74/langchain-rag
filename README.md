# langchain-rag

[![CI](https://github.com/mostafanegm74/langchain-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/mostafanegm74/langchain-rag/actions/workflows/ci.yml)

Arabic and English document Q&A built with **LangChain**, **Hugging Face embeddings** and **Pinecone**, measured on the same 35 labelled questions as my TF-IDF project [rag-docs-qa](https://github.com/mostafanegm74/rag-docs-qa), so the two approaches can be compared with numbers instead of opinions.

The documents are fictional HR policies of a made-up company (12 files, Arabic and English).

![Architecture](docs/architecture.png)

## What it shows

- **LangChain pipeline**: `MarkdownHeaderTextSplitter` + `RecursiveCharacterTextSplitter`, a `VectorStore` retriever with scores, and an LCEL chain (`prompt | ChatAnthropic | StrOutputParser`) that answers only from cited passages.
- **Swappable parts** chosen by environment variables:
  - embeddings: any Hugging Face model (`hf`; MiniLM, multilingual-E5, bge-m3 benchmarked) or a no-model hashing baseline (`hashing`);
  - retriever: dense vector search (`dense`) or **hybrid BM25 + embeddings with Reciprocal Rank Fusion** (`hybrid`);
  - vector store: LangChain `InMemoryVectorStore` (`memory`) or a **Pinecone** serverless index (`pinecone`, created on first run, idempotent upserts).
- **Abstention**: if the best passage scores below a threshold, it says it could not find the answer (in the question's language) instead of guessing.
- **Evaluation**: Hit@1, Hit@3, MRR and abstention AUC, printed next to the TF-IDF baseline, plus a suggested threshold from the data.
- **Runs without keys or downloads**: the hashing embeddings make tests and CI self-contained.

## Results

![Benchmark](docs/results.png)

Same 48 chunks, 31 answerable questions (direct and paraphrased, Arabic and English, including Egyptian dialect) and 4 out-of-scope questions.

| Retriever | Hit@1 | Hit@3 | MRR | Abstain AUC |
|---|---|---|---|---|
| TF-IDF hybrid ([rag-docs-qa](https://github.com/mostafanegm74/rag-docs-qa)) | 0.90 | 1.00 | 0.95 | 1.00 |
| Hashing embeddings, dense (no model) | 0.87 | 1.00 | 0.93 | 0.95 |
| MiniLM-L12 multilingual, dense | 0.52 | 0.87 | 0.68 | 1.00 |
| **MiniLM-L12 multilingual + BM25 hybrid (RRF)** | **0.97** | **1.00** | **0.98** | **1.00** |
| multilingual-e5-base, dense | 0.94 | 1.00 | 0.96 | 1.00 |
| bge-m3 + BM25 hybrid | 0.94 | 1.00 | 0.96 | 1.00 |
| **multilingual-e5-large, dense** | **1.00** | **1.00** | **1.00** | **1.00** |
| ... + Pinecone | not measured yet | | | |

Full results for every model x retriever: [`reports/eval_hf_summary.txt`](reports/eval_hf_summary.txt), produced by the `Eval (Hugging Face embeddings)` GitHub Actions workflow.

What the numbers say:
- **A small dense model alone is not enough.** MiniLM puts the right passage first only half the time; adding BM25 with Reciprocal Rank Fusion lifts Hit@1 from 0.52 to 0.97 with no extra model and no tuned weights.
- **Model choice matters more than the vector store.** E5 models (with their `query:` / `passage:` prefixes) reach 0.94-1.00 on their own.
- **Recommended setup:** `multilingual-e5-large` when accuracy matters most; MiniLM + hybrid when the service must be small and fast on CPU.
- Abstention separates answerable from out-of-scope questions almost perfectly (AUC 0.99-1.00). Each model needs its own threshold (MiniLM ~0.27, E5 ~0.78), printed as "suggested min score".
- 35 self-written questions over fictional documents show the method, not production accuracy; a perfect score here means "no misses on this set", not "never wrong".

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
python -m lcrag.evaluate --embeddings hf --retriever hybrid  # MiniLM + BM25 (downloads ~470 MB once)
python -m lcrag.evaluate --embeddings hf --model intfloat/multilingual-e5-large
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
  hybrid.py     BM25 over normalised Arabic/English + RRF fusion with the vector store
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
