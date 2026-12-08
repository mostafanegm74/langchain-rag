"""Measure retrieval on the same 35 labelled questions as the TF-IDF project.

    python -m lcrag.evaluate --embeddings hashing   # no model, runs in CI
    python -m lcrag.evaluate --embeddings hf        # sentence-transformers (downloads ~470 MB once)
    python -m lcrag.evaluate --embeddings hf --store pinecone

A question counts as a hit at k when its gold phrase appears in one of the top-k passages.
Out-of-scope questions measure abstention: the top score should be lower for them than for
answerable questions (abstain AUC), and we suggest a min-score threshold from the data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .ingest import data_dir, load_documents
from .normalize import normalize
from .store import build_embeddings, build_vector_store

REPORTS = Path(__file__).resolve().parents[2] / "reports"


def load_questions(path: Path | None = None) -> list[dict]:
    path = path or data_dir() / "eval" / "questions.jsonl"
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def auc(pos: list[float], neg: list[float]) -> float:
    """Probability that a random answerable question scores above a random out-of-scope one."""
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def suggest_min_score(pos: list[float], neg: list[float]) -> float | None:
    """Midpoint between the best out-of-scope score and the worst answerable score, if they separate."""
    if pos and neg and min(pos) > max(neg):
        return round((min(pos) + max(neg)) / 2, 3)
    return None


def evaluate(store, questions: list[dict], k: int = 3) -> dict:
    rows, pos, neg = [], [], []
    for q in questions:
        hits = store.similarity_search_with_score(q["question"], k=k)
        top = float(hits[0][1]) if hits else 0.0
        if q["type"] == "out_of_scope":
            neg.append(top)
            continue
        pos.append(top)
        gold = normalize(q["gold"])
        rank = next((i + 1 for i, (d, _) in enumerate(hits) if gold in normalize(d.page_content)), None)
        rows.append({"id": q["id"], "type": q["type"], "lang": q["lang"], "rank": rank, "top_score": round(top, 3)})

    def rate(rs, cond):
        return round(sum(cond(r) for r in rs) / len(rs), 3) if rs else 0.0

    by_type = {t: rate([r for r in rows if r["type"] == t], lambda r: r["rank"] is not None and r["rank"] <= 3)
               for t in sorted({r["type"] for r in rows})}  # fmt: skip
    return {
        "n_questions": len(questions),
        "answerable": len(rows),
        "out_of_scope": len(neg),
        "hit@1": rate(rows, lambda r: r["rank"] == 1),
        "hit@3": rate(rows, lambda r: r["rank"] is not None and r["rank"] <= 3),
        "mrr": round(sum(1 / r["rank"] for r in rows if r["rank"]) / len(rows), 3) if rows else 0.0,
        "by_type_hit@3": by_type,
        "abstain_auc": round(auc(pos, neg), 3),
        "suggested_min_score": suggest_min_score(pos, neg),
        "misses": [r for r in rows if r["rank"] != 1],
    }


def comparison_table(label: str, result: dict, baseline: dict) -> str:
    rows = [
        ("TF-IDF hybrid (rag-docs-qa)", baseline),
        (label, result),
    ]
    lines = ["| Retriever | Hit@1 | Hit@3 | MRR | Abstain AUC |", "|---|---|---|---|---|"]
    for name, r in rows:
        lines.append(f"| {name} | {r['hit@1']:.2f} | {r['hit@3']:.2f} | {r['mrr']:.2f} | {r['abstain_auc']:.2f} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings", choices=["hashing", "hf"], default="hashing")
    parser.add_argument("--store", choices=["memory", "pinecone"], default="memory")
    parser.add_argument("--retriever", choices=["dense", "hybrid"], default="dense")
    parser.add_argument("--model", default=None, help="Hugging Face model name (with --embeddings hf)")
    args = parser.parse_args(argv)

    try:
        embeddings = build_embeddings(args.embeddings, args.model)
        docs = load_documents()
        store = build_vector_store(docs, embeddings, args.store, retriever=args.retriever)
    except (ImportError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")

    result = evaluate(store, load_questions())
    result.update(
        {
            "embeddings": args.embeddings,
            "model": args.model,
            "retriever": args.retriever,
            "store": args.store,
            "n_chunks": len(docs),
        }
    )
    baseline = json.loads((data_dir() / "baseline_tfidf.json").read_text(encoding="utf-8"))

    REPORTS.mkdir(exist_ok=True)
    tag = (args.model or "").split("/")[-1]
    out = REPORTS / ("_".join(x for x in ["eval", args.embeddings, tag, args.retriever, args.store] if x) + ".json")
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    label = f"LangChain {args.retriever} + {args.embeddings} {tag} ({args.store})".replace("  ", " ")
    print(f"{len(docs)} chunks, {result['answerable']} answerable + {result['out_of_scope']} out-of-scope questions\n")
    print(comparison_table(label, result, baseline))
    print(f"\nHit@3 by type: {result['by_type_hit@3']}  suggested min score: {result['suggested_min_score']}")
    print(f"Report: {out.relative_to(out.parents[1])}")


if __name__ == "__main__":
    main()
