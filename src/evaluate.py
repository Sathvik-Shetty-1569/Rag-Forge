"""
evaluate.py: retrieval ablation for RAG-Forge.

Runs the same questions through five retrieval setups and reports how often
the retrieved context contains the evidence needed to answer. Needs no LLM
or API key, so results are free to reproduce.

Usage (from the project root):  python src/evaluate.py
"""

import json
from pathlib import Path

from ingest import ingest_papers, PAPERS_DIR
from retriever import Retriever, CANDIDATE_K, RERANK_TOP_K

DATASET = Path("data/retrieval_eval.json")

# name: (use BM25 + RRF, rerank, return parent chunks)
CONFIGS = {
    "Dense only (baseline)":       (False, False, False),
    "Dense + parents":             (False, False, True),
    "Hybrid + parents":            (True,  False, True),
    "Hybrid + rerank":             (True,  True,  False),
    "Hybrid + rerank + parents":   (True,  True,  True),
}


def retrieve(r: Retriever, question: str, hybrid: bool,
             rerank: bool, parents: bool) -> list[str]:
    results = r._dense_retrieve(question, k=CANDIDATE_K)
    if hybrid:
        results = r._reciprocal_rank_fusion(
            results, r._bm25_retrieve(question, k=CANDIDATE_K))
    results = results[:CANDIDATE_K]

    if rerank:
        scores = r.cross_encoder.predict([(question, t) for _, t, _ in results])
        order = sorted(range(len(results)), key=lambda i: scores[i], reverse=True)
        results = [results[i] for i in order]
    results = results[:RERANK_TOP_K]

    if not parents:
        return [t for _, t, _ in results]
    pids = dict.fromkeys(pid for _, _, pid in results)  # ordered, unique
    return [r.parent_store[pid] for pid in pids if pid in r.parent_store]


def evidence_found(context: list[str], evidence: list[str]) -> bool:
    joined = " ".join(context).lower()
    return all(term.lower() in joined for term in evidence)


def main():
    items = json.loads(DATASET.read_text(encoding="utf-8"))
    retriever = Retriever(ingest_papers(PAPERS_DIR))

    rows, misses = [], {}
    for name, flags in CONFIGS.items():
        hits, chars, misses[name] = 0, 0, []
        for item in items:
            context = retrieve(retriever, item["question"], *flags)
            chars += sum(len(c) for c in context)
            if evidence_found(context, item["evidence"]):
                hits += 1
            else:
                misses[name].append(item["question"])
        rows.append((name, hits, chars // len(items)))

    print(f"\n| Setup | Evidence retrieved (of {len(items)}) | Avg context (chars) |")
    print("|---|---|---|")
    for name, hits, chars in rows:
        print(f"| {name} | {hits} | {chars} |")
    for name, questions in misses.items():
        print(f"\nMissed by {name}: {questions}")


if __name__ == "__main__":
    main()
