"""Evaluation harness: retrieval hit-rate, MRR, answer accuracy, groundedness, and hallucination rate.

Usage (from backend/):
    python -m eval.run_eval                       # offline providers, in-memory store
    OPENAI_API_KEY=... python -m eval.run_eval    # real embeddings + LLM
    python -m eval.run_eval --min-hit-rate 0.9 --max-hallucination 0.1   # fail (exit 1) below thresholds

Each labeled question names the document that should be retrieved and phrases the answer must contain;
questions with `expected_source: null` are unanswerable and the assistant must abstain.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from app.cache import MemoryCache
from app.config import Settings
from app.grounding import check_grounding, is_no_answer
from app.services import build_services
from app.store import MemoryStore

ROOT = Path(__file__).resolve().parent.parent


def evaluate(dataset_path: Path, docs_dir: Path, k: int, settings: Settings) -> dict:
    services = build_services(settings, store=MemoryStore(), cache=MemoryCache())
    services.seed(docs_dir)
    rows = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    results = []
    for row in rows:
        start = time.perf_counter()
        sources, _ = services.retriever.retrieve(row["question"], k)
        answer = "".join(services.generator.stream(row["question"], sources, [])).strip()
        latency = (time.perf_counter() - start) * 1000
        grounding = check_grounding(answer, sources)
        names = [s.chunk.source for s in sources]
        expected = row["expected_source"]
        abstained = is_no_answer(answer)

        if expected:
            rank = names.index(expected) + 1 if expected in names else None
            correct = not abstained and all(p.lower() in answer.lower() for p in row["answer_contains"])
            hallucinated = not abstained and bool(grounding["unsupported_sentences"])
        else:
            rank, correct, hallucinated = None, abstained, not abstained

        results.append(
            {
                "id": row["id"],
                "question": row["question"],
                "answerable": bool(expected),
                "rank": rank,
                "correct": correct,
                "abstained": abstained,
                "hallucinated": hallucinated,
                "groundedness": grounding["groundedness"],
                "latency_ms": round(latency, 1),
                "answer": answer,
            }
        )

    answerable = [r for r in results if r["answerable"]]
    unanswerable = [r for r in results if not r["answerable"]]
    answered = [r for r in results if not r["abstained"]]
    return {
        "config": {
            "k": k,
            "embedder": services.embedder.name,
            "generator": services.generator.name,
            "reranker": services.retriever.reranker.name,
            "questions": len(results),
        },
        "metrics": {
            "retrieval_hit_rate": round(sum(r["rank"] is not None for r in answerable) / len(answerable), 3),
            "mrr": round(sum(1 / r["rank"] for r in answerable if r["rank"]) / len(answerable), 3),
            "answer_accuracy": round(sum(r["correct"] for r in answerable) / len(answerable), 3),
            "abstention_accuracy": round(sum(r["correct"] for r in unanswerable) / len(unanswerable), 3)
            if unanswerable
            else None,
            "groundedness": round(sum(r["groundedness"] for r in answered) / len(answered), 3) if answered else 1.0,
            "hallucination_rate": round(sum(r["hallucinated"] for r in results) / len(results), 3),
            "avg_latency_ms": round(sum(r["latency_ms"] for r in results) / len(results), 1),
        },
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=ROOT / "eval" / "dataset.jsonl")
    parser.add_argument("--docs", type=Path, default=ROOT / "sample_docs")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--report", type=Path, default=ROOT / "eval" / "report.json")
    parser.add_argument("--min-hit-rate", type=float, default=None)
    parser.add_argument("--min-groundedness", type=float, default=None)
    parser.add_argument("--max-hallucination", type=float, default=None)
    args = parser.parse_args()

    report = evaluate(args.dataset, args.docs, args.k, Settings())
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    m = report["metrics"]
    print(f"\nConfig: {report['config']}\n")
    print(f"{'id':<20} {'rank':>4}  {'correct':<7} {'halluc.':<7} answer")
    for r in report["results"]:
        rank, correct, halluc = str(r["rank"] or "-"), str(r["correct"]), str(r["hallucinated"])
        print(f"{r['id']:<20} {rank:>4}  {correct:<7} {halluc:<7} {r['answer'][:70]}")
    print("\nMetrics:")
    for name, value in m.items():
        print(f"  {name:<22} {value}")

    failures = []
    if args.min_hit_rate is not None and m["retrieval_hit_rate"] < args.min_hit_rate:
        failures.append(f"retrieval_hit_rate {m['retrieval_hit_rate']} < {args.min_hit_rate}")
    if args.min_groundedness is not None and m["groundedness"] < args.min_groundedness:
        failures.append(f"groundedness {m['groundedness']} < {args.min_groundedness}")
    if args.max_hallucination is not None and m["hallucination_rate"] > args.max_hallucination:
        failures.append(f"hallucination_rate {m['hallucination_rate']} > {args.max_hallucination}")
    if failures:
        print("\nFAILED: " + "; ".join(failures))
        return 1
    print(f"\nReport written to {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
