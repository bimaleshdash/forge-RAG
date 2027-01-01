"""Compare small retrieval baselines on the checked-in, labeled fixture set."""

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Protocol, TypedDict, cast

from forge_rag.app import load_documents
from forge_rag.config import Settings
from forge_rag.models import RetrievedDocument
from forge_rag.retrieval import BM25Retriever, TfidfRetriever


class Retriever(Protocol):
    def search(self, query: str, top_k: int = 3) -> list[RetrievedDocument]: ...


class EvaluationExample(TypedDict):
    id: str
    category: str
    question: str
    relevant_document_ids: list[str]


def load_examples(path: Path) -> list[EvaluationExample]:
    examples = [
        cast(EvaluationExample, json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not examples:
        raise ValueError("Evaluation set must not be empty")
    return examples


def evaluate(
    retriever: Retriever,
    examples: list[EvaluationExample],
    *,
    top_k: int = 3,
    latency_repeats: int = 20,
) -> dict[str, object]:
    if not examples:
        raise ValueError("Evaluation set must not be empty")
    if top_k < 1 or latency_repeats < 1:
        raise ValueError("top_k and latency_repeats must be positive")

    answerable = [example for example in examples if example["relevant_document_ids"]]
    if not answerable:
        raise ValueError("Evaluation set must contain answerable examples")

    reciprocal_ranks: list[float] = []
    recalls_at_1: list[float] = []
    recalls_at_k: list[float] = []
    negative_hits = 0
    negative_count = 0
    latency_samples_ms: list[float] = []

    for example in examples:
        question = str(example["question"])
        relevant = set(example["relevant_document_ids"])
        ranked = [item.document.id for item in retriever.search(question, top_k=top_k)]
        if relevant:
            relevant_ranks = [
                index + 1 for index, document_id in enumerate(ranked) if document_id in relevant
            ]
            reciprocal_ranks.append(1 / min(relevant_ranks) if relevant_ranks else 0.0)
            recalls_at_1.append(len(set(ranked[:1]) & relevant) / len(relevant))
            recalls_at_k.append(len(set(ranked[:top_k]) & relevant) / len(relevant))
        else:
            negative_count += 1
            negative_hits += bool(ranked)

        # Repeat each fixed query to reduce timer granularity noise on this tiny corpus.
        for _ in range(latency_repeats):
            start = time.perf_counter_ns()
            retriever.search(question, top_k=top_k)
            latency_samples_ms.append((time.perf_counter_ns() - start) / 1_000_000)

    sorted_latencies = sorted(latency_samples_ms)
    p95_index = max(0, math.ceil(0.95 * len(sorted_latencies)) - 1)
    categories = Counter(str(example["category"]) for example in examples)
    return {
        "case_count": len(examples),
        "answerable_count": len(answerable),
        "negative_count": negative_count,
        "category_counts": dict(sorted(categories.items())),
        "recall_at_1": sum(recalls_at_1) / len(recalls_at_1),
        f"recall_at_{top_k}": sum(recalls_at_k) / len(recalls_at_k),
        "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks),
        "mean_latency_ms": sum(sorted_latencies) / len(sorted_latencies),
        "p95_latency_ms": sorted_latencies[p95_index],
        "negative_result_rate": negative_hits / negative_count if negative_count else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repeats",
        type=int,
        default=20,
        help="search repetitions per case for latency estimates (default: 20)",
    )
    args = parser.parse_args()

    settings = Settings.from_environment()
    documents = load_documents(settings.corpus_path)
    examples_path = settings.corpus_path.parent / "evaluation.jsonl"
    examples = load_examples(examples_path)
    known_ids = {document.id for document in documents}
    unknown_ids = {
        document_id
        for example in examples
        for document_id in example["relevant_document_ids"]
        if document_id not in known_ids
    }
    if unknown_ids:
        raise ValueError(f"Evaluation labels refer to unknown document IDs: {sorted(unknown_ids)}")

    retrievers: list[tuple[str, Retriever]] = [
        ("BM25 (baseline)", BM25Retriever(documents)),
        ("TF-IDF cosine (lexical comparator)", TfidfRetriever(documents)),
    ]
    print("Offline retrieval comparison (fictional fixture only)")
    print(f"cases: {len(examples)} | top_k: 3 | latency repetitions/case: {args.repeats}")
    for name, retriever in retrievers:
        scores = evaluate(retriever, examples, latency_repeats=args.repeats)
        print(f"\n{name}")
        print(f"  categories: {scores['category_counts']}")
        print(
            "  answerable retrieval: "
            f"Recall@1={scores['recall_at_1']:.3f} "
            f"Recall@3={scores['recall_at_3']:.3f} MRR={scores['mrr']:.3f}"
        )
        print(
            "  all-query latency: "
            f"mean={scores['mean_latency_ms']:.4f} ms "
            f"p95={scores['p95_latency_ms']:.4f} ms"
        )
        print(
            "  no-evidence cases with any retrieval result: "
            f"{scores['negative_result_rate']:.3f}"
        )
    print("\nFixture-only numbers; not a production-quality or statistical performance claim.")


if __name__ == "__main__":
    main()