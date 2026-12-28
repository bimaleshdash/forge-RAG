"""Run a small offline retrieval evaluation over the checked-in fixture set."""

import json
from pathlib import Path

from forge_rag.config import Settings
from forge_rag.models import Document
from forge_rag.retrieval import BM25Retriever


def load_documents(path: Path) -> list[Document]:
    records = json.loads(path.read_text(encoding="utf-8"))
    return [Document(**record) for record in records]


def evaluate(retriever: BM25Retriever, examples: list[dict[str, object]]) -> dict[str, float]:
    reciprocal_ranks: list[float] = []
    hits_at_1 = 0
    hits_at_3 = 0
    for example in examples:
        question = str(example["question"])
        relevant = set(example["relevant_document_ids"])
        ranked = [item.document.id for item in retriever.search(question, top_k=3)]
        relevant_ranks = [
            index + 1
            for index, document_id in enumerate(ranked)
            if document_id in relevant
        ]
        reciprocal_ranks.append(1 / min(relevant_ranks) if relevant_ranks else 0.0)
        hits_at_1 += bool(ranked[:1] and ranked[0] in relevant)
        hits_at_3 += any(document_id in relevant for document_id in ranked[:3])
    count = len(examples)
    if not count:
        raise ValueError("Evaluation set must not be empty")
    return {
        "recall_at_1": hits_at_1 / count,
        "recall_at_3": hits_at_3 / count,
        "mrr": sum(reciprocal_ranks) / count,
    }


def main() -> None:
    settings = Settings.from_environment()
    examples_path = settings.corpus_path.parent / "evaluation.jsonl"
    documents = load_documents(settings.corpus_path)
    examples = [
        json.loads(line)
        for line in examples_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    scores = evaluate(BM25Retriever(documents), examples)
    print("Offline retrieval evaluation (fixture only)")
    for metric, value in scores.items():
        print(f"{metric}: {value:.3f}")


if __name__ == "__main__":
    main()
