from forge_rag.app import load_documents
from forge_rag.config import Settings
from forge_rag.evaluate import evaluate, load_examples
from forge_rag.models import Document
from forge_rag.retrieval import BM25Retriever


def test_fixture_covers_requested_categories_and_references_known_documents() -> None:
    settings = Settings()
    examples = load_examples(settings.corpus_path.parent / "evaluation.jsonl")
    documents = load_documents(settings.corpus_path)
    categories = {example["category"] for example in examples}
    gold_ids = {
        document_id
        for example in examples
        for document_id in example["relevant_document_ids"]
    }

    assert categories == {"normal", "ambiguous", "missing_evidence", "unanswerable"}
    assert gold_ids <= {document.id for document in documents}
    assert len(examples) >= 10


def test_evaluation_scores_only_answerable_cases_and_reports_negative_hits() -> None:
    examples = [
        {
            "id": "positive",
            "category": "normal",
            "question": "timeout model calls",
            "relevant_document_ids": ["a", "b"],
        },
        {
            "id": "negative",
            "category": "unanswerable",
            "question": "timeout duration",
            "relevant_document_ids": [],
        },
    ]
    retriever = BM25Retriever(
        [
            Document("a", "Timeout", "Timeout limits model call duration.", "a.md"),
            Document("b", "Calls", "Model calls have bounded runtime.", "b.md"),
        ]
    )

    scores = evaluate(retriever, examples, latency_repeats=1)

    assert scores["answerable_count"] == 1
    assert scores["negative_count"] == 1
    assert scores["recall_at_1"] == 0.5
    assert scores["recall_at_3"] == 1.0
    assert scores["mrr"] == 1.0
    assert scores["negative_result_rate"] == 1.0
    assert isinstance(scores["mean_latency_ms"], float)