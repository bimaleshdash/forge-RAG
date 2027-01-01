from forge_rag.models import Document
from forge_rag.retrieval import BM25Retriever, TfidfRetriever, tokenize


def test_tokenizer_normalizes_case_and_punctuation() -> None:
    assert tokenize("RAG, RAG! v2") == ["rag", "rag", "v2"]


def test_retriever_ranks_exactly_relevant_document_first() -> None:
    documents = [
        Document(
            "a",
            "On-call guide",
            "Responders inspect request identifiers and latency.",
            "a.md",
        ),
        Document("b", "Recipe", "Bake bread with flour and water.", "b.md"),
    ]
    results = BM25Retriever(documents).search("inspect request latency")
    assert [item.document.id for item in results] == ["a"]
    assert results[0].score > 0


def test_retriever_returns_no_match_for_unseen_terms() -> None:
    documents = [Document("a", "Guide", "A short operational guide.", "a.md")]
    assert BM25Retriever(documents).search("quantum spaceship") == []


def test_tfidf_comparator_ranks_the_matching_document_first() -> None:
    documents = [
        Document(
            "a",
            "On-call guide",
            "Responders inspect request identifiers and latency.",
            "a.md",
        ),
        Document("b", "Recipe", "Bake bread with flour and water.", "b.md"),
    ]
    results = TfidfRetriever(documents).search("inspect request latency")
    assert [item.document.id for item in results] == ["a"]
    assert results[0].score > 0
