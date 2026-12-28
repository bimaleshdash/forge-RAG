import pytest

from forge_rag.generation import ExtractiveGenerator
from forge_rag.models import Document
from forge_rag.pipeline import RAGPipeline
from forge_rag.retrieval import BM25Retriever


@pytest.mark.asyncio
async def test_pipeline_abstains_without_calling_generator() -> None:
    pipeline = RAGPipeline(
        BM25Retriever([Document("a", "Guide", "A supported operational process.", "guide.md")]),
        ExtractiveGenerator(),
    )
    response = await pipeline.ask("unrelated quantum spaceship", top_k=3)
    assert response.status == "abstained"
    assert response.citations == []
    assert "could not find" in response.answer


@pytest.mark.asyncio
async def test_pipeline_returns_citations_for_supported_question() -> None:
    pipeline = RAGPipeline(
        BM25Retriever(
            [Document("a", "Guide", "The timeout limits model call duration.", "guide.md")]
        ),
        ExtractiveGenerator(),
    )
    response = await pipeline.ask("What limits model call duration?", top_k=3)
    assert response.status == "answered"
    assert response.citations[0].document_id == "a"
    assert response.request_id
