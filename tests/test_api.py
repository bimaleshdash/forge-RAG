import httpx
import pytest

from forge_rag.app import create_app
from forge_rag.config import Settings
from forge_rag.generation import ExtractiveGenerator
from forge_rag.models import Document


@pytest.mark.asyncio
async def test_ask_endpoint_contract() -> None:
    app = create_app(
        settings=Settings(),
        documents=[Document("a", "Guide", "Timeouts bound model calls.", "guide.md")],
        generator=ExtractiveGenerator(),
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/v1/ask", json={"question": "What bounds model calls?"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["citations"][0]["document_id"] == "a"
    assert body["request_id"]


@pytest.mark.asyncio
async def test_ask_endpoint_rejects_oversized_question() -> None:
    app = create_app(
        settings=Settings(),
        documents=[Document("a", "Guide", "A guide.", "guide.md")],
        generator=ExtractiveGenerator(),
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/v1/ask", json={"question": "x" * 2_001})
    assert response.status_code == 422
