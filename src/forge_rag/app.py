import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import cast

from fastapi import FastAPI, HTTPException, Request

from forge_rag.config import Settings
from forge_rag.generation import ExtractiveGenerator, Generator, OpenAICompatibleGenerator
from forge_rag.models import AskRequest, AskResponse, Document
from forge_rag.pipeline import RAGPipeline
from forge_rag.retrieval import BM25Retriever

logger = logging.getLogger("forge_rag")


def load_documents(path: Path) -> list[Document]:
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("Knowledge base must be a JSON array")
    return [Document(**record) for record in records]


def build_generator(settings: Settings) -> Generator:
    if settings.generator_backend == "extractive":
        return ExtractiveGenerator()
    if settings.generator_backend == "openai_compatible":
        if not settings.openai_api_key or not settings.openai_model:
            raise ValueError("OPENAI_API_KEY and OPENAI_MODEL are required for hosted generation")
        return OpenAICompatibleGenerator(
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            timeout_seconds=settings.request_timeout_seconds,
        )
    raise ValueError(f"Unsupported generator backend: {settings.generator_backend}")


def create_app(
    *,
    settings: Settings | None = None,
    documents: list[Document] | None = None,
    generator: Generator | None = None,
) -> FastAPI:
    configuration = settings or Settings.from_environment()
    knowledge = documents if documents is not None else load_documents(configuration.corpus_path)
    selected_generator = generator or build_generator(configuration)
    pipeline = RAGPipeline(BM25Retriever(knowledge), selected_generator)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield

    app = FastAPI(
        title="Forge RAG API",
        description="A small, evaluatable retrieval-augmented answer service.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.pipeline = pipeline

    @app.get("/healthz")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/metrics")
    async def metrics(request: Request) -> dict[str, int]:
        counts = cast(RAGPipeline, request.app.state.pipeline).metrics
        return {
            "requests": counts.requests,
            "answered": counts.answered,
            "abstained": counts.abstained,
            "errors": counts.errors,
        }

    @app.post("/v1/ask", response_model=AskResponse)
    async def ask(payload: AskRequest, request: Request) -> AskResponse:
        try:
            return await cast(RAGPipeline, request.app.state.pipeline).ask(
                payload.question,
                top_k=payload.top_k,
            )
        except Exception as error:
            logger.exception("Request failed")
            raise HTTPException(status_code=502, detail="Answer generation failed") from error

    return app


app = create_app()
