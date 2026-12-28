import time
from dataclasses import dataclass
from uuid import uuid4

from forge_rag.generation import Generator
from forge_rag.models import AskResponse, Citation
from forge_rag.retrieval import BM25Retriever


@dataclass
class RequestMetrics:
    requests: int = 0
    answered: int = 0
    abstained: int = 0
    errors: int = 0


class RAGPipeline:
    def __init__(self, retriever: BM25Retriever, generator: Generator) -> None:
        self.retriever = retriever
        self.generator = generator
        self.metrics = RequestMetrics()

    async def ask(self, question: str, top_k: int) -> AskResponse:
        request_id = str(uuid4())
        self.metrics.requests += 1

        started = time.perf_counter()
        matches = self.retriever.search(question, top_k=top_k)
        retrieval_ms = (time.perf_counter() - started) * 1_000

        if not matches:
            self.metrics.abstained += 1
            return AskResponse(
                answer="I could not find supporting information in the available knowledge base.",
                citations=[],
                status="abstained",
                request_id=request_id,
                retrieval_ms=round(retrieval_ms, 3),
                generation_ms=0.0,
            )

        started = time.perf_counter()
        try:
            answer = await self.generator.generate(question, matches)
        except Exception:
            self.metrics.errors += 1
            raise
        generation_ms = (time.perf_counter() - started) * 1_000
        self.metrics.answered += 1
        return AskResponse(
            answer=answer,
            citations=[
                Citation(
                    document_id=item.document.id,
                    title=item.document.title,
                    source=item.document.source,
                )
                for item in matches
            ],
            status="answered",
            request_id=request_id,
            retrieval_ms=round(retrieval_ms, 3),
            generation_ms=round(generation_ms, 3),
        )
