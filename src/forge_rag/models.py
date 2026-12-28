from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str
    source: str


@dataclass(frozen=True)
class RetrievedDocument:
    document: Document
    score: float


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2_000)
    top_k: int = Field(default=3, ge=1, le=8)


class Citation(BaseModel):
    document_id: str
    title: str
    source: str


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    status: Literal["answered", "abstained"]
    request_id: str
    retrieval_ms: float
    generation_ms: float
