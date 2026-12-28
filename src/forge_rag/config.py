import os
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    corpus_path: Path = _REPO_ROOT / "data" / "knowledge_base.json"
    generator_backend: str = "extractive"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str | None = None
    openai_model: str | None = None
    request_timeout_seconds: float = 20.0

    @classmethod
    def from_environment(cls) -> "Settings":
        default_corpus = _REPO_ROOT / "data" / "knowledge_base.json"
        corpus_path = Path(os.getenv("CORPUS_PATH", str(default_corpus)))
        return cls(
            corpus_path=corpus_path,
            generator_backend=os.getenv("GENERATOR_BACKEND", "extractive").lower(),
            openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            openai_model=os.getenv("OPENAI_MODEL"),
            request_timeout_seconds=float(os.getenv("REQUEST_TIMEOUT_SECONDS", "20")),
        )
