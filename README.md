# Forge RAG

**A small, inspectable reference implementation for building and evaluating a grounded AI answer service.**

This repository is designed to be read as an engineering artifact: it shows the seams between retrieval, generation, evaluation, and the API instead of hiding them behind a single framework call. The included corpus and evaluation set are illustrative examples, not claims about real production outcomes.

## What it demonstrates

- A working RAG request path with BM25 retrieval, citation-bearing responses, and a clear abstain path when nothing relevant is found.
- A replaceable generation boundary: a deterministic, key-free local demo backend and an optional OpenAI-compatible chat-completions adapter.
- Offline retrieval evaluation using Recall@k and MRR, with a small labeled dataset suitable for CI.
- Operational basics: bounded request inputs, external-call timeout, request IDs, latency fields, health and in-memory metrics endpoints.
- Explicit trade-offs and extension points in [docs/architecture.md](docs/architecture.md) and [docs/decisions/0001-retrieval-baseline.md](docs/decisions/0001-retrieval-baseline.md).

## Run locally

Requires Python 3.11+.

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m uvicorn forge_rag.app:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API documentation. The default extractive backend runs without a model download, account, or API key. Try `POST /v1/ask` with `{"question":"How does the service handle unsupported questions?"}`.

## Run the quality checks

```powershell
pytest
python -m forge_rag.evaluate
ruff check .
```

The evaluation command prints Recall@1, Recall@3, and MRR for the checked-in examples. These numbers only describe this tiny fixture dataset; they are not representative quality claims. In a real deployment, expand the evaluation set with reviewed, representative queries and run it before changing retrievers, prompts, or models.

## Optional hosted generation

Copy `.env.example` to `.env` and set `GENERATOR_BACKEND=openai_compatible`, `OPENAI_BASE_URL`, `OPENAI_API_KEY`, and `OPENAI_MODEL`. For this simple reference app, export those values into the process environment before starting the server. Do not commit secrets. The adapter sends retrieved passages as context and asks the model to ground its answer in that context; retrieval remains independently testable.

## Repository map

- `src/forge_rag/`: API, domain types, retrieval, generation, pipeline, and offline evaluation.
- `data/`: small fictional knowledge base used by the demo and evaluation.
- `tests/`: unit and API contract tests.
- `docs/`: architecture, threat model, and an example design decision.
- `.github/workflows/ci.yml`: lint, tests, and retrieval-evaluation checks.

## Before using this as a portfolio piece

1. Replace the sample corpus with a clearly licensed, non-sensitive domain dataset.
2. Add your own short design note explaining what you would change at scale and why.
3. Extend the labeled eval set and document its source, review process, and limitations.
4. Add your own name and project context to the repository description—not fabricated impact metrics.
5. If publishing, inspect the full commit history and remove any credentials or sensitive data first.

## Scope and limitations

This is a learning/reference service, not a turnkey production platform. It uses a lexical BM25 baseline rather than embeddings, a small in-memory corpus, and process-local counters. It does not provide authentication, tenant isolation, persistent vector storage, a complete policy layer, or a production observability stack. The architecture docs describe responsible next steps rather than implying those features already exist.
