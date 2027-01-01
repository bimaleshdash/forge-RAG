# Forge RAG

**A small, inspectable reference implementation for grounded question answering.**

Forge RAG shows one end-to-end path: a question enters a FastAPI endpoint, a lexical retriever selects passages, a generator returns an answer with citations (or abstains on zero matches), and a labeled offline set compares retrieval behavior. The default demo is local, deterministic, and key-free; there is no model download or hosted call.

## Try it in two minutes

Requires Python 3.11 or newer. From a clean checkout, run:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m forge_rag.demo
```

The demo sends a real request through the in-process ASGI app and prints the JSON response. To run the HTTP service instead, use `python -m uvicorn forge_rag.app:app --reload`, then open `http://127.0.0.1:8000/docs`.

### Example request

```json
{
  "question": "What happens when no evidence is found?",
  "top_k": 3
}
```

### Example response

```json
{
  "answer": "The answer service applies a request timeout to model calls and returns citations for retrieved passages. If retrieval returns no matching evidence, the service abstains instead of asking the language model to guess. Request identifiers and retrieval and generation latency are included in each response. [Source: Reliability controls for an AI answer service]",
  "citations": [
    {
      "document_id": "reliability-controls",
      "title": "Reliability controls for an AI answer service",
      "source": "internal://engineering/reliability-controls"
    }
  ],
  "status": "answered",
  "request_id": "<generated UUID>",
  "retrieval_ms": "<measured milliseconds>",
  "generation_ms": "<measured milliseconds>"
}
```

The answer and citation are deterministic for the default generator; request ID and timings vary per run. The “internal” source names belong to the fictional demo corpus, not an actual organization.

## Verify the project

After the dev install above, this single command runs lint, automated tests, and the retrieval comparison:

```powershell
python -m forge_rag.check
```

To run only one part, use `python -m pytest`, `python -m ruff check .`, or `python -m forge_rag.evaluate`. CI runs the same combined check on Python 3.11 and 3.12 for pushes and pull requests.

## Retrieval evaluation

The fixture set in [data/evaluation.jsonl](data/evaluation.jsonl) contains 13 authored, fictional examples: normal questions, intentionally ambiguous questions, topics absent from the corpus, and unsupported specifics that share words with corpus passages. See [docs/evaluation.md](docs/evaluation.md) for label definitions, review method, metrics, results interpretation, and limitations.

The evaluator compares the API's BM25 baseline with a small TF-IDF cosine **lexical** comparator on the same documents, queries, labels, and top 3. It reports Recall@1, Recall@3, MRR, mean and p95 retrieval latency, and the rate that no-evidence cases retrieve any passage. The comparator is evaluation-only and does not change the API's BM25 behavior.

These tiny, hand-authored fixtures are smoke tests—not production quality claims or evidence of statistical significance. Latency is local, in-process retrieval timing, not end-to-end service or model latency.

## What is implemented—and what is not

- **Implemented:** BM25 retrieval, citation-bearing responses, an abstain path for zero lexical matches, deterministic extractive demo generation, an optional OpenAI-compatible generation adapter, bounded API inputs, request IDs, per-response latency, health endpoint, and process-local counters.
- **Not implemented:** authentication, tenant isolation, durable corpus/index storage, production monitoring, or production deployment. The included Dockerfile only packages the demo service; it is not a production-ready deployment configuration.
- **Proposed next steps:** see [docs/next-steps.md](docs/next-steps.md) for a concise, explicitly non-implemented design outline.

## Repository map

- `src/forge_rag/`: API, retrieval, generation, pipeline, demo, and evaluation.
- `data/`: fictional knowledge base and labeled evaluation examples.
- `tests/`: unit and API contract tests.
- `docs/`: architecture, evaluation method, threat model, and future design notes.
- `.github/workflows/ci.yml`: Python-version-matrix CI.