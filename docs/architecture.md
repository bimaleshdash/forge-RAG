# Architecture

## Request path

```text
Caller -> FastAPI validation -> BM25 retrieval -> relevance/empty-result gate
                                           -> Generator adapter -> answer + citations
```

`RAGPipeline` coordinates retrieval and generation without depending on FastAPI. The API owns transport validation; the retriever ranks the local corpus; generator implementations satisfy a small async protocol. This makes retrieval and API behavior testable without network calls.

## Reliability and safety choices

- **Abstention:** zero lexical overlap produces an explicit abstention and does not call the generator. This is a deliberately conservative baseline, not a calibrated semantic confidence score.
- **Traceability:** responses carry a request ID and source citations. Latencies are split by retrieval and generation.
- **Bounded inputs and calls:** request length and top-k are constrained, and hosted generation has a client timeout.
- **Prompt injection awareness:** the hosted adapter treats retrieved text as untrusted data and instructs the model not to follow embedded instructions. That prompt is defense-in-depth, not a complete security boundary.
- **Data minimization:** the app does not log query or answer text. The included metrics are process-local counters and are not durable or multi-worker safe.

## Deliberate baseline and scaling path

This reference uses lexical BM25 over a small in-memory corpus so behavior is inspectable and local. The offline evaluator also compares a small TF-IDF cosine lexical scorer on identical cases; this scorer is not wired into the API. Neither method is semantic retrieval. See [evaluation.md](evaluation.md) for fixture selection, metric definitions, measurements, and limitations.

Before exposure to real users, add authentication, authorization and tenant isolation, rate limits, secret management, durable telemetry, content-policy checks, privacy review, and operational runbooks. These are proposed steps, not current capabilities; see [next-steps.md](next-steps.md). For an external model provider, document retention and residency settings and test timeout, rate-limit, malformed-response, and outage behavior.
