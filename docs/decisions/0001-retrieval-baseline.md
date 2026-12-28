# ADR 0001: Start with lexical BM25

- **Status:** Accepted for the reference implementation
- **Context:** The project should run locally without a model download or paid service, while keeping retrieval behavior inspectable and evaluatable.
- **Decision:** Use a small BM25 baseline and an offline labeled evaluation set. Keep retrieval behind a narrow interface so another implementation can be compared without changing the API contract.
- **Consequences:** Exact terms rank well and scoring is easy to inspect. Synonyms and paraphrases can be missed. The tiny fixture evaluation is a smoke test, not evidence of production effectiveness.
- **Revisit when:** A representative, reviewed evaluation set demonstrates an important quality gap that semantic or hybrid retrieval can address at acceptable cost and operational complexity.
