# Retrieval evaluation

## Fixture construction and review

All 13 questions and the four short knowledge-base passages are fictional examples authored for this repository. They contain no user data and are not copied from third-party datasets. The labels were checked against the included corpus: answerable items point to passages that state the requested information; ambiguous items intentionally name more than one potentially relevant passage; negative items have no passage that supports the requested answer.

The categories have specific meanings here:

| Category | Cases | Labeling intent |
|---|---:|---|
| `normal` | 4 | Directly answerable from a single passage |
| `ambiguous` | 3 | Wording can refer to multiple relevant passages; both are labeled relevant |
| `missing_evidence` | 3 | Topic is outside the corpus; any returned result is incidental lexical overlap, not supporting evidence |
| `unanswerable` | 3 | A requested detail is absent even though related corpus wording may match |

This is a small consistency-reviewed fixture, not an independently adjudicated benchmark. Ambiguous cases are scored for retrieval relevance only; the current API does not ask clarifying questions or detect ambiguity.

## Comparison protocol

The command `python -m forge_rag.evaluate` evaluates BM25 (the API baseline) and a minimal TF-IDF cosine lexical comparator against the exact same corpus and examples. Both use the same tokenizer, return at most 3 positive-score matches, and use document ID for deterministic tie-breaking. TF-IDF exists only to make a small controlled comparison; it is not wired into the API. Each query is timed repeatedly in-process, and mean/p95 retrieval time is reported across all categories. This timing excludes HTTP, generation, storage, and network costs.

Recall@k is the average fraction of each answerable case's labeled relevant documents retrieved in the first k results. MRR is averaged over answerable cases and uses the rank of the first relevant result (zero if absent). No-evidence cases are excluded from these relevance metrics; their separate `no-evidence cases with any retrieval result` rate is a retrieval-hit rate, **not** an answer hallucination rate or an API abstention rate.

## Results

One run of `python -m forge_rag.evaluate` in the project environment (Windows, Python 3.14.4; 20 timed searches per case) produced:

| Retriever | Recall@1 | Recall@3 | MRR | Mean retrieval ms | p95 retrieval ms | No-evidence cases with any result |
|---|---:|---:|---:|---:|---:|---:|
| BM25 (API baseline) | 0.786 | 0.929 | 1.000 | 0.0134 | 0.0307 | 1.000 |
| TF-IDF cosine (lexical comparator) | 0.500 | 0.929 | 0.810 | 0.0177 | 0.0427 | 1.000 |

These are one observed fixture run, not stable benchmark values; timings vary by machine and run. Re-run `python -m forge_rag.evaluate` to produce current measurements. The report also prints category counts.

Interpret any output only as a smoke test: 13 hand-authored questions and four short documents are too few and too narrow to estimate real-world retrieval quality, compare statistical significance, establish latency budgets, or prove safe abstention. Both retrievers returned at least one result for all six negative examples in this run. That is a useful warning: lexical overlap (including incidental/common terms) is not evidence, and the current zero-match gate will not abstain on these cases. These methods share lexical matching and can both miss paraphrases; labels are not independently adjudicated; negative-case retrieval does not test answer factuality; and the benchmark does not include changing corpora, concurrency, a persistent index, or an external generator. A meaningful workload decision requires a larger, domain-reviewed, representative test set with documented provenance and repeated measurements under target hardware and load.