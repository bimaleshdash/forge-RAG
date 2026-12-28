import math
import re
from collections import Counter

from forge_rag.models import Document, RetrievedDocument

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_PATTERN.findall(text.lower())


class BM25Retriever:
    """Small lexical BM25 retriever for a transparent, dependency-light baseline."""

    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75) -> None:
        if not documents:
            raise ValueError("The knowledge base must contain at least one document")
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("BM25 parameters must satisfy k1 > 0 and 0 <= b <= 1")
        self.documents = documents
        self.k1 = k1
        self.b = b
        self._tokens = [tokenize(f"{doc.title} {doc.text}") for doc in documents]
        self._term_frequencies = [Counter(tokens) for tokens in self._tokens]
        self._document_frequencies: Counter[str] = Counter(
            token for tokens in self._tokens for token in set(tokens)
        )
        self._average_length = sum(map(len, self._tokens)) / len(self._tokens) or 1.0

    def search(self, query: str, top_k: int = 3) -> list[RetrievedDocument]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        query_terms = tokenize(query)
        if not query_terms:
            return []

        scored: list[tuple[int, float]] = []
        total_documents = len(self.documents)
        for index, term_counts in enumerate(self._term_frequencies):
            document_length = len(self._tokens[index])
            score = 0.0
            for term in query_terms:
                frequency = term_counts.get(term, 0)
                if not frequency:
                    continue
                document_frequency = self._document_frequencies[term]
                inverse_frequency = math.log(
                    1 + (total_documents - document_frequency + 0.5) / (document_frequency + 0.5)
                )
                length_norm = frequency + self.k1 * (
                    1 - self.b + self.b * document_length / self._average_length
                )
                score += inverse_frequency * frequency * (self.k1 + 1) / length_norm
            if score > 0:
                scored.append((index, score))

        scored.sort(key=lambda item: (-item[1], self.documents[item[0]].id))
        return [
            RetrievedDocument(document=self.documents[index], score=score)
            for index, score in scored[:top_k]
        ]
