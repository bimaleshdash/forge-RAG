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


class TfidfRetriever:
    """Small TF-IDF cosine retriever used only as a transparent eval comparator."""

    def __init__(self, documents: list[Document]) -> None:
        if not documents:
            raise ValueError("The knowledge base must contain at least one document")
        self.documents = documents
        tokenized = [tokenize(f"{doc.title} {doc.text}") for doc in documents]
        document_frequencies = Counter(
            token for tokens in tokenized for token in set(tokens)
        )
        count = len(documents)
        self._idf = {
            token: math.log((count + 1) / (frequency + 1)) + 1
            for token, frequency in document_frequencies.items()
        }
        self._vectors: list[dict[str, float]] = []
        for tokens in tokenized:
            frequencies = Counter(tokens)
            weights = {
                token: frequency * self._idf[token]
                for token, frequency in frequencies.items()
            }
            norm = math.sqrt(sum(weight * weight for weight in weights.values())) or 1.0
            self._vectors.append({token: weight / norm for token, weight in weights.items()})

    def search(self, query: str, top_k: int = 3) -> list[RetrievedDocument]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        frequencies = Counter(tokenize(query))
        query_weights = {
            token: frequency * self._idf[token]
            for token, frequency in frequencies.items()
            if token in self._idf
        }
        norm = math.sqrt(sum(weight * weight for weight in query_weights.values()))
        if not norm:
            return []
        query_vector = {token: weight / norm for token, weight in query_weights.items()}

        scored = [
            (index, sum(weight * vector.get(token, 0.0) for token, weight in query_vector.items()))
            for index, vector in enumerate(self._vectors)
        ]
        scored = [(index, score) for index, score in scored if score > 0]
        scored.sort(key=lambda item: (-item[1], self.documents[item[0]].id))
        return [
            RetrievedDocument(document=self.documents[index], score=score)
            for index, score in scored[:top_k]
        ]
