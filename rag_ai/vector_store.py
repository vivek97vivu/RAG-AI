"""
Vector Store and Embedding Search Module.
"""

from typing import List, Tuple, Dict, Any, Optional
import math
import re
from collections import Counter
from .document_loader import Document


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


def _cosine_similarity(vec1: Dict[str, float], vec2: Dict[str, float]) -> float:
    intersection = set(vec1.keys()) & set(vec2.keys())
    numerator = sum(vec1[x] * vec2[x] for x in intersection)
    
    sum1 = sum(v ** 2 for v in vec1.values())
    sum2 = sum(v ** 2 for v in vec2.values())
    denominator = math.sqrt(sum1) * math.sqrt(sum2)
    
    if not denominator:
        return 0.0
    return float(numerator / denominator)


class VectorStore:
    """In-memory Vector Store with TF-IDF and Cosine Similarity."""

    def __init__(self):
        self.documents: List[Document] = []
        self.doc_vectors: List[Dict[str, float]] = []
        self.idf: Dict[str, float] = {}

    def add_documents(self, documents: List[Document]) -> None:
        self.documents.extend(documents)
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        total_docs = len(self.documents)
        if total_docs == 0:
            return

        doc_tokens = [_tokenize(doc.page_content) for doc in self.documents]
        
        # Calculate IDF
        df: Counter = Counter()
        for tokens in doc_tokens:
            unique_tokens = set(tokens)
            for token in unique_tokens:
                df[token] += 1

        self.idf = {token: math.log((total_docs + 1) / (count + 1)) + 1.0 for token, count in df.items()}

        # Build TF-IDF vectors for documents
        self.doc_vectors = []
        for tokens in doc_tokens:
            tf = Counter(tokens)
            length = len(tokens) or 1
            vec = {token: (count / length) * self.idf.get(token, 1.0) for token, count in tf.items()}
            self.doc_vectors.append(vec)

    def similarity_search(self, query: str, top_k: int = 3) -> List[Tuple[Document, float]]:
        if not self.documents or not query:
            return []

        query_tokens = _tokenize(query)
        length = len(query_tokens) or 1
        query_tf = Counter(query_tokens)
        query_vec = {token: (count / length) * self.idf.get(token, 1.0) for token, count in query_tf.items()}

        scores = []
        for idx, doc_vec in enumerate(self.doc_vectors):
            sim = _cosine_similarity(query_vec, doc_vec)
            scores.append((self.documents[idx], sim))

        # Sort by similarity descending
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def clear(self) -> None:
        self.documents = []
        self.doc_vectors = []
        self.idf = {}
