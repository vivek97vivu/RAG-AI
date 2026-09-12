"""
Evaluation module for RAG application quality metrics.
"""

from dataclasses import dataclass
from typing import List, Dict, Any
import re


@dataclass
class MetricResult:
    score: float
    passed: bool
    reason: str


@dataclass
class EvaluationReport:
    query: str
    response: str
    contexts: List[str]
    faithfulness: MetricResult
    context_relevance: MetricResult
    answer_relevancy: MetricResult
    hallucination_score: MetricResult
    overall_score: float


class Evaluator:
    """Evaluates RAG pipeline performance using metric formulas."""

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def evaluate_context_relevance(self, query: str, contexts: List[str]) -> MetricResult:
        if not contexts:
            return MetricResult(score=0.0, passed=False, reason="No context provided")

        query_words = set(re.findall(r"\w+", query.lower())) - {"what", "is", "the", "a", "an", "how", "why", "who", "tell", "me", "about"}
        if not query_words:
            return MetricResult(score=1.0, passed=True, reason="Empty query words")

        relevant_chunks = 0
        for ctx in contexts:
            ctx_lower = ctx.lower()
            ctx_words = [w for w in re.findall(r"\w+", ctx_lower) if w]
            overlap = query_words & set(ctx_words)
            acronym = "".join(w[0] for w in ctx_words)
            
            # Match word overlap, substring, or acronyms (e.g. RAG -> Retrieval Augmented Generation)
            if len(overlap) > 0 or any(w in ctx_lower or w in acronym for w in query_words):
                relevant_chunks += 1

        score = relevant_chunks / len(contexts)
        return MetricResult(
            score=round(score, 2),
            passed=score >= self.threshold,
            reason=f"{relevant_chunks}/{len(contexts)} contexts overlap with query terms",
        )

    def evaluate_faithfulness(self, response: str, contexts: List[str]) -> MetricResult:
        if not response or not contexts:
            return MetricResult(score=0.0, passed=False, reason="Missing response or contexts")

        combined_context = " ".join(contexts).lower()
        response_sentences = [s.strip() for s in re.split(r"[.!?]", response) if s.strip()]
        
        if not response_sentences:
            return MetricResult(score=1.0, passed=True, reason="No clear sentences in response")

        supported = 0
        for sentence in response_sentences:
            words = set(re.findall(r"\w+", sentence.lower()))
            # Remove common stop words for matching
            meaningful_words = {w for w in words if len(w) > 3}
            if not meaningful_words or any(w in combined_context for w in meaningful_words):
                supported += 1

        score = supported / len(response_sentences)
        return MetricResult(
            score=round(score, 2),
            passed=score >= self.threshold,
            reason=f"{supported}/{len(response_sentences)} statements supported by retrieved context",
        )

    def evaluate_answer_relevancy(self, query: str, response: str) -> MetricResult:
        query_words = set(re.findall(r"\w+", query.lower())) - {"what", "is", "the", "a", "an", "how", "why"}
        response_words = set(re.findall(r"\w+", response.lower()))

        if not query_words:
            return MetricResult(score=1.0, passed=True, reason="General query")

        overlap = query_words & response_words
        score = len(overlap) / len(query_words) if query_words else 1.0
        score = min(score * 1.2, 1.0) # Normalized boost

        return MetricResult(
            score=round(score, 2),
            passed=score >= self.threshold,
            reason=f"{len(overlap)} key terms matched between query and response",
        )

    def evaluate_hallucination(self, faithfulness_score: float) -> MetricResult:
        hallucination_score = round(1.0 - faithfulness_score, 2)
        passed = hallucination_score <= (1.0 - self.threshold)
        return MetricResult(
            score=hallucination_score,
            passed=passed,
            reason=f"Hallucination index is {hallucination_score}",
        )

    def evaluate_all(self, query: str, response: str, contexts: List[str]) -> EvaluationReport:
        c_rel = self.evaluate_context_relevance(query, contexts)
        faith = self.evaluate_faithfulness(response, contexts)
        a_rel = self.evaluate_answer_relevancy(query, response)
        hallu = self.evaluate_hallucination(faith.score)

        overall = round((c_rel.score + faith.score + a_rel.score + (1.0 - hallu.score)) / 4.0, 2)

        return EvaluationReport(
            query=query,
            response=response,
            contexts=contexts,
            faithfulness=faith,
            context_relevance=c_rel,
            answer_relevancy=a_rel,
            hallucination_score=hallu,
            overall_score=overall,
        )
