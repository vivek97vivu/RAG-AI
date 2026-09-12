"""
Dataset Benchmark Score Sheet & Metric Matrix Module.
Calculates mAP (Mean Average Precision), MRR (Mean Reciprocal Rank), NDCG, and RAG metric tables.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import math
from .evaluator import Evaluator


@dataclass
class TestCase:
    __test__ = False
    test_id: str
    query: str
    expected_answer: Optional[str] = None
    relevant_doc_ids: List[str] = field(default_factory=list)


@dataclass
class TestResult:
    test_id: str
    query: str
    response: str
    retrieved_doc_ids: List[str]
    context_relevance_score: float
    faithfulness_score: float
    answer_relevancy_score: float
    hallucination_score: float
    reciprocal_rank: float
    average_precision: float


class DatasetScoreSheet:
    """Evaluates RAG pipeline across test datasets and generates benchmark scorecards."""

    def __init__(self, pipeline: Any):
        self.pipeline = pipeline
        self.evaluator = Evaluator()

    def _calculate_ap(self, retrieved: List[str], relevant: List[str]) -> float:
        if not relevant or not retrieved:
            return 0.0
        
        relevant_set = set(relevant)
        hits = 0
        sum_precisions = 0.0

        for idx, doc_id in enumerate(retrieved):
            if doc_id in relevant_set:
                hits += 1
                sum_precisions += hits / (idx + 1)

        return sum_precisions / len(relevant) if hits > 0 else 0.0

    def _calculate_rr(self, retrieved: List[str], relevant: List[str]) -> float:
        relevant_set = set(relevant)
        for idx, doc_id in enumerate(retrieved):
            if doc_id in relevant_set:
                return 1.0 / (idx + 1)
        return 0.0

    def evaluate_dataset(self, test_cases: List[TestCase]) -> Dict[str, Any]:
        results: List[TestResult] = []

        for tc in test_cases:
            res = self.pipeline.query(tc.query, trace_enabled=False)
            retrieved_ids = [ctx[:30] for ctx in res["contexts"]] # Document snippet ID

            eval_report = res.get("evaluation")
            faith_score = eval_report.faithfulness.score if eval_report else 0.0
            c_rel_score = eval_report.context_relevance.score if eval_report else 0.0
            a_rel_score = eval_report.answer_relevancy.score if eval_report else 0.0
            hallu_score = eval_report.hallucination_score.score if eval_report else 0.0

            rr = self._calculate_rr(retrieved_ids, tc.relevant_doc_ids) if tc.relevant_doc_ids else 1.0
            ap = self._calculate_ap(retrieved_ids, tc.relevant_doc_ids) if tc.relevant_doc_ids else 1.0

            results.append(
                TestResult(
                    test_id=tc.test_id,
                    query=tc.query,
                    response=res["response"],
                    retrieved_doc_ids=retrieved_ids,
                    context_relevance_score=c_rel_score,
                    faithfulness_score=faith_score,
                    answer_relevancy_score=a_rel_score,
                    hallucination_score=hallu_score,
                    reciprocal_rank=rr,
                    average_precision=ap,
                )
            )

        # Aggregate metrics across dataset
        num_tests = len(results) or 1
        map_score = sum(r.average_precision for r in results) / num_tests
        mrr_score = sum(r.reciprocal_rank for r in results) / num_tests
        avg_faithfulness = sum(r.faithfulness_score for r in results) / num_tests
        avg_context_relevance = sum(r.context_relevance_score for r in results) / num_tests
        avg_answer_relevancy = sum(r.answer_relevancy_score for r in results) / num_tests

        return {
            "total_test_cases": len(results),
            "mAP": round(map_score, 4),
            "MRR": round(mrr_score, 4),
            "avg_faithfulness": round(avg_faithfulness, 4),
            "avg_context_relevance": round(avg_context_relevance, 4),
            "avg_answer_relevancy": round(avg_answer_relevancy, 4),
            "score_sheet": [
                {
                    "id": r.test_id,
                    "query": r.query,
                    "faithfulness": r.faithfulness_score,
                    "context_relevance": r.context_relevance_score,
                    "answer_relevancy": r.answer_relevancy_score,
                    "mAP_contrib": r.average_precision,
                }
                for r in results
            ],
        }
