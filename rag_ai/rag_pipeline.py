"""
Main RAG Pipeline Module connecting vector store, generator, tracer, guardrails, and evaluator.
"""

from typing import List, Dict, Any, Optional
import os
from .config import Config
from .document_loader import Document, DocumentLoader, RecursiveTextSplitter
from .vector_store import VectorStore
from .tracer import Tracer
from .guardrails import Guardrails
from .evaluator import Evaluator, EvaluationReport


class RAGPipeline:
    """End-to-End RAG Application Pipeline."""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.splitter = RecursiveTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        self.vector_store = VectorStore()
        self.guardrails = Guardrails()
        self.evaluator = Evaluator(threshold=self.config.eval_threshold)

    def ingest_documents(self, documents: List[Document], tracer: Optional[Tracer] = None) -> int:
        span = tracer.start_span("IngestDocuments", {"num_docs": len(documents)}) if tracer else None
        
        split_docs = self.splitter.split_documents(documents)
        self.vector_store.add_documents(split_docs)

        if span:
            span.attributes["total_chunks"] = len(split_docs)
            tracer.end_span(span, status="OK")

        return len(split_docs)

    def _generate_response(self, query: str, contexts: List[str]) -> str:
        """Simulate or call LLM provider to synthesize response grounded in context."""
        if not contexts:
            return "I apologize, but I couldn't find relevant information in the provided context to answer your question."

        combined = " ".join(contexts)
        
        # Simple extraction-synthesis engine for local/offline run
        query_words = set(query.lower().split()) - {"what", "is", "the", "a", "an", "how", "why", "who", "tell", "me", "about"}
        matched_sentences = []
        
        for sentence in combined.split("."):
            s_clean = sentence.strip()
            if not s_clean:
                continue
            s_words = set(s_clean.lower().split())
            if query_words & s_words:
                matched_sentences.append(s_clean)

        if matched_sentences:
            return ". ".join(matched_sentences[:2]) + "."
        
        return f"Based on the context: {contexts[0][:200]}..."

    def query(self, user_query: str, trace_enabled: bool = True) -> Dict[str, Any]:
        tracer = Tracer(trace_name="rag_query_execution") if trace_enabled else None
        
        # Step 1: Input Guardrails
        guard_span = tracer.start_span("InputGuardrail") if tracer else None
        input_guard = self.guardrails.check_input(user_query)
        if guard_span:
            tracer.end_span(guard_span, status="OK" if input_guard.passed else "BLOCKED")

        if not input_guard.passed:
            return {
                "query": user_query,
                "response": f"Query blocked by security guardrails: {input_guard.reason}",
                "contexts": [],
                "blocked": True,
                "trace": tracer.get_summary() if tracer else None,
                "evaluation": None,
            }

        # Step 2: Vector Search Retrieval
        retrieval_span = tracer.start_span("Retrieval", {"top_k": self.config.top_k}) if tracer else None
        results = self.vector_store.similarity_search(user_query, top_k=self.config.top_k)
        retrieved_docs = [doc for doc, score in results]
        contexts = [doc.page_content for doc in retrieved_docs]
        
        if retrieval_span:
            retrieval_span.attributes["retrieved_count"] = len(retrieved_docs)
            tracer.end_span(retrieval_span, status="OK")

        # Step 3: LLM Response Generation
        gen_span = tracer.start_span("Generation") if tracer else None
        raw_response = self._generate_response(user_query, contexts)
        if gen_span:
            tracer.end_span(gen_span, status="OK")

        # Step 4: Output Guardrails
        out_guard_span = tracer.start_span("OutputGuardrail") if tracer else None
        output_guard = self.guardrails.check_output(raw_response)
        final_response = output_guard.sanitized_text or raw_response
        if out_guard_span:
            tracer.end_span(out_guard_span, status="OK")

        # Step 5: Metric Evaluation
        eval_span = tracer.start_span("Evaluation") if tracer else None
        eval_report = self.evaluator.evaluate_all(user_query, final_response, contexts)
        if eval_span:
            eval_span.attributes["overall_score"] = eval_report.overall_score
            tracer.end_span(eval_span, status="OK")

        return {
            "query": user_query,
            "response": final_response,
            "contexts": contexts,
            "blocked": False,
            "evaluation": eval_report,
            "trace": tracer.get_summary() if tracer else None,
        }
