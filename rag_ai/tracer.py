"""
Tracer and Observability module for tracking RAG execution steps.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
import time
import uuid


@dataclass
class Span:
    span_id: str
    name: str
    start_time: float
    end_time: Optional[float] = None
    duration_ms: Optional[float] = None
    attributes: Dict[str, Any] = field(default_factory=dict)
    status: str = "RUNNING"
    error: Optional[str] = None

    def finish(self, status: str = "OK", error: Optional[str] = None) -> None:
        self.end_time = time.time()
        self.duration_ms = round((self.end_time - self.start_time) * 1000, 2)
        self.status = status
        self.error = error


class Tracer:
    """Manages execution traces for RAG operations."""

    def __init__(self, trace_name: str = "rag_trace"):
        self.trace_id = str(uuid.uuid4())[:8]
        self.trace_name = trace_name
        self.spans: List[Span] = []
        self._active_spans: Dict[str, Span] = {}

    def start_span(self, name: str, attributes: Optional[Dict[str, Any]] = None) -> Span:
        span_id = str(uuid.uuid4())[:8]
        span = Span(
            span_id=span_id,
            name=name,
            start_time=time.time(),
            attributes=attributes or {},
        )
        self._active_spans[span_id] = span
        self.spans.append(span)
        return span

    def end_span(self, span: Span, status: str = "OK", error: Optional[str] = None) -> None:
        span.finish(status=status, error=error)
        if span.span_id in self._active_spans:
            del self._active_spans[span.span_id]

    def get_summary(self) -> Dict[str, Any]:
        total_duration = sum(s.duration_ms or 0 for s in self.spans)
        return {
            "trace_id": self.trace_id,
            "trace_name": self.trace_name,
            "total_spans": len(self.spans),
            "total_duration_ms": round(total_duration, 2),
            "spans": [
                {
                    "name": s.name,
                    "duration_ms": s.duration_ms,
                    "status": s.status,
                    "attributes": s.attributes,
                }
                for s in self.spans
            ],
        }
