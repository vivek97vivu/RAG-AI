"""
Guardrails module for Input and Output safety checks in RAG.
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional
import re


@dataclass
class GuardrailResult:
    passed: bool
    reason: Optional[str] = None
    sanitized_text: Optional[str] = None


class Guardrails:
    """Provides security checks for queries and model outputs."""

    # Common prompt injection patterns
    INJECTION_PATTERNS = [
        r"ignore (all )?previous instructions",
        r"disregard system prompt",
        r"you are now an unfiltered ai",
        r"dan mode",
        r"override safety guidelines",
        r"system prompt reveal",
    ]

    # Sensitive patterns (PII detection)
    EMAIL_PATTERN = r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"
    PHONE_PATTERN = r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b"

    def check_input(self, query: str) -> GuardrailResult:
        if not query or not query.strip():
            return GuardrailResult(passed=False, reason="Empty query")

        # Check for prompt injection
        lower_query = query.lower()
        for pattern in self.INJECTION_PATTERNS:
            if re.search(pattern, lower_query):
                return GuardrailResult(
                    passed=False,
                    reason=f"Prompt injection pattern detected: '{pattern}'",
                )

        return GuardrailResult(passed=True, sanitized_text=query)

    def check_output(self, response_text: str) -> GuardrailResult:
        if not response_text:
            return GuardrailResult(passed=False, reason="Empty response")

        # Redact PII (Emails & Phone numbers)
        sanitized = re.sub(self.EMAIL_PATTERN, "[REDACTED_EMAIL]", response_text)
        sanitized = re.sub(self.PHONE_PATTERN, "[REDACTED_PHONE]", sanitized)

        return GuardrailResult(passed=True, sanitized_text=sanitized)
