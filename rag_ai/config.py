"""
Configuration module for RAG-AI system settings.
"""

import os
from dataclasses import dataclass, field
from typing import Optional, Dict, Any

try:
    import tomllib
except ImportError:
    try:
        import tomli as tomllib
    except ImportError:
        import toml as tomllib


@dataclass
class Config:
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k: int = 3
    embedding_dim: int = 384
    sim_threshold: float = 0.2
    api_key: Optional[str] = field(default_factory=lambda: os.getenv("OPENAI_API_KEY") or os.getenv("GEMINI_API_KEY"))
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "mock"))
    eval_threshold: float = 0.7

    @staticmethod
    def load_features(features_path: str = "features.toml") -> Dict[str, Any]:
        if os.path.exists(features_path):
            with open(features_path, "rb") as f:
                return tomllib.load(f)
        return {}

