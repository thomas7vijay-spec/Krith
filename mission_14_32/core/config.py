from __future__ import annotations

from dataclasses import dataclass
import os
import re
from urllib.parse import urlsplit


PINNED_MODEL_NAME = "llama3.1:latest"
PINNED_MODEL_DIGEST = "46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e"


@dataclass(frozen=True)
class InferenceSettings:
    enabled: bool = False
    model_name: str = PINNED_MODEL_NAME
    expected_digest: str = PINNED_MODEL_DIGEST
    endpoint: str = "http://127.0.0.1:11434"
    context_budget: int = 8192
    max_generation_tokens: int = 768
    temperature: float = 0.0
    connect_timeout_seconds: float = 3.0
    read_timeout_seconds: float = 120.0
    max_concurrent_requests: int = 1
    max_evidence_items: int = 7
    max_evidence_chars: int = 12000

    def validate(self) -> None:
        parsed = urlsplit(self.endpoint)
        if (parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or parsed.port != 11434
                or parsed.path not in {"", "/"} or parsed.username or parsed.password
                or parsed.query or parsed.fragment):
            raise ValueError("Ollama endpoint must be exactly http://127.0.0.1:11434.")
        if not self.model_name or re.fullmatch(r"[0-9a-fA-F]{64}", self.expected_digest or "") is None:
            raise ValueError("A model name and a 64-character expected digest are required.")
        if (type(self.context_budget) is not int or self.context_budget < 512
                or type(self.max_generation_tokens) is not int or self.max_generation_tokens < 1
                or not 0 <= self.temperature <= 2
                or self.connect_timeout_seconds <= 0 or self.read_timeout_seconds <= 0
                or type(self.max_concurrent_requests) is not int or self.max_concurrent_requests < 1
                or type(self.max_evidence_items) is not int or self.max_evidence_items < 1
                or type(self.max_evidence_chars) is not int or self.max_evidence_chars < 256):
            raise ValueError("Invalid local inference limits.")

    @classmethod
    def from_environment(cls) -> "InferenceSettings":
        """Inference is opt-in; startup never checks Ollama or invokes a model."""
        try:
            cfg = cls(
                enabled=os.environ.get("KRITH_M1432_AI_ENABLED") == "1",
                model_name=os.environ.get("KRITH_M1432_MODEL_NAME", PINNED_MODEL_NAME),
                expected_digest=os.environ.get("KRITH_M1432_MODEL_DIGEST", PINNED_MODEL_DIGEST),
                context_budget=int(os.environ.get("KRITH_M1432_CONTEXT_BUDGET", "8192")),
                max_generation_tokens=int(os.environ.get("KRITH_M1432_MAX_TOKENS", "768")),
                temperature=float(os.environ.get("KRITH_M1432_TEMPERATURE", "0")),
                connect_timeout_seconds=float(os.environ.get("KRITH_M1432_CONNECT_TIMEOUT", "3")),
                read_timeout_seconds=float(os.environ.get("KRITH_M1432_READ_TIMEOUT", "120")),
                max_concurrent_requests=int(os.environ.get("KRITH_M1432_MAX_CONCURRENT", "1")),
            )
        except ValueError as exc:
            raise ValueError("Mission 14.32 inference environment settings are malformed.") from exc
        cfg.validate()
        return cfg

