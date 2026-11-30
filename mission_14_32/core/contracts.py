from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


SUPPORTED_GENERATED = "SUPPORTED_GENERATED"
DETERMINISTIC_DEMO = "DETERMINISTIC_EVIDENCE_DEMO"
INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
INFERENCE_APPROVAL_REQUIRED = "INFERENCE_APPROVAL_REQUIRED"
GENERATION_VALIDATION_FAILED = "GENERATION_VALIDATION_FAILED"
MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
SYSTEM_ERROR = "SYSTEM_ERROR"
VALIDATION_UNAVAILABLE = "VALIDATION_UNAVAILABLE"


@dataclass(frozen=True)
class EvidenceRef:
    evidence_id: str
    document_id: str
    source: str
    page: int
    text: str
    approved_quotes: tuple[str, ...] = ()

    def public(self) -> dict[str, Any]:
        return {"evidence_id": self.evidence_id, "document_id": self.document_id,
                "source": self.source, "page": self.page}


@dataclass(frozen=True)
class EvidencePackage:
    document_id: str
    question: str
    items: tuple[EvidenceRef, ...]

    def by_id(self) -> dict[str, EvidenceRef]:
        return {item.evidence_id: item for item in self.items}

    def prompt_items(self) -> list[dict[str, Any]]:
        return [{"evidence_id": x.evidence_id, "document_id": x.document_id,
                 "source": x.source, "page": x.page, "text": x.text,
                 "approved_quotes": list(x.approved_quotes)} for x in self.items]


@dataclass(frozen=True)
class ClaimEvidence:
    evidence_id: str
    quote: str


@dataclass(frozen=True)
class FactualClaim:
    text: str
    evidence: tuple[ClaimEvidence, ...]


@dataclass(frozen=True)
class ProposedAnswer:
    answer: str
    claims: tuple[FactualClaim, ...]
    uncertainty: str | None = None


@dataclass(frozen=True)
class PipelineResponse:
    status: str
    answer: str
    accepted: bool
    document_id: str
    citations: tuple[dict[str, Any], ...] = ()
    claims: tuple[dict[str, Any], ...] = ()
    audit: dict[str, Any] = field(default_factory=dict)
    generation_mode: str = DETERMINISTIC_DEMO

