"""Evidence-aware deterministic response adapter; no model calls."""
from __future__ import annotations

from dataclasses import dataclass

from mission_14_31.core.evidence import (
    INSUFFICIENT, SUPPORTED, SYSTEM_ERROR, UNAVAILABLE,
    ValidationResult, validate_citations, validate_evidence,
)


@dataclass(frozen=True)
class EvidenceResponse:
    answer: str
    accepted: bool
    status: str
    evidence_sufficient: bool
    audit: dict
    citations: list[dict]


class EvidenceAwareDemoGenerator:
    mode = "EVIDENCE_AWARE_DETERMINISTIC_DEMO"

    def generate(self, question: str, passages: list[dict], *, document_id: str, page_count: int) -> EvidenceResponse:
        result = validate_evidence(question, passages, selected_document_id=document_id, page_count=page_count)
        if result.status == SYSTEM_ERROR:
            return EvidenceResponse("Krith could not validate the selected document evidence.", False,
                                   SYSTEM_ERROR, False, self._audit(result), [])
        if result.status == INSUFFICIENT:
            return EvidenceResponse("The selected document does not provide sufficient evidence to answer this question.",
                                   True, INSUFFICIENT, False, self._audit(result), [])
        if result.status == UNAVAILABLE:
            return EvidenceResponse("Krith could not reliably verify whether the retrieved evidence answers this question.",
                                   False, UNAVAILABLE, False, self._audit(result), [])
        citations, error = validate_citations(result, selected_document_id=document_id,
                                               page_count=page_count, retrieved=passages)
        if error:
            failed = ValidationResult(SYSTEM_ERROR, "Krith could not validate citation provenance.", reason=error)
            return EvidenceResponse("Krith could not validate the selected document evidence.", False,
                                   SYSTEM_ERROR, False, self._audit(failed), [])
        quotes = [item["text"] for item in result.supporting_quotes]
        if not quotes:
            failed = ValidationResult(SYSTEM_ERROR, "A supporting quote was not available.", reason="missing_supporting_quote")
            return EvidenceResponse("Krith could not validate the selected document evidence.", False,
                                   SYSTEM_ERROR, False, self._audit(failed), [])
        answer = "DETERMINISTIC EVIDENCE DEMO — not an AI-generated answer\n\n" + "\n\n".join(f'“{quote}”' for quote in quotes)
        return EvidenceResponse(answer, True, SUPPORTED, True, self._audit(result), citations)

    @staticmethod
    def _audit(result: ValidationResult) -> dict:
        return {"validator": "deterministic_rule_v1", "status": result.status,
                "reason": result.reason, "requirements": list(result.requirements),
                "semantic_model_used": False, "semantic_entailment_verified": False}
