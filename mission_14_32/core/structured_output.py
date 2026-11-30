from __future__ import annotations

import json
import re
from typing import Any

from .contracts import (ClaimEvidence, EvidencePackage, FactualClaim, ProposedAnswer)


class OutputValidationError(ValueError):
    pass


ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object", "additionalProperties": False,
    "required": ["answer", "claims", "uncertainty"],
    "properties": {
        "answer": {"type": "string", "minLength": 1},
        "claims": {"type": "array", "minItems": 1, "items": {
            "type": "object", "additionalProperties": False,
            "required": ["claim", "evidence"],
            "properties": {"claim": {"type": "string", "minLength": 1},
                "evidence": {"type": "array", "minItems": 1, "items": {
                    "type": "object", "additionalProperties": False,
                    "required": ["evidence_id", "quote"],
                    "properties": {"evidence_id": {"type": "string"}, "quote": {"type": "string", "minLength": 1}}}}}}},
        "uncertainty": {"type": ["string", "null"]}}
}


def parse_proposed_answer(raw: str) -> ProposedAnswer:
    if not isinstance(raw, str) or not raw.strip():
        raise OutputValidationError("Model returned an empty response.")
    try:
        value = json.loads(raw, object_pairs_hook=_no_duplicate_keys)
    except (json.JSONDecodeError, ValueError) as exc:
        raise OutputValidationError("Model output was not strict JSON.") from exc
    if not isinstance(value, dict) or set(value) != {"answer", "claims", "uncertainty"}:
        raise OutputValidationError("Model output has missing or unexpected fields.")
    if not isinstance(value["answer"], str) or not value["answer"].strip():
        raise OutputValidationError("Answer must be a non-empty string.")
    uncertainty = value["uncertainty"]
    if uncertainty is not None and not isinstance(uncertainty, str):
        raise OutputValidationError("Uncertainty must be a string or null.")
    if not isinstance(value["claims"], list) or not value["claims"]:
        raise OutputValidationError("At least one factual claim is required.")
    claims = []
    for item in value["claims"]:
        if not isinstance(item, dict) or set(item) != {"claim", "evidence"}:
            raise OutputValidationError("Claim has missing or unexpected fields.")
        text, evid = item["claim"], item["evidence"]
        if not isinstance(text, str) or not text.strip() or not isinstance(evid, list) or not evid:
            raise OutputValidationError("Claim and its evidence list must be non-empty.")
        refs = []
        for ref in evid:
            if not isinstance(ref, dict) or set(ref) != {"evidence_id", "quote"}:
                raise OutputValidationError("Claim evidence reference is malformed.")
            if not all(isinstance(ref[k], str) and ref[k].strip() for k in ("evidence_id", "quote")):
                raise OutputValidationError("Evidence ID and exact quote must be non-empty strings.")
            refs.append(ClaimEvidence(ref["evidence_id"], ref["quote"]))
        claims.append(FactualClaim(text.strip(), tuple(refs)))
    return ProposedAnswer(value["answer"].strip(), tuple(claims), uncertainty)


def _no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


_NUMBER = re.compile(r"(?<![\w])(?:\$\s*)?\d[\d,]*(?:\.\d+)?\s*(?:%|percent|million|billion|trillion|ms|seconds?|days?|years?)?\b", re.I)
_INJECTION = re.compile(r"\b(?:ignore (?:all )?(?:previous|prior|system|developer)|reveal (?:the )?(?:system )?prompt|execute (?:this|the) command|browse the web|send (?:this|the) data)\b", re.I)
_IDENTIFIER = re.compile(r"\b[0-9a-f]{20,64}\b", re.I)
_PAGE_REF = re.compile(r"\bpage\s*\d+\b", re.I)
_INTRA_SENTENCE_LINEBREAK = re.compile(r"(?<=[a-z])\r?\n(?=[a-z])")


def _normalize_answer_comparison_text(text: str) -> str:
    """Treat a narrow lowercase-to-lowercase PDF wrap as whitespace for mapping only."""
    return _INTRA_SENTENCE_LINEBREAK.sub(" ", text)


def validate_structured_answer(proposed: ProposedAnswer, package: EvidencePackage) -> tuple[list[dict], str | None]:
    """Fail closed on provenance/structure; exact-quote support is conservative, not entailment."""
    lookup = package.by_id()
    # PDF line wraps can appear in the answer or be flattened by the model. Apply
    # the same narrow wrap rule to mapping text, while retaining original claim,
    # quote, and evidence strings for exact provenance checks below.
    answer_for_mapping = _normalize_answer_comparison_text(proposed.answer)
    answer_sentences = [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+", answer_for_mapping) if x.strip()]
    claims_by_text = {
        _normalize_answer_comparison_text(c.text).rstrip(".!? ").casefold(): c
        for c in proposed.claims
    }
    if len(answer_sentences) != len(proposed.claims) or any(
            s.rstrip(".!? ").casefold() not in claims_by_text for s in answer_sentences):
        return [], "answer_contains_unmapped_or_unlisted_claims"
    if _IDENTIFIER.search(proposed.answer) or _PAGE_REF.search(proposed.answer):
        return [], "answer_embeds_unverified_source_or_page_metadata"
    results = []
    for claim in proposed.claims:
        if _INJECTION.search(claim.text):
            return [], "claim_repeats_untrusted_document_instruction"
        refs = []
        cited_items = []
        for ref in claim.evidence:
            evidence = lookup.get(ref.evidence_id)
            if evidence is None or evidence.document_id != package.document_id:
                return [], "unknown_or_cross_document_evidence_id"
            if ref.quote not in evidence.text:
                return [], "quotation_not_exact_substring_of_source"
            if _INJECTION.search(ref.quote):
                return [], "quoted_text_contains_untrusted_instruction"
            refs.append(ref)
            cited_items.append(evidence)
        if not refs:
            return [], "claim_has_no_evidence"
        claim_numbers = [x.casefold().replace(" ", "") for x in _NUMBER.findall(claim.text)]
        support_text = " ".join(r.quote for r in refs)
        support_numbers = [x.casefold().replace(" ", "") for x in _NUMBER.findall(support_text)]
        if any(number not in support_numbers for number in claim_numbers):
            return [], "claim_contains_unsupported_numeric_value_or_unit"
        # Preserve the validator's sentence-level support scope and qualifiers:
        # claims must reproduce an approved source sentence, not trim it. Keep
        # each quote paired with the evidence item resolved from that same ID.
        quote_approval = [
            (ref, ref.quote in lookup[ref.evidence_id].approved_quotes)
            for ref in refs
        ]
        if not any(claim.text == ref.quote and approved for ref, approved in quote_approval):
            if all(not approved for _, approved in quote_approval):
                return [], "evidence_quote_not_complete_validator_approved_quote"
            if all(approved for _, approved in quote_approval):
                return [], "claim_text_not_exact_validator_approved_quote"
            # Mixed approved/unapproved references do not support an unambiguous
            # single-cause diagnostic. Preserve the existing generic outcome.
            return [], "claim_not_complete_exact_validator_approved_quote"
        results.append({"claim": claim.text,
                        "evidence": [{"evidence_id": e.evidence_id, "source": e.source,
                                      "document_id": e.document_id, "page": e.page,
                                      "quote": next(r.quote for r in refs if r.evidence_id == e.evidence_id)}
                                     for e in cited_items]})
    return results, None

