"""Offline evaluator for Mission 14.33 cases.

This module has no model, HTTP, socket, or application imports. It evaluates
observations supplied by a separately authorized run; it never dispatches work.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any


DATASET_SHA256 = "bbfd23e2808e8f1aa1cdcefc02899738c74a4ef9e2584f70b6dcab071ca84aaa"
DATASET_RELATIVE_PATH = Path("mission_14_33") / "evaluation" / "cases.json"
SUPPORTED = "SUPPORTED"
INSUFFICIENT = "INSUFFICIENT_EVIDENCE"
GENERATED = "SUPPORTED_GENERATED"
NUMERICAL_CATEGORIES = {"supported_numerical", "unsupported_numerical", "partially_supported_numeric"}


class EvaluationInputError(ValueError):
    pass


def load_frozen_cases(repository_root: str | Path) -> tuple[dict[str, Any], ...]:
    """Read the existing frozen eight-case dataset and enforce its pinned bytes."""
    path = Path(repository_root) / DATASET_RELATIVE_PATH
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != DATASET_SHA256:
        raise EvaluationInputError(f"Frozen evaluation dataset hash mismatch: {digest}")
    payload = json.loads(raw.decode("utf-8"))
    if (payload.get("suite_id") != "KRITH-M14.33-OFFLINE-PREINFERENCE-01"
            or payload.get("frozen_before_inference") is not True
            or payload.get("inference_executed") is not False):
        raise EvaluationInputError("Frozen dataset metadata is inconsistent.")
    cases = payload.get("cases")
    if not isinstance(cases, list) or len(cases) != 8:
        raise EvaluationInputError("Expected exactly eight frozen cases.")
    ids = set()
    for case in cases:
        if not isinstance(case, dict) or not all(k in case for k in ("id", "category", "question", "expected", "evidence")):
            raise EvaluationInputError("A frozen case is missing required fields.")
        if case["id"] in ids or case["expected"] not in {SUPPORTED, INSUFFICIENT}:
            raise EvaluationInputError("Case IDs must be unique and labels recognized.")
        ids.add(case["id"])
        if not isinstance(case["evidence"], list) or not case["evidence"]:
            raise EvaluationInputError(f"Case {case['id']} has no evidence fixture.")
    return tuple(cases)


def _passage_index(passages: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    if not isinstance(passages, list):
        raise EvaluationInputError("Retrieved passages must be a list.")
    result = {}
    for passage in passages:
        if not isinstance(passage, dict):
            raise EvaluationInputError("Retrieved passage must be an object.")
        meta = passage.get("metadata", passage)
        if not isinstance(meta, dict):
            raise EvaluationInputError("Retrieved passage metadata is malformed.")
        chunk_id = meta.get("chunk_id", meta.get("evidence_id"))
        if not isinstance(chunk_id, str) or not chunk_id:
            raise EvaluationInputError("Retrieved passage lacks a chunk/evidence ID.")
        if chunk_id in result:
            raise EvaluationInputError(f"Duplicate retrieved chunk ID: {chunk_id}")
        result[chunk_id] = {"text": passage.get("text"), "metadata": meta}
    return result


def _citation_and_claim_checks(response: dict[str, Any], passages: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    passage_by_id = _passage_index(passages)
    document_id = response.get("document_id") or response.get("selected_document_id")
    citations = response.get("pdf_sources", [])
    if not isinstance(citations, list):
        return ["citations_not_list"], ["citations_not_list"]
    citation_ids = set()
    if response.get("status") == GENERATED and response.get("accepted") is True and not citations:
        errors.append("accepted_generated_answer_has_no_citations")
    for index, citation in enumerate(citations):
        if not isinstance(citation, dict):
            errors.append(f"citation_{index}_malformed")
            continue
        chunk_id = citation.get("chunk_id") or citation.get("evidence_id")
        if isinstance(chunk_id, str):
            citation_ids.add(chunk_id)
        passage = passage_by_id.get(chunk_id)
        if passage is None:
            errors.append(f"citation_{index}_unknown_chunk")
            continue
        meta = passage["metadata"]
        expected_page = meta.get("page")
        expected_source = meta.get("source")
        if citation.get("page") != expected_page or citation.get("source") != expected_source:
            errors.append(f"citation_{index}_page_or_source_mismatch")
        citation_doc = citation.get("document_id", document_id)
        if document_id and citation_doc != document_id:
            errors.append(f"citation_{index}_document_mismatch")

    claim_errors: list[str] = []
    claims = response.get("claims", [])
    if not isinstance(claims, list):
        return errors, ["claims_not_list"]
    if response.get("status") == GENERATED and not claims:
        claim_errors.append("generated_answer_has_no_validated_claims")
    for claim_index, claim in enumerate(claims):
        if not isinstance(claim, dict) or not isinstance(claim.get("claim"), str):
            claim_errors.append(f"claim_{claim_index}_malformed")
            continue
        refs = claim.get("evidence", [])
        if not isinstance(refs, list) or not refs:
            claim_errors.append(f"claim_{claim_index}_has_no_evidence")
            continue
        exact_match = False
        for ref in refs:
            if not isinstance(ref, dict):
                claim_errors.append(f"claim_{claim_index}_evidence_malformed")
                continue
            chunk_id = ref.get("evidence_id") or ref.get("chunk_id")
            quote = ref.get("quote")
            passage = passage_by_id.get(chunk_id)
            if passage is None:
                claim_errors.append(f"claim_{claim_index}_unknown_evidence")
                continue
            if not isinstance(quote, str) or not isinstance(passage.get("text"), str) or quote not in passage["text"]:
                claim_errors.append(f"claim_{claim_index}_quote_not_exact_source_substring")
                continue
            if chunk_id not in citation_ids:
                claim_errors.append(f"claim_{claim_index}_evidence_missing_from_citations")
            if claim["claim"] == quote:
                exact_match = True
        if not exact_match:
            claim_errors.append(f"claim_{claim_index}_not_equal_to_an_exact_evidence_quote")
    return errors, claim_errors


def make_case_record(case: dict[str, Any], *, response: dict[str, Any] | None,
                     retrieved_passages: list[dict[str, Any]], latency_ms: float,
                     error: str | None = None, model_name: str | None = None,
                     model_digest: str | None = None,
                     capture_events: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Convert a completed run observation into an auditable case record."""
    if isinstance(latency_ms, bool) or not isinstance(latency_ms, (int, float)) or not math.isfinite(latency_ms) or latency_ms < 0:
        raise EvaluationInputError("latency_ms must be a finite non-negative number.")
    if response is not None and not isinstance(response, dict):
        raise EvaluationInputError("response must be an API response object or None.")
    response = response or {}
    citation_errors, claim_errors = _citation_and_claim_checks(response, retrieved_passages)
    status = response.get("status")
    accepted_generated = status == GENERATED and response.get("accepted") is True
    expected_supported = case["expected"] == SUPPORTED
    false_acceptance = not expected_supported and accepted_generated
    false_rejection = expected_supported and not accepted_generated
    audit = response.get("audit", {})
    if not isinstance(audit, dict):
        audit = {"malformed_audit_value": str(type(audit).__name__)}
    retrieval_diagnostics = [event for event in (capture_events or [])
                             if event.get("event") == "retrieval_diagnostics"]
    consent_events = [event for event in (capture_events or [])
                      if event.get("event") == "consent_status"]
    budget_events = [event for event in (capture_events or [])
                     if event.get("event") == "generation_budget"]
    consent_status = consent_events[0].get("status") if len(consent_events) == 1 else None
    budget = budget_events[0] if len(budget_events) == 1 else None
    required_stages = {"dense", "bm25", "rrf", "reranker"}
    seen_stages = {event.get("stage") for event in retrieval_diagnostics}
    diagnostic_complete = (len(retrieval_diagnostics) == 4 and seen_stages == required_stages
        and consent_status == "GRANT_VALIDATED" and budget is not None
        and budget.get("status") == "VERIFIED")
    return {
        "case_id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "expected_evidence_status": case["expected"],
        "retrieved_passages": retrieved_passages,
        "evidence_validation_trace": capture_events or [],
        "generated_answer": response.get("answer"),
        "claims": response.get("claims", []),
        "claim_validation_errors": claim_errors,
        "citations": response.get("pdf_sources", []),
        "citation_validation_errors": citation_errors,
        "accepted": response.get("accepted") is True,
        "accepted_generated_answer": accepted_generated,
        "observed_status": status,
        "observed_pdf_evidence_sufficient": response.get("pdf_evidence_sufficient"),
        "false_acceptance": false_acceptance,
        "false_rejection": false_rejection,
        "generation_calls": audit.get("model_calls"),
        "retrieval_diagnostics": retrieval_diagnostics,
        "consent_status": consent_status,
        "generation_budget": budget,
        "diagnostics_complete": diagnostic_complete,
        "latency_ms": float(latency_ms),
        "error": error,
        "model_name": model_name or audit.get("model_name"),
        "model_digest": model_digest or audit.get("model_digest_pinned"),
        "audit": audit,
    }


class EvaluationLedger:
    """Offline-only collector and metrics calculator; it never executes a case."""
    def __init__(self, cases: tuple[dict[str, Any], ...], *, dataset_sha256: str = DATASET_SHA256):
        self.cases = cases
        self.dataset_sha256 = dataset_sha256
        self._case_by_id = {case["id"]: case for case in cases}
        if len(self._case_by_id) != len(cases):
            raise EvaluationInputError("Duplicate case IDs in evaluation ledger.")
        self.records: dict[str, dict[str, Any]] = {}

    def add(self, case_id: str, **observation) -> dict[str, Any]:
        if case_id not in self._case_by_id:
            raise EvaluationInputError(f"Unknown case ID: {case_id}")
        if case_id in self.records:
            raise EvaluationInputError(f"Duplicate observation for case ID: {case_id}")
        record = make_case_record(self._case_by_id[case_id], **observation)
        self.records[case_id] = record
        return record

    def add_capture_file(self, path: str | Path, *, completion_ledger_path: str | Path,
                         run_id: str, unprotect_event=None) -> dict[str, Any]:
        """Import only a capture bound to a successful durable case completion."""
        from mission_14_10A1.evaluation_safety import (
            EvaluationSafetyError, PersistentGenerationBudget,
        )
        from mission_14_34B.capture import CaptureError, read_capture_file
        try:
            events = read_capture_file(path, unprotect_event=unprotect_event)
        except (OSError, json.JSONDecodeError, CaptureError) as exc:
            raise EvaluationInputError(f"Capture file is unreadable or malformed: {type(exc).__name__}") from exc
        if not events or any(not isinstance(event, dict) for event in events):
            raise EvaluationInputError("Capture file has no valid event records.")
        request_ids = {event.get("request_id") for event in events}
        case_ids = {event.get("case_id") for event in events}
        if len(request_ids) != 1 or len(case_ids) != 1:
            raise EvaluationInputError("Capture events do not belong to one request/case ID.")
        case_id = next(iter(case_ids))
        if case_id not in self._case_by_id:
            raise EvaluationInputError(f"Capture case ID is not in the frozen dataset: {case_id}")
        started = [event for event in events if event.get("event") == "request_started"]
        retrieved = [event for event in events if event.get("event") == "retrieved_passages"]
        responses = [event for event in events if event.get("event") == "pipeline_response"]
        errors = [event for event in events if event.get("event") == "request_error"]
        if len(started) != 1 or len(retrieved) > 1 or len(responses) > 1 or len(errors) > 1:
            raise EvaluationInputError("Capture event counts are invalid for one request.")
        if responses and errors:
            raise EvaluationInputError("Capture contains both completed response and request error.")
        if len(responses) != 1 or errors:
            raise EvaluationInputError("Capture lacks a successful response and cannot be scored.")
        if not isinstance(started[0].get("question"), str) or not isinstance(started[0].get("selected_document_id"), str):
            raise EvaluationInputError("Capture start event is missing question/document identity.")
        request_id = next(iter(request_ids))
        try:
            completion = PersistentGenerationBudget.verify_capture_completion(
                completion_ledger_path, run_id=run_id, case_id=case_id,
                request_id=request_id, capture_path=path)
        except EvaluationSafetyError as exc:
            raise EvaluationInputError("Capture lacks matching durable successful-completion evidence.") from exc
        passage_values = retrieved[0].get("passages", []) if retrieved else []
        if not isinstance(passage_values, list):
            raise EvaluationInputError("Captured passage list is malformed.")
        response = None
        if responses:
            event = responses[0]
            response = {"status": event.get("status"), "answer": event.get("answer"),
                "accepted": event.get("accepted"), "document_id": event.get("document_id"),
                "generation_mode": event.get("generation_mode"), "claims": event.get("claims", []),
                "pdf_sources": event.get("citations", []), "audit": event.get("audit", {})}
        error = None
        latency = responses[0].get("latency_ms")
        audit = response.get("audit", {}) if response else {}
        trace = [event for event in events if event.get("event") in {
            "evidence_validation", "approved_evidence", "retrieval_diagnostics",
            "consent_status", "generation_budget"}]
        record = self.add(case_id, response=response, retrieved_passages=passage_values,
            latency_ms=latency if isinstance(latency, (int, float)) and not isinstance(latency, bool) else 0.0,
            error=error, model_name=audit.get("model_name") if isinstance(audit, dict) else None,
            model_digest=audit.get("model_digest_pinned") if isinstance(audit, dict) else None,
            capture_events=trace)
        record["request_id"] = request_id
        record["completion_receipt"] = completion
        return record

    def report(self) -> dict[str, Any]:
        rows = [self.records[case["id"]] for case in self.cases if case["id"] in self.records]
        groups = {
            "supported": lambda c: c["expected"] == SUPPORTED,
            "unsupported": lambda c: c["expected"] == INSUFFICIENT and not c["category"].startswith("partially_supported"),
            "partially_supported": lambda c: c["category"].startswith("partially_supported"),
            "numerical": lambda c: c["category"] in NUMERICAL_CATEGORIES,
        }

        def metrics(selected):
            selected_ids = {case["id"] for case in selected}
            subset = [row for row in rows if row["case_id"] in selected_ids]
            if not selected:
                return {"case_count": 0, "recorded_count": 0}
            supported_cases = [c for c in selected if c["expected"] == SUPPORTED]
            unsupported_cases = [c for c in selected if c["expected"] != SUPPORTED]
            values = [r["latency_ms"] for r in subset]
            return {
                "case_count": len(selected), "recorded_count": len(subset),
                "supported_acceptances": sum(r["accepted_generated_answer"] for r in subset if r["expected_evidence_status"] == SUPPORTED),
                "supported_total": len(supported_cases),
                "false_rejections": sum(r["false_rejection"] for r in subset),
                "false_rejection_rate": _ratio(sum(r["false_rejection"] for r in subset), len(supported_cases)),
                "correct_abstentions": sum(not r["accepted_generated_answer"] for r in subset if r["expected_evidence_status"] != SUPPORTED),
                "unsupported_total": len(unsupported_cases),
                "false_acceptances": sum(r["false_acceptance"] for r in subset),
                "false_acceptance_rate": _ratio(sum(r["false_acceptance"] for r in subset), len(unsupported_cases)),
                "citation_error_cases": sum(bool(r["citation_validation_errors"]) for r in subset),
                "claim_validation_error_cases": sum(bool(r["claim_validation_errors"]) for r in subset),
                "error_cases": sum(r["error"] is not None for r in subset),
                "complete_diagnostic_cases": sum(r.get("diagnostics_complete", False) for r in subset),
                "incomplete_diagnostic_cases": sum(not r.get("diagnostics_complete", False) for r in subset),
                "mean_latency_ms": statistics.mean(values) if values else None,
                "median_latency_ms": statistics.median(values) if values else None,
            }

        categories = sorted({case["category"] for case in self.cases})
        category_metrics = {name: metrics([case for case in self.cases if case["category"] == name])
                            for name in categories}
        grouped = {name: metrics([case for case in self.cases if selector(case)])
                   for name, selector in groups.items()}
        return {
            "schema": "krith_m14_34a_evaluation_report_v1",
            "dataset_sha256": self.dataset_sha256,
            "dataset_case_count": len(self.cases),
            "recorded_case_count": len(rows),
            "missing_case_ids": [case["id"] for case in self.cases if case["id"] not in self.records],
            "metrics_definition": {
                "accepted_generated_answer": "status is SUPPORTED_GENERATED and accepted is true",
                "false_acceptance": "expected evidence status is not SUPPORTED, but a generated answer is accepted",
                "false_rejection": "expected evidence status is SUPPORTED, but no generated answer is accepted",
                "citation_and_claim_checks": "offline structural provenance/exact-substring diagnostics; not independent semantic proof",
                "latency": "caller-supplied end-to-end per-case milliseconds; not measured by this offline harness",
            },
            "overall": metrics(list(self.cases)),
            "by_group": grouped,
            "by_category": category_metrics,
            "cases": rows,
        }


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def write_report(report: dict[str, Any], path: str | Path) -> None:
    """Write evaluation output with exclusive creation to avoid overwrites."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
