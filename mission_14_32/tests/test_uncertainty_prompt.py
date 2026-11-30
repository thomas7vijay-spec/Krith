from __future__ import annotations

import json
import threading

import pytest

from mission_14_32.core.approval import SessionApprovalRegistry
from mission_14_32.core.config import InferenceSettings, PINNED_MODEL_DIGEST
from mission_14_32.core.contracts import GENERATION_VALIDATION_FAILED, SUPPORTED_GENERATED
from mission_14_32.core.ollama import LocalOllamaClient
from mission_14_32.core.pipeline import GroundedAnswerPipeline
from mission_14_32.backend.api import _redact_unaccepted_ai_response, _serialize
from mission_14_32.app.ui import GroundedAIDesktop


DOC_ID = "synthetic-doc"
CHUNK_ID = "synthetic-h02-chunk"
QUESTION = "What temperature condition stops the pump, and what alarm is recorded?"
QUOTE = (
    "When a reading is above 82 C in three consecutive samples, the controller "
    "stops the pump and records alarm code H3."
)
PASSAGE = (
    "The F-12 controller samples inlet temperature every 10 seconds. " + QUOTE
)
NO_UNCERTAINTY = object()
RAW_RESPONSE_UNSET = object()


class Response:
    status_code = 200

    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        return None

    def json(self):
        return self.body


class FakeRetriever:
    def document(self, document_id):
        assert document_id == DOC_ID
        return {"document_id": DOC_ID, "page_count": 1, "source_sha256": "synthetic"}

    def query(self, document_id, question):
        assert document_id == DOC_ID
        assert question == QUESTION
        return [{
            "text": PASSAGE,
            "metadata": {"document_id": DOC_ID, "page": 1,
                         "chunk_id": CHUNK_ID, "source": "synthetic.pdf"},
        }]


def run_synthetic_response(uncertainty=NO_UNCERTAINTY, *, extra_claim: str | None = None,
                           raw_response=RAW_RESPONSE_UNSET, cancelled=None):
    claims = [{
        "claim": QUOTE,
        "evidence": [{"evidence_id": CHUNK_ID, "quote": QUOTE}],
    }]
    answer = QUOTE
    if extra_claim is not None:
        answer += " " + extra_claim
        claims.append({
            "claim": extra_claim,
            "evidence": [{"evidence_id": CHUNK_ID, "quote": QUOTE}],
        })
    proposed = {"answer": answer, "claims": claims}
    if uncertainty is not NO_UNCERTAINTY:
        proposed["uncertainty"] = uncertainty
    raw = json.dumps(proposed) if raw_response is RAW_RESPONSE_UNSET else raw_response

    dispatched = []
    registry = SessionApprovalRegistry()
    session_id = "synthetic-session-123"
    token = registry.issue_after_confirmation(session_id, model_name="llama3.1:latest")

    def fake_get(url, **kwargs):
        assert url == "http://127.0.0.1:11434/api/tags"
        return Response({"models": [{"name": "llama3.1:latest", "digest": PINNED_MODEL_DIGEST}]})

    def fake_post(url, **kwargs):
        assert url == "http://127.0.0.1:11434/api/generate"
        dispatched.append(kwargs["json"])
        return Response({"response": raw})

    client = LocalOllamaClient(InferenceSettings(enabled=True), get=fake_get, post=fake_post,
                               approval_registry=registry)
    pipeline = GroundedAnswerPipeline(retriever=FakeRetriever(),
        settings=InferenceSettings(enabled=True), approval_registry=registry, ollama=client)
    result = pipeline.run(question=QUESTION, document_id=DOC_ID, mode="ai",
                          session_id=session_id, approval_token=token, cancelled=cancelled)
    return result, dispatched


def serialize_and_render(result):
    payload = _serialize(QUESTION, result, "synthetic-request-001")
    app = object.__new__(GroundedAIDesktop)
    captured = {}
    app._finish = lambda status, text: captured.update(status=status, text=text)
    app._render_grounded_answer(payload)
    return payload, captured


def test_outgoing_ollama_request_contains_explicit_json_null_instruction():
    result, dispatched = run_synthetic_response(None)

    assert result.status == SUPPORTED_GENERATED
    assert len(dispatched) == 1
    prompt = json.loads(dispatched[0]["prompt"])
    instruction = prompt["system_instructions"]
    assert (
        "When the supplied evidence supports every part of the answer, set uncertainty to JSON null. "
        "When the evidence is insufficient, set uncertainty to a concise explanation of what is missing. "
        "Never fabricate a claim."
    ) in instruction
    assert "complete approved quotation for its evidence ID" in instruction


@pytest.mark.parametrize("uncertainty", [None, "", "   "])
def test_no_uncertainty_values_reach_supported_generated(uncertainty):
    result, _ = run_synthetic_response(uncertainty)

    assert result.status == SUPPORTED_GENERATED
    assert result.accepted is True


@pytest.mark.parametrize("uncertainty", [
    "none",
    "The passage does not establish the answer.",
])
def test_nonempty_uncertainty_still_triggers_deterministic_fallback(uncertainty):
    result, _ = run_synthetic_response(uncertainty)

    assert result.status == GENERATION_VALIDATION_FAILED
    assert result.accepted is False
    assert result.audit["reason"] == "model_reported_uncertainty"
    assert "Deterministic evidence preview" not in result.answer
    assert QUOTE in result.answer


def test_null_uncertainty_does_not_allow_an_unsupported_claim():
    result, _ = run_synthetic_response(
        None, extra_claim="The controller also shuts down during a lunar eclipse."
    )

    assert result.status == GENERATION_VALIDATION_FAILED
    assert result.accepted is False
    assert result.audit["reason"] != "model_reported_uncertainty"
    assert result.audit["reason"] == "claim_text_not_exact_validator_approved_quote"


@pytest.mark.parametrize(("raw", "legacy_reason"), [
    ("not valid JSON { synthetic raw output", "Model output was not strict JSON."),
    (json.dumps({
        "answer": QUOTE,
        "claims": [{"claim": QUOTE,
                    "evidence": [{"evidence_id": CHUNK_ID, "quote": QUOTE}]}],
        # Required uncertainty field intentionally omitted.
    }), "Model output has missing or unexpected fields."),
])
def test_structured_output_failures_use_stable_code_through_api_and_ui(raw, legacy_reason):
    result, dispatched = run_synthetic_response(raw_response=raw)

    assert result.status == GENERATION_VALIDATION_FAILED
    assert result.audit["reason"] == legacy_reason
    assert result.audit["pipeline_failure_reason"] == "structured_output_invalid"
    assert result.audit["model_calls"] == 1
    assert len(dispatched) == 1
    payload, rendered = serialize_and_render(result)
    assert payload["audit"]["reason"] == legacy_reason
    assert payload["audit"]["pipeline_failure_reason"] == "structured_output_invalid"
    assert payload["request_id"] == "synthetic-request-001"
    assert rendered["status"].startswith("Generated answer failed validation")
    assert rendered["status"].endswith("deterministic preview shown")
    assert rendered["text"].endswith(
        "Reason: The model response did not match the required structured-answer format.")
    assert raw not in rendered["text"]
    assert "DETERMINISTIC EVIDENCE DEMO" in rendered["text"]
    assert "synthetic.pdf, page 1" in rendered["text"]
    redacted = _redact_unaccepted_ai_response(result)
    assert redacted.audit["pipeline_failure_reason"] == "structured_output_invalid"


def test_pre_dispatch_cancellation_has_stable_code_and_zero_generation_calls():
    cancelled = threading.Event()
    cancelled.set()
    result, dispatched = run_synthetic_response(cancelled=cancelled)

    assert result.status == GENERATION_VALIDATION_FAILED
    assert result.audit["reason"] == "cancelled"
    assert result.audit["cancelled"] is True
    assert result.audit["model_calls"] == 0
    assert dispatched == []
    payload, rendered = serialize_and_render(result)
    assert payload["audit"]["reason"] == "cancelled"
    assert rendered["text"].endswith(
        "Reason: Generation was canceled before a verified answer was produced.")
    assert "Generation was cancelled before dispatch." in rendered["text"]
