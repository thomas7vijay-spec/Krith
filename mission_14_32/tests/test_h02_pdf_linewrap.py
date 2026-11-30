from __future__ import annotations

import json

import pytest

from mission_14_32.core.approval import SessionApprovalRegistry
from mission_14_32.core.config import InferenceSettings, PINNED_MODEL_DIGEST
from mission_14_32.core.contracts import (ClaimEvidence, EvidencePackage, EvidenceRef,
    FactualClaim, GENERATION_VALIDATION_FAILED, ProposedAnswer, SUPPORTED_GENERATED)
from mission_14_32.core.ollama import LocalOllamaClient
from mission_14_32.core.pipeline import GroundedAnswerPipeline
from mission_14_32.core.structured_output import validate_structured_answer
from mission_14_32.backend.api import _serialize
from mission_14_32.app.ui import GroundedAIDesktop


DOC_ID = "synthetic-h02-document"
CHUNK_ID = "synthetic-h02-page-one"
QUESTION = "What temperature condition stops the pump, and what alarm is recorded?"
QUOTE = (
    "When a reading is above 82 C in three consecutive samples, the controller "
    "stops the pump\nand records alarm code H3."
)
PASSAGE = (
    "The F-12 controller samples inlet temperature every 10 seconds.\n" + QUOTE
)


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
        return [{"text": PASSAGE,
                 "metadata": {"document_id": DOC_ID, "page": 1,
                              "chunk_id": CHUNK_ID, "source": "synthetic.pdf"}}]


def run_response(*, answer=QUOTE, claim=QUOTE, evidence_quote=QUOTE, raw_response=None):
    raw = raw_response or json.dumps({
        "answer": answer,
        "claims": [{"claim": claim, "evidence": [{"evidence_id": CHUNK_ID,
                                                     "quote": evidence_quote}]}],
        "uncertainty": None,
    })
    dispatched = []
    registry = SessionApprovalRegistry()
    session_id = "synthetic-h02-session"
    token = registry.issue_after_confirmation(session_id, model_name="llama3.1:latest")

    def fake_get(url, **kwargs):
        assert url == "http://127.0.0.1:11434/api/tags"
        return Response({"models": [{"name": "llama3.1:latest", "digest": PINNED_MODEL_DIGEST}]})

    def fake_post(url, **kwargs):
        assert url == "http://127.0.0.1:11434/api/generate"
        dispatched.append(kwargs["json"])
        return Response({"response": raw})

    settings = InferenceSettings(enabled=True)
    client = LocalOllamaClient(settings, get=fake_get, post=fake_post,
                               approval_registry=registry)
    pipeline = GroundedAnswerPipeline(retriever=FakeRetriever(), settings=settings,
        approval_registry=registry, ollama=client)
    result = pipeline.run(question=QUESTION, document_id=DOC_ID, mode="ai",
                          session_id=session_id, approval_token=token)
    return result, dispatched


def serialize_and_render(result):
    payload = _serialize(QUESTION, result, "synthetic-h02-request")
    app = object.__new__(GroundedAIDesktop)
    rendered = {}
    app._finish = lambda status, text: rendered.update(status=status, text=text)
    app._render_grounded_answer(payload)
    return payload, rendered


def test_exact_multiline_h02_quote_is_supported_and_citation_stays_exact():
    result, dispatched = run_response()

    assert len(dispatched) == 1
    assert result.status == SUPPORTED_GENERATED
    assert result.accepted is True
    assert result.citations == ({"source": "synthetic.pdf", "document_id": DOC_ID,
                                 "chunk_id": CHUNK_ID, "page": 1},)
    assert result.claims[0]["claim"] == QUOTE
    assert result.claims[0]["evidence"][0]["quote"] == QUOTE


def test_answer_may_flatten_wrap_while_claim_and_source_quote_stay_exact():
    result, dispatched = run_response(answer=QUOTE.replace("\n", " "))

    assert len(dispatched) == 1
    assert result.status == SUPPORTED_GENERATED
    assert result.claims[0]["claim"] == QUOTE
    assert result.claims[0]["evidence"][0]["quote"] == QUOTE


def test_space_in_evidence_quote_still_fails_exact_source_match():
    result, dispatched = run_response(evidence_quote=QUOTE.replace("\n", " "))

    assert len(dispatched) == 1
    assert result.status == GENERATION_VALIDATION_FAILED
    assert result.audit["reason"] == "quotation_not_exact_substring_of_source"


def test_omitting_alarm_clause_still_fails_complete_approved_quote_check():
    shortened = QUOTE.split("\nand records", 1)[0]
    result, dispatched = run_response(answer=shortened, claim=shortened,
                                      evidence_quote=shortened)

    assert len(dispatched) == 1
    assert result.status == GENERATION_VALIDATION_FAILED
    assert result.audit["reason"] == "evidence_quote_not_complete_validator_approved_quote"


def test_unlisted_sentence_after_linebreak_is_rejected():
    extra = "The pump is certified for marine use."
    result, dispatched = run_response(answer=QUOTE + "\n" + extra)

    assert len(dispatched) == 1
    assert result.status == GENERATION_VALIDATION_FAILED
    assert result.audit["reason"] == "answer_contains_unmapped_or_unlisted_claims"


@pytest.mark.parametrize(("claim", "evidence_quote", "expected_code", "expected_label"), [
    (QUOTE.replace("\n", " "), QUOTE,
     "claim_text_not_exact_validator_approved_quote",
     "The claim text did not exactly match a complete approved quotation for its evidence ID."),
    (QUOTE, QUOTE.split("\nand records", 1)[0],
     "evidence_quote_not_complete_validator_approved_quote",
     "The cited quotation was not complete among the passages approved for that evidence ID."),
])
def test_quote_mismatch_reason_survives_pipeline_api_and_desktop(
        claim, evidence_quote, expected_code, expected_label):
    result, dispatched = run_response(claim=claim, evidence_quote=evidence_quote)

    assert len(dispatched) == 1
    assert result.status == GENERATION_VALIDATION_FAILED
    assert result.audit["reason"] == expected_code
    payload, rendered = serialize_and_render(result)
    assert payload["audit"]["reason"] == expected_code
    assert "H3" in rendered["text"]
    assert "synthetic.pdf, page 1" in rendered["text"]
    assert rendered["text"].endswith(f"Reason: {expected_label}")
    assert expected_code not in rendered["text"]


def test_mixed_approved_and_unapproved_references_keep_generic_diagnostic():
    package = EvidencePackage("synthetic-doc", "synthetic question", (
        EvidenceRef("chunk-approved", "synthetic-doc", "synthetic.pdf", 1,
                    "Approved sentence. Other source text.", ("Approved sentence.",)),
        EvidenceRef("chunk-unapproved", "synthetic-doc", "synthetic.pdf", 2,
                    "A different source sentence.", ("Another complete sentence.",)),
    ))
    proposed = ProposedAnswer(
        "Claim without an exact approved match.",
        (FactualClaim("Claim without an exact approved match.", (
            ClaimEvidence("chunk-approved", "Approved sentence."),
            ClaimEvidence("chunk-unapproved", "A different source sentence."),
        )),),
        None,
    )

    _, reason = validate_structured_answer(proposed, package)

    assert reason == "claim_not_complete_exact_validator_approved_quote"


def test_approved_quote_for_another_evidence_id_cannot_authorize_reference():
    package = EvidencePackage("synthetic-doc", "synthetic question", (
        EvidenceRef("chunk-one", "synthetic-doc", "synthetic.pdf", 1,
                    "Shared sentence. Other words.", ("Other words.",)),
        EvidenceRef("chunk-two", "synthetic-doc", "synthetic.pdf", 2,
                    "Shared sentence.", ("Shared sentence.",)),
    ))
    proposed = ProposedAnswer(
        "Shared sentence.",
        (FactualClaim("Shared sentence.", (ClaimEvidence("chunk-one", "Shared sentence."),)),),
        None,
    )

    _, reason = validate_structured_answer(proposed, package)

    assert reason == "evidence_quote_not_complete_validator_approved_quote"
