import pytest

from mission_14_32.app.ui import GroundedAIDesktop
from mission_14_32.core.contracts import GENERATION_VALIDATION_FAILED, SUPPORTED_GENERATED


def render(payload):
    app = object.__new__(GroundedAIDesktop)
    captured = {}
    app._finish = lambda status, text: captured.update(status=status, text=text)
    app._render_grounded_answer(payload)
    return captured


def failed_payload(audit=None):
    return {
        "status": GENERATION_VALIDATION_FAILED,
        "answer": "Fallback excerpt: The valve is inspected monthly.",
        "pdf_sources": [{"source": "maintenance.pdf", "page": 4}],
        "audit": audit,
    }


def test_recognized_pipeline_failure_reason_is_rendered_with_answer_and_citation():
    result = render(failed_payload({"pipeline_failure_reason": "claim_support_not_established"}))

    assert result["status"] == "Generated answer failed validation — deterministic preview shown"
    assert "Fallback excerpt: The valve is inspected monthly." in result["text"]
    assert "maintenance.pdf, page 4" in result["text"]
    assert result["text"].endswith(
        "Reason: A generated claim could not be verified against its cited passage.")


def test_pipeline_failure_reason_precedes_recognized_reason():
    result = render(failed_payload({
        "pipeline_failure_reason": "claim_support_not_established",
        "reason": "model_reported_uncertainty",
    }))

    assert result["text"].endswith(
        "Reason: A generated claim could not be verified against its cited passage.")


def test_missing_or_unrecognized_audit_uses_safe_unavailable_reason():
    for audit in (None, {}, {"pipeline_failure_reason": "secret backend detail", "reason": "unknown"}):
        result = render(failed_payload(audit))
        assert "Fallback excerpt: The valve is inspected monthly." in result["text"]
        assert "maintenance.pdf, page 4" in result["text"]
        assert result["text"].endswith("Reason unavailable.")
        assert result["text"].count("Reason unavailable.") == 1
        assert "Reason: Reason unavailable." not in result["text"]
        assert "secret backend detail" not in result["text"]


@pytest.mark.parametrize(("code", "label"), [
    ("answer_contains_unmapped_or_unlisted_claims",
     "The answer included a sentence without a matching validated claim."),
    ("answer_embeds_unverified_source_or_page_metadata",
     "The answer included source or page details that could not be verified."),
    ("claim_repeats_untrusted_document_instruction",
     "A claim repeated instruction-like text found in the document."),
    ("unknown_or_cross_document_evidence_id",
     "A cited evidence ID was unknown or outside the selected document."),
    ("quotation_not_exact_substring_of_source",
     "The quoted text could not be matched exactly in the cited passage."),
    ("quoted_text_contains_untrusted_instruction",
     "The cited quotation contains instruction-like text from the document."),
    ("claim_has_no_evidence", "A generated claim did not include supporting evidence."),
    ("claim_contains_unsupported_numeric_value_or_unit",
     "A claim contains a number or unit not found in its cited text."),
    ("claim_not_complete_exact_validator_approved_quote",
     "A claim was not a complete approved quotation from its cited passage."),
    ("evidence_quote_not_complete_validator_approved_quote",
     "The cited quotation was not complete among the passages approved for that evidence ID."),
    ("claim_text_not_exact_validator_approved_quote",
     "The claim text did not exactly match a complete approved quotation for its evidence ID."),
])
def test_structured_answer_validator_reason_has_fixed_ui_label(code, label):
    result = render(failed_payload({"reason": code}))

    assert result["text"].endswith(f"Reason: {label}")
    assert "Fallback excerpt: The valve is inspected monthly." in result["text"]
    assert "maintenance.pdf, page 4" in result["text"]
    assert code not in result["text"]


def test_other_status_does_not_display_failure_reason():
    payload = failed_payload({"pipeline_failure_reason": "claim_support_not_established"})
    payload["status"] = SUPPORTED_GENERATED

    result = render(payload)

    assert "Fallback excerpt: The valve is inspected monthly." in result["text"]
    assert "maintenance.pdf, page 4" in result["text"]
    assert "Reason:" not in result["text"]
