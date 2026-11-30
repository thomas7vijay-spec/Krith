from mission_14_31.core.evidence import (
    INSUFFICIENT,
    SUPPORTED,
    UNAVAILABLE,
    validate_citations,
    validate_evidence,
)


def _hit(text, *, page=1, chunk="measurement-1"):
    return {
        "text": text,
        "metadata": {
            "document_id": "synthetic-doc",
            "page": page,
            "chunk_id": chunk,
            "source": "synthetic.pdf",
        },
    }


def _validate(question, *passages):
    hits = [_hit(text, page=index, chunk=f"measurement-{index}")
            for index, text in enumerate(passages, start=1)]
    return validate_evidence(question, hits, selected_document_id="synthetic-doc",
                             page_count=max(1, len(hits))), hits


def test_measured_value_is_linked_to_requested_condition_and_unit():
    result, _ = _validate(
        "What viscosity was measured at 75 \u00b0C?",
        "At 75 \u00b0C, the measured viscosity was 3.4 mPa\u00b7s.",
    )
    assert result.status == SUPPORTED
    assert result.requirements[0]["kind"] == "conditioned_measurement"


def test_h03_is_supported_with_page_one_citation():
    passage = "During a bench test at 2 bar, measured flow was 12 L/min."
    result, hits = _validate("What flow was measured at 2 bar?", passage)
    assert result.status == SUPPORTED
    citations, error = validate_citations(result, selected_document_id="synthetic-doc",
                                          page_count=1, retrieved=hits)
    assert error is None
    assert citations == [{"source": "synthetic.pdf", "page": 1,
                          "document_id": "synthetic-doc", "chunk_id": "measurement-1"}]


def test_same_measurement_at_different_condition_does_not_support_request():
    result, _ = _validate(
        "What viscosity was measured at 75 \u00b0C?",
        "At 60 \u00b0C, the measured viscosity was 3.4 mPa\u00b7s.",
    )
    assert result.status == INSUFFICIENT
    assert result.reason == "missing_requirement:requested_conditioned_measurement"


def test_numbers_linked_to_different_measurement_and_condition_do_not_support_request():
    result, _ = _validate(
        "What flow was measured at 2 bar?",
        "At 2 bar, the measured pressure was 2 bar; at 3 bar, flow was 12 L/min.",
    )
    assert result.status == INSUFFICIENT
    assert result.reason == "missing_requirement:requested_conditioned_measurement"


def test_conflicting_values_for_same_measurement_and_condition_fail_closed():
    result, _ = _validate(
        "What viscosity was measured at 75 \u00b0C?",
        "At 75 \u00b0C, the measured viscosity was 3.4 mPa\u00b7s.",
        "At 75 \u00b0C, the measured viscosity was 4.1 mPa\u00b7s.",
    )
    assert result.status == UNAVAILABLE
    assert result.reason == "conflicting_conditioned_measurement_values"
