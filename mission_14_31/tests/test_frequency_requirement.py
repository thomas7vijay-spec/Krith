import pytest

from mission_14_31.core.evidence import (
    INSUFFICIENT,
    SUPPORTED,
    UNAVAILABLE,
    _recognize,
    validate_evidence,
    validate_citations,
)


def _evidence(*passages):
    return [
        {
            "text": text,
            "metadata": {
                "document_id": "synthetic-doc",
                "page": index,
                "chunk_id": f"chunk-{index}",
                "source": "synthetic.pdf",
            },
        }
        for index, text in enumerate(passages, start=1)
    ]


def _validate(question, *passages):
    return validate_evidence(question, _evidence(*passages),
                             selected_document_id="synthetic-doc", page_count=max(1, len(passages)))


def test_how_often_question_is_recognized_as_frequency_requirement():
    requirements, rejection = _recognize("How often does the greenhouse controller inspect humidity?")
    assert rejection is None
    assert [(item.requirement_id, item.kind) for item in requirements] == [
        ("requested_frequency", "frequency")
    ]


def test_explicit_interval_linked_to_different_subject_action_and_object_is_supported():
    question = "How often does the satellite transmit telemetry?"
    result = _validate(question, "The satellite transmits telemetry every 3 days.")
    assert result.status == SUPPORTED
    assert result.supporting_quotes[0]["text"] == "The satellite transmits telemetry every 3 days."
    citations, error = validate_citations(result, selected_document_id="synthetic-doc",
                                          page_count=1, retrieved=_evidence("The satellite transmits telemetry every 3 days."))
    assert error is None
    assert citations[0]["page"] == 1


def test_interval_for_unrelated_action_does_not_support_frequency_question():
    result = _validate(
        "How often does the satellite transmit telemetry?",
        "The satellite recharges its battery every 8 hours.",
        "The satellite transmits telemetry.",
    )
    assert result.status == INSUFFICIENT
    assert result.reason == "missing_requirement:requested_frequency"


def test_interval_for_wrong_subject_does_not_support_frequency_question():
    result = _validate(
        "How often does the satellite transmit telemetry?",
        "The rover transmits telemetry every 3 days.",
    )
    assert result.status == INSUFFICIENT
    assert result.reason == "missing_requirement:requested_frequency"


def test_conflicting_intervals_for_same_action_are_unavailable():
    result = _validate(
        "How often does the telescope revisit its target?",
        "The telescope revisits its target every 12 hours.",
        "The telescope revisits its target every 18 hours.",
    )
    assert result.status == UNAVAILABLE
    assert result.reason == "conflicting_frequency_intervals"


@pytest.mark.parametrize("passage", [
    "The greenhouse controller inspects humidity.",
    "The greenhouse controller inspects humidity regularly.",
])
def test_missing_or_non_numeric_interval_keeps_refusal_behavior(passage):
    result = _validate("How often does the greenhouse controller inspect humidity?", passage)
    assert result.status == INSUFFICIENT
    assert result.reason == "missing_requirement:requested_frequency"


def test_ambiguous_question_shape_remains_unavailable():
    requirements, rejection = _recognize("How often does?")
    assert requirements == []
    assert rejection == "Question form is outside the deterministic validator's supported grammar."
