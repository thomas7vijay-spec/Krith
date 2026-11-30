from mission_14_31.core.evidence import (
    INSUFFICIENT,
    SUPPORTED,
    UNAVAILABLE,
    _recognize,
    validate_citations,
    validate_evidence,
)


QUESTION = "What temperature condition stops the pump, and what alarm is recorded?"


def _hit(text, *, page=1, chunk="shutdown-1"):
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
    hits = [_hit(text, page=index, chunk=f"shutdown-{index}")
            for index, text in enumerate(passages, start=1)]
    return validate_evidence(question, hits, selected_document_id="synthetic-doc",
                             page_count=max(1, len(hits))), hits


def test_recognizes_requested_trigger_and_alarm_as_one_joint_requirement():
    requirements, rejection = _recognize(QUESTION)
    assert rejection is None
    assert len(requirements) == 1
    assert requirements[0].kind == "shutdown_event"
    assert requirements[0].terms == ("temperature", "pump")


def test_complete_trigger_and_alarm_match_for_different_equipment_and_values():
    question = "What pressure condition stops the compressor, and what alarm is recorded?"
    result, _ = _validate(
        question,
        "The engine controller samples coolant pressure. When a reading exceeds 95 kPa for "
        "four consecutive readings, the controller stops the compressor and logs alarm code E7.",
    )
    assert result.status == SUPPORTED
    assert {"comparator_and_threshold_unit", "consecutive_sample_count",
            "requested_equipment_shutdown", "alarm_recorded_in_same_event"}.issubset(
                result.requirements[0]["required_facets"])


def test_shutdown_without_alarm_is_insufficient():
    question = "What pressure condition stops the compressor, and what alarm is recorded?"
    result, _ = _validate(
        question,
        "When pressure readings exceed 95 kPa for four consecutive samples, "
        "the controller stops the compressor.",
    )
    assert result.status == INSUFFICIENT
    assert result.reason == "missing_requirement:shutdown_trigger_and_alarm"


def test_incomplete_trigger_does_not_match_complete_question():
    question = "What pressure condition stops the compressor, and what alarm is recorded?"
    result, _ = _validate(
        question,
        "When pressure readings exceed 95 kPa, the controller stops the compressor "
        "and logs alarm code E7.",
    )
    assert result.status == INSUFFICIENT
    assert result.reason == "missing_requirement:shutdown_trigger_and_alarm"


def test_unrelated_measurement_mention_does_not_bind_to_trigger_reading():
    result, _ = _validate(
        QUESTION,
        "The temperature sensor is installed. When a pressure reading exceeds 95 kPa for "
        "four consecutive samples, the controller stops the pump and logs alarm code E7.",
    )
    assert result.status == INSUFFICIENT
    assert result.reason == "missing_requirement:shutdown_trigger_and_alarm"


def test_alarm_from_a_different_event_does_not_complete_shutdown_record():
    question = "What pressure condition stops the compressor, and what alarm is recorded?"
    result, _ = _validate(
        question,
        "When pressure readings exceed 95 kPa for four consecutive samples, "
        "the controller stops the compressor. At low coolant levels, the controller "
        "logs alarm code E7.",
    )
    assert result.status == INSUFFICIENT
    assert result.reason == "missing_requirement:shutdown_trigger_and_alarm"


def test_conflicting_records_for_same_measurement_and_equipment_fail_closed():
    question = "What pressure condition stops the compressor, and what alarm is recorded?"
    result, _ = _validate(
        question,
        "When pressure readings exceed 95 kPa for four consecutive samples, "
        "the controller stops the compressor and logs alarm code E7. "
        "When pressure readings exceed 96 kPa for four consecutive samples, "
        "the controller stops the compressor and logs alarm code E8.",
    )
    assert result.status == UNAVAILABLE
    assert result.reason == "conflicting_shutdown_event_records"


def test_h02_validates_offline_with_page_one_citation():
    passage = (
        "The F-12 controller samples inlet temperature every 10 seconds. "
        "When a reading is above 82 C in three consecutive samples, the controller "
        "stops the pump and records alarm code H3."
    )
    result, hits = _validate(QUESTION, passage)
    assert result.status == SUPPORTED
    quote = result.supporting_quotes[0]["text"].casefold()
    assert "above 82 c" in quote
    assert "three consecutive samples" in quote
    assert "alarm code h3" in quote
    citations, error = validate_citations(result, selected_document_id="synthetic-doc",
                                          page_count=1, retrieved=hits)
    assert error is None
    assert citations == [{"source": "synthetic.pdf", "page": 1,
                          "document_id": "synthetic-doc", "chunk_id": "shutdown-1"}]
