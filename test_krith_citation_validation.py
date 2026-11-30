from generator import _resolve_evidence_citations


# Simulated trusted evidence metadata
EVIDENCE_MAP = {
    "E1": ("AI Engineering.pdf", "10"),
    "E2": ("AI Engineering.pdf", "25"),
}


def test_valid_single_citation():
    answer = "Retrieval adds relevant information to the context. [E1]"
    result = _resolve_evidence_citations(answer, EVIDENCE_MAP)

    assert "[Source: AI Engineering.pdf, Page: 10]" in result
    assert "[E1]" not in result


def test_valid_grouped_citations():
    answer = "The system has two components. [E1, E2]"
    result = _resolve_evidence_citations(answer, EVIDENCE_MAP)

    assert "[Source: AI Engineering.pdf, Page: 10]" in result
    assert "[Source: AI Engineering.pdf, Page: 25]" in result
    assert "[E1, E2]" not in result


def test_unknown_evidence_id_is_rejected():
    answer = "The system has three components. [E99]"
    result = _resolve_evidence_citations(answer, EVIDENCE_MAP)

    assert "evidence that was not supplied" in result.lower()


def test_missing_citation_is_rejected():
    answer = "The system has two components."
    result = _resolve_evidence_citations(answer, EVIDENCE_MAP)

    assert "verifiable evidence citation" in result.lower()


def test_direct_source_citation_is_rejected():
    answer = (
        "Retrieval adds information. "
        "[Source: AI Engineering.pdf, Page: 10]"
    )
    result = _resolve_evidence_citations(answer, EVIDENCE_MAP)

    assert "source citation" in result.lower()
    assert "couldn't safely finalize" in result.lower()


def test_explicit_abstention_can_have_no_citation():
    answer = (
        "The supplied PDF passages do not establish "
        "the requested information."
    )
    result = _resolve_evidence_citations(answer, EVIDENCE_MAP)

    assert result == answer


def test_empty_answer_is_rejected():
    result = _resolve_evidence_citations("", EVIDENCE_MAP)

    assert "couldn't produce a usable answer" in result.lower()


def run_tests():
    tests = [
        test_valid_single_citation,
        test_valid_grouped_citations,
        test_unknown_evidence_id_is_rejected,
        test_missing_citation_is_rejected,
        test_direct_source_citation_is_rejected,
        test_explicit_abstention_can_have_no_citation,
        test_empty_answer_is_rejected,
    ]

    passed = 0

    for test in tests:
        try:
            test()
            print(f"PASS: {test.__name__}")
            passed += 1
        except Exception as error:
            print(f"FAIL: {test.__name__}: {error}")

    print(f"\nRESULT: {passed}/{len(tests)} tests passed")


if __name__ == "__main__":
    run_tests()
