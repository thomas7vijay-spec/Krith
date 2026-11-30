from generator import _resolve_evidence_citations


def run_test(name, answer, evidence_map, checks):
    result = _resolve_evidence_citations(answer, evidence_map)
    passed = all(check(result) for check in checks)

    print(f"[{'PASS' if passed else 'FAIL'}] {name}")

    if not passed:
        print(f"       Result: {result}")

    return passed


def main():
    evidence = {
        "E1": ("AI Engineering.pdf", "280"),
        "E2": ("RAG Handbook.pdf", "42"),
    }

    tests = [
        (
            "Valid evidence ID resolves to trusted citation",
            "RAG has a retriever and a generator [E1].",
            evidence,
            [
                lambda r: "[Source: AI Engineering.pdf, Page: 280]" in r,
                lambda r: "[E1]" not in r,
            ],
        ),
        (
            "Grouped evidence IDs resolve to both citations",
            "The answer uses both sources [E1, E2].",
            evidence,
            [
                lambda r: "[Source: AI Engineering.pdf, Page: 280]" in r,
                lambda r: "[Source: RAG Handbook.pdf, Page: 42]" in r,
            ],
        ),
        (
            "Unknown evidence ID is rejected",
            "This is a claim [E99].",
            evidence,
            [
                lambda r: "couldn't safely finalize" in r.lower(),
                lambda r: "AI Engineering.pdf" not in r,
            ],
        ),
        (
            "Uncited factual answer is rejected",
            "RAG has two main components.",
            evidence,
            [
                lambda r: "couldn't safely finalize" in r.lower(),
            ],
        ),
        (
            "Uncited factual claim is rejected even when another claim is cited",
            (
                "A RAG system has two components. "
                "The retriever obtains relevant information [E1]."
            ),
            evidence,
            [
                lambda r: "couldn't safely finalize" in r.lower(),
            ],
        ),
        (
            "Direct source citation from model is rejected",
            "This is a claim [Source: Fake.pdf, Page: 999].",
            evidence,
            [
                lambda r: "couldn't safely finalize" in r.lower(),
            ],
        ),
    ]

    print("=" * 72)
    print("KRITH - CITATION RESOLVER REGRESSION TESTS")
    print("=" * 72)

    passed = 0

    for name, answer, evidence_map, checks in tests:
        try:
            if run_test(name, answer, evidence_map, checks):
                passed += 1
        except Exception as exc:
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")

    failed = len(tests) - passed

    print("=" * 72)
    print(f"Results: {passed}/{len(tests)} passed; {failed} failed")
    print("=" * 72)

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()