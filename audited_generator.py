"""
Krith — Audited Answer Generation

Responsibilities:
1. Generate answers when PDF evidence is sufficient.
2. Audit factual claims and citations.
3. Abstain safely when PDF evidence is insufficient.
4. Attempt supplemental web research when PDF evidence is insufficient.
5. Keep PDF evidence and web research separate.
"""

from typing import Any

from generator import (
    _call_ollama,
    _generate_answer_with_evidence,
    _resolve_evidence_citations,
    generate_web_answer,
)

from faithfulness_checker import audit_answer_faithfulness


# ---------------------------------------------------------
# OPTIONAL WEB SEARCH INTEGRATION
# ---------------------------------------------------------

try:
    from web_search import search_web
except ImportError:
    search_web = None


# ---------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------

SAFE_ABSTENTION_MESSAGE = (
    "The supplied PDF passages do not establish an answer "
    "to this question."
)

NO_RETRIEVED_EVIDENCE_MESSAGE = (
    "I couldn't find relevant passages in the indexed "
    "documents to answer this question."
)

GENERATION_FAILURE_MESSAGE = (
    "Krith couldn't generate a reliable answer from the "
    "supplied PDF evidence. Please retry."
)

AUDIT_FAILURE_MESSAGE = (
    "I couldn't verify every factual claim in the generated "
    "answer against the cited PDF evidence. Please try a "
    "narrower question or inspect the relevant passages."
)

WEB_UNAVAILABLE_MESSAGE = (
    "Web research is unavailable. The PDF evidence was "
    "insufficient, so Krith cannot verify an answer."
)

def _repair_failed_answer(
    question: str,
    evidence_map: dict[str, tuple[str, str]],
    passage_map: dict[str, dict[str, str]],
    previous_answer: str,
    audit_report: dict[str, Any],
) -> dict[str, str]:
    """
    Attempt one repair of an answer that failed its faithfulness audit.

    The repair model must cite trusted evidence IDs. Krith resolves
    those IDs into source/page citations using retrieved metadata.

    The repaired answer must still pass the complete faithfulness audit
    before it can be accepted.
    """

    if not retrieved_chunks:
        raise ValueError(
            "Cannot repair the answer without readable PDF evidence."
        )

    # ---------------------------------------------------------
    # STEP 1: Reuse the original authoritative passage map
    # ---------------------------------------------------------

    context_parts = []

    for evidence_id, passage in passage_map.items():
        if not isinstance(passage, dict):
            raise ValueError("Invalid passage metadata.")

        text = passage.get("text")
        source_name = passage.get("source")
        page = passage.get("page")

        if (
            not isinstance(text, str)
            or not text.strip()
            or source_name is None
            or page is None
        ):
            raise ValueError("Invalid passage evidence.")

        context_parts.append(
            f"[{evidence_id}]\\n"
            f"Passage source metadata: {source_name}, page {page}\\n"
            f"{text}"
        )

    evidence_context = "\\n\\n".join(context_parts)

    if not evidence_context:
        raise ValueError(
            "Cannot repair without the original PDF evidence."
        )

    # ---------------------------------------------------------

    # STEP 2: Collect failed claims from the previous audit
    # ---------------------------------------------------------

    failed_claims = []

    for item in audit_report.get("claims", []):
        if not isinstance(item, dict):
            continue

        if (
            item.get("citation_status") != "VALID"
            or item.get("verdict") != "SUPPORTED"
        ):
            failed_claims.append(
                {
                    "claim": item.get("claim", ""),
                    "citation_status": item.get(
                        "citation_status",
                        "",
                    ),
                    "verdict": item.get("verdict", ""),
                    "reason": item.get("reason", ""),
                }
            )

    # ---------------------------------------------------------
    # STEP 3: Ask Ollama to repair the answer using evidence IDs
    # ---------------------------------------------------------

    prompt = f"""
You are repairing a PDF-grounded answer for Krith.

ORIGINAL QUESTION:
{question}

RETRIEVED PDF EVIDENCE:
{evidence_context}

PREVIOUS ANSWER:
{previous_answer}

FAILED AUDIT FINDINGS:
{failed_claims}

YOUR TASK:
Produce a corrected answer that answers the original question
using only the supplied PDF evidence.

EVIDENCE AND CITATION RULES:

1. Every supplied evidence passage has a trusted ID, such as [E1]
   or [E2].

2. Cite evidence using only the IDs supplied in the evidence context.

3. Do not generate source filenames or page numbers yourself.
   Krith will resolve evidence IDs into trusted source/page citations.

4. Every substantive factual sentence must contain at least one
   evidence ID that supports the claim.

5. Each citation must support the specific factual claim attached
   to it, not merely discuss the same general topic.

6. When different passages support different parts of a sentence,
   cite the relevant evidence IDs together, for example [E1, E2].

7. If the evidence does not support a claim, remove the claim or
   explicitly describe the limitation.

8. Do not introduce outside knowledge, assumptions, invented facts,
   or unsupported comparisons.

9. Do not claim that a method is more accurate, reliable, effective,
   or informative than another method unless the supplied evidence
   explicitly establishes that comparison.

10. Preserve supported information that is necessary to answer
    the original question.

11. Do not retain an unsupported claim simply because it appeared
    in the previous answer.

12. Do not invent evidence IDs or cite IDs absent from the supplied
    evidence context.

FINAL SELF-CHECK:

Before returning the answer, verify that every factual sentence
is supported by the particular evidence ID or IDs cited in it.

Return only the repaired answer. Do not include an audit report,
explanation of your repair process, or additional commentary.
""".strip()

    print(
        "[Krith] Attempting one repair using trusted evidence IDs."
    )

    repaired_answer = _call_ollama(prompt)

    if (
        not isinstance(repaired_answer, str)
        or not repaired_answer.strip()
    ):
        raise RuntimeError(
            "The repair attempt returned an empty answer."
        )

    repaired_answer = repaired_answer.strip()

    # ---------------------------------------------------------
    # STEP 4: Resolve evidence IDs using trusted metadata
    # ---------------------------------------------------------

    resolved_answer = _resolve_evidence_citations(
        repaired_answer,
        evidence_map,
    )

    if (
        not isinstance(resolved_answer, str)
        or not resolved_answer.strip()
    ):
        raise RuntimeError(
            "Citation resolution returned an empty answer."
        )

    # ---------------------------------------------------------
    # STEP 5: Reject citation-resolution failure messages
    # ---------------------------------------------------------

    resolution_failure_markers = (
        "I couldn't safely finalize this answer",
        "I couldn't produce a usable answer",
    )

    if any(
        marker in resolved_answer
        for marker in resolution_failure_markers
    ):
        raise RuntimeError(
            "The repair answer failed evidence citation resolution."
        )

    # ---------------------------------------------------------
    # STEP 6: Return the repaired answer for a fresh audit
    # ---------------------------------------------------------

    # IMPORTANT:
    # Returning this answer does not mean it is approved.
    # generate_audited_answer() must audit it again and reject it
    # unless every factual claim passes the existing checks.

    return {
        "raw_answer": repaired_answer,
        "resolved_answer": resolved_answer,
    }

# ---------------------------------------------------------
# RESULT HELPERS
# ---------------------------------------------------------

def _rejection_result(
    message: str,
    status: str,
    audit_report: dict[str, Any] | None = None,
    generation_mode: str | None = None,
) -> dict[str, Any]:
    """
    Return a safe rejection without exposing unverified
    generated factual content.
    """

    return {
        "accepted": False,
        "answer": message,
        "audit": audit_report,
        "status": status,
        "generation_mode": generation_mode,
        "approved_limitations": [],
        "web_research": None,
    }


def _all_claims_supported(audit_report: Any) -> bool:
    """
    Accept an answer only when every audited claim has
    a valid citation and a SUPPORTED verdict.
    """

    if not isinstance(audit_report, dict):
        return False

    claims = audit_report.get("claims")

    if not isinstance(claims, list) or not claims:
        return False

    return all(
        isinstance(claim, dict)
        and claim.get("citation_status") == "VALID"
        and claim.get("verdict") == "SUPPORTED"
        for claim in claims
    )


# ---------------------------------------------------------
# WEB FALLBACK
# ---------------------------------------------------------

def _get_web_research(question: str) -> dict[str, Any]:
    """
    Perform supplemental web research.

    Web results are kept separate from the PDF answer.
    They must not be treated as PDF citations or PDF evidence.
    """

    if search_web is None:
        return {
            "status": "WEB_SEARCH_UNAVAILABLE",
            "answer": WEB_UNAVAILABLE_MESSAGE,
        }

    try:
        web_results = search_web(question)

        if not web_results:
            return {
                "status": "NO_WEB_RESULTS",
                "answer": (
                    "No usable web results were found. "
                    "The PDF evidence remains insufficient."
                ),
            }

        web_answer = generate_web_answer(
            question,
            web_results,
        )

        if not isinstance(web_answer, str) or not web_answer.strip():
            return {
                "status": "WEB_ANSWER_EMPTY",
                "answer": (
                    "Web results were retrieved, but Krith "
                    "could not generate a usable web answer."
                ),
            }

        answer = web_answer.strip()

        if "WEB RESEARCH INSUFFICIENT:" in answer:
            status = "WEB_EVIDENCE_INSUFFICIENT"
        elif "WEB ANSWER UNAVAILABLE:" in answer:
            status = "WEB_RESEARCH_FAILED"
        else:
            status = "WEB_RESEARCH_COMPLETED"

        return {
            "status": status,
            "answer": answer,
        }

    except Exception as exc:
        # Do not let a web-search failure crash Krith.
        print(
            "[Krith] Web fallback unavailable: "
            f"{type(exc).__name__}: {exc}"
        )

        return {
            "status": "WEB_RESEARCH_FAILED",
            "answer": WEB_UNAVAILABLE_MESSAGE,
        }


# ---------------------------------------------------------
# MAIN ANSWER COORDINATOR
# ---------------------------------------------------------

def generate_audited_answer(
    question: str,
    retrieved_chunks: list[Any],
    *,
    pdf_evidence_sufficient: bool,
) -> dict[str, Any]:
    """
    Generate and validate a response using PDF evidence.

    If PDF evidence is sufficient:
        1. Generate a complete answer.
        2. Audit the answer's claims and citations.
        3. Accept only if every claim is supported.

    If PDF evidence is insufficient:
        1. Do not generate unsupported PDF claims.
        2. Return a safe evidence-limitation message.
        3. Attempt supplemental web research separately.
        4. Keep web research separate from PDF evidence.

    Returns a dictionary containing:
        accepted
        answer
        audit
        status
        generation_mode
        approved_limitations
        web_research
    """

    # -----------------------------------------------------
    # STEP 1: Validate the question
    # -----------------------------------------------------

    if not isinstance(question, str) or not question.strip():
        raise ValueError(
            "The question must be a non-empty string."
        )

    question = question.strip()

    # -----------------------------------------------------
    # STEP 2: Check whether retrieval returned evidence
    # -----------------------------------------------------

    if not retrieved_chunks:
        return _rejection_result(
            message=NO_RETRIEVED_EVIDENCE_MESSAGE,
            status="NO_RETRIEVED_EVIDENCE",
        )

    # -----------------------------------------------------
    # STEP 3: Handle insufficient PDF evidence
    # -----------------------------------------------------
    #
    # IMPORTANT:
    # We deliberately bypass partial-answer generation
    # and claim-level PDF auditing in this branch.
    #
    # A statement explaining that evidence is insufficient
    # is not itself a factual answer about the question.
    #
    # Web research is supplemental and is kept separate.
    # -----------------------------------------------------

    if not pdf_evidence_sufficient:

        print(
            "[Krith] PDF evidence is insufficient. "
            "Returning a safe limitation message."
        )

        result = {
            "accepted": True,
            "answer": SAFE_ABSTENTION_MESSAGE,
            "audit": None,
            "status": "PDF_EVIDENCE_INSUFFICIENT",
            "generation_mode": "partial",
            "approved_limitations": [
                SAFE_ABSTENTION_MESSAGE
            ],
            "web_research": None,
        }

        print(
            "[Krith] Attempting supplemental web research."
        )

        result["web_research"] = _get_web_research(question)

        web_research = result["web_research"]

        if web_research["status"] == "WEB_RESEARCH_COMPLETED":
            # Keep the PDF abstention as the main answer.
            # Supplemental web research remains separately available
            # under result["web_research"].
            print(
                "[Krith] Supplemental web research passed validation. "
                "Keeping it separate from the PDF answer."
            )

        else:
            result["answer"] = SAFE_ABSTENTION_MESSAGE
            result["generation_mode"] = "partial"
            result["approved_limitations"] = [
                SAFE_ABSTENTION_MESSAGE
            ]
            print(
                "[Krith] Web research was not accepted as the main answer."
            )

        return result

    # -----------------------------------------------------
    # STEP 4: Generate a complete structured answer
    # -----------------------------------------------------

    try:
        generation_result = _generate_answer_with_evidence(
            question,
            retrieved_chunks,
        )

    except Exception as exc:
        print(
            "[Krith] Answer generation failed: "
            f"{type(exc).__name__}: {exc}"
        )

        return _rejection_result(
            message=GENERATION_FAILURE_MESSAGE,
            status="GENERATION_FAILED",
            generation_mode="complete",
        )

    # -----------------------------------------------------
    # STEP 5: Validate the structured generation result
    # -----------------------------------------------------

    if not isinstance(generation_result, dict):
        return _rejection_result(
            message=GENERATION_FAILURE_MESSAGE,
            status="INVALID_GENERATION_RESULT",
            generation_mode="complete",
        )

    raw_answer = generation_result.get("raw_answer")
    generated_answer = generation_result.get("resolved_answer")
    evidence_map = generation_result.get("evidence_map")
    passage_map = generation_result.get("passage_map")

    if (
        not isinstance(raw_answer, str)
        or not raw_answer.strip()
        or not isinstance(generated_answer, str)
        or not generated_answer.strip()
        or not isinstance(evidence_map, dict)
        or not isinstance(passage_map, dict)
        or not passage_map
    ):
        return _rejection_result(
            message=GENERATION_FAILURE_MESSAGE,
            status="EMPTY_OR_INVALID_GENERATION",
            generation_mode="complete",
        )

    raw_answer = raw_answer.strip()
    generated_answer = generated_answer.strip()

    # -----------------------------------------------------

    # STEP 6: Audit the factual claims
    # -----------------------------------------------------

    try:
        audit_report = audit_answer_faithfulness(
            raw_answer,
            retrieved_chunks,
            evidence_map=passage_map,
            require_evidence_ids=True,
        )

    except Exception as exc:
        print(
            "[Krith] Faithfulness audit failed: "
            f"{type(exc).__name__}: {exc}"
        )

        return _rejection_result(
            message=AUDIT_FAILURE_MESSAGE,
            status="FAITHFULNESS_AUDIT_ERROR",
            generation_mode="complete",
        )

    # -----------------------------------------------------
    # STEP 7: Validate the audit report
    # -----------------------------------------------------

    if not isinstance(audit_report, dict):
        return _rejection_result(
            message=AUDIT_FAILURE_MESSAGE,
            status="INVALID_AUDIT_REPORT",
            generation_mode="complete",
        )

    claims = audit_report.get("claims")

    if not isinstance(claims, list) or not claims:
        return _rejection_result(
            message=AUDIT_FAILURE_MESSAGE,
            status="NO_AUDITABLE_CLAIMS",
            audit_report=audit_report,
            generation_mode="complete",
        )

        # -----------------------------------------------------
    # STEP 8: Repair once if the faithfulness audit fails
    # -----------------------------------------------------

    if not _all_claims_supported(audit_report):

        print(
            "[Krith] Initial faithfulness audit failed. "
            "Attempting one bounded repair."
        )

        try:
            repaired_result = _repair_failed_answer(
                question=question,
                evidence_map=evidence_map,
                passage_map=passage_map,
                previous_answer=raw_answer,
                audit_report=audit_report,
            )

            if not isinstance(repaired_result, dict):
                raise ValueError(
                    "Repair did not return a structured result."
                )

            repaired_raw_answer = repaired_result.get("raw_answer")
            repaired_resolved_answer = repaired_result.get(
                "resolved_answer"
            )

            if (
                not isinstance(repaired_raw_answer, str)
                or not repaired_raw_answer.strip()
                or not isinstance(repaired_resolved_answer, str)
                or not repaired_resolved_answer.strip()
            ):
                raise ValueError(
                    "Repair returned an empty or invalid answer."
                )

            repaired_raw_answer = repaired_raw_answer.strip()
            repaired_resolved_answer = repaired_resolved_answer.strip()

        except Exception as exc:
            print(
                "[Krith] Answer repair failed: "
                f"{type(exc).__name__}: {exc}"
            )

            return _rejection_result(
                message=AUDIT_FAILURE_MESSAGE,
                status="FAITHFULNESS_AUDIT_FAILED",
                audit_report=audit_report,
                generation_mode="complete",
            )

        # Temporary diagnostic: inspect the repair before auditing it.
        # This does not approve the answer or bypass any checks.
        print("[Krith][DEBUG] Repaired raw answer before re-audit:")
        print("--- REPAIRED RAW ANSWER START ---")
        print(repaired_raw_answer)
        print("--- REPAIRED RAW ANSWER END ---")

        # Audit the repaired answer from scratch.
        try:
            repaired_audit = audit_answer_faithfulness(
                repaired_raw_answer,
                retrieved_chunks,
                evidence_map=passage_map,
                require_evidence_ids=True,
            )

        except Exception as exc:
            print(
                "[Krith] Repaired answer audit failed: "
                f"{type(exc).__name__}: {exc}"
            )

            return _rejection_result(
                message=AUDIT_FAILURE_MESSAGE,
                status="FAITHFULNESS_AUDIT_ERROR",
                audit_report=audit_report,
                generation_mode="complete",
            )

        # Validate the second audit report.
        if not isinstance(repaired_audit, dict):
            return _rejection_result(
                message=AUDIT_FAILURE_MESSAGE,
                status="INVALID_AUDIT_REPORT",
                audit_report=audit_report,
                generation_mode="complete",
            )

        repaired_claims = repaired_audit.get("claims")

        if not isinstance(repaired_claims, list) or not repaired_claims:
            return _rejection_result(
                message=AUDIT_FAILURE_MESSAGE,
                status="NO_AUDITABLE_CLAIMS",
                audit_report=repaired_audit,
                generation_mode="complete",
            )

        # Never accept a repair unless every claim passes.
        if not _all_claims_supported(repaired_audit):
            print(
                "[Krith] Repair did not pass the faithfulness "
                "audit. Rejecting the answer."
            )

            return _rejection_result(
                message=AUDIT_FAILURE_MESSAGE,
                status="FAITHFULNESS_AUDIT_FAILED",
                audit_report=repaired_audit,
                generation_mode="complete",
            )

        # Use only the answer that passed the second audit.
        generated_answer = repaired_resolved_answer
        raw_answer = repaired_raw_answer
        audit_report = repaired_audit

        print(
            "[Krith] Repaired answer passed the faithfulness audit."
        )

    # -----------------------------------------------------
    # STEP 9: Return the verified PDF answer
    # -----------------------------------------------------

    print(
        "[Krith] Faithfulness audit passed. "
        "All claims have valid citations."
    )

    return {
        "accepted": True,
        "answer": generated_answer,
        "audit": audit_report,
        "status": "AUDIT_PASSED",
        "generation_mode": "complete",
        "approved_limitations": [],
        "web_research": None,
    }
