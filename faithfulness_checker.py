"""
Krith â€” Claim-Level Faithfulness Checker (Version 2)

Responsibilities:
1. Split an answer into individual claims.
2. Extract source/page citations.
3. Validate citations against retrieved passages.
4. Ask the local Ollama model whether evidence supports each claim.
5. Produce an audit report without modifying the original answer.

Important:
The LLM verdict is an evaluation signal, not a mathematical guarantee
of correctness. Results require testing against known examples.
"""

import json
import re
from typing import Any

from generator import _call_ollama, _get_chunk_data


# -------------------------------------------------------------------
# CONFIGURATION
# -------------------------------------------------------------------
CITATION_PATTERN = re.compile(
    r"\[Source:\s*(.*?),\s*Page:\s*([^\]]+)\]",
    re.IGNORECASE,
)
EVIDENCE_ID_PATTERN = re.compile(
    r"\[\s*(E\d+(?:\s*,\s*E\d+)*)\s*\]",
    re.IGNORECASE,
)

VALID_VERDICTS = {
    "SUPPORTED",
    "CONTRADICTED",
    "INSUFFICIENT",
}


# -------------------------------------------------------------------
# METADATA AND TEXT HELPERS
# -------------------------------------------------------------------

def _normalize(value: Any) -> str:
    """Normalize metadata for source/page comparison."""
    return " ".join(str(value).strip().split())


def _get_source_page(chunk: Any) -> tuple[str, str]:
    """Extract source and page using Krith's existing chunk conventions."""
    _, metadata = _get_chunk_data(chunk)

    source = metadata.get("source", "Unknown source")
    page = metadata.get(
        "page",
        metadata.get("page_number", "Unknown page"),
    )

    return _normalize(source), _normalize(page)


def _get_text(chunk: Any) -> str:
    """Extract readable text from a retrieved chunk."""
    text, _ = _get_chunk_data(chunk)
    return str(text or "").strip()


# -------------------------------------------------------------------
# EVIDENCE INDEX
# -------------------------------------------------------------------

def _build_evidence_index(
    retrieved_chunks: list[Any],
) -> dict[tuple[str, str], list[str]]:
    """
    Index retrieved passages by source and page.

    Multiple passages from the same page are retained.
    Chunks with unknown source or page metadata are excluded.
    """
    evidence_index: dict[tuple[str, str], list[str]] = {}

    for chunk in retrieved_chunks:
        text = _get_text(chunk)
        source_page = _get_source_page(chunk)

        if not text:
            continue

        source, page = source_page

        if source == "Unknown source":
            continue

        if page == "Unknown page":
            continue

        evidence_index.setdefault(source_page, []).append(text)

    return evidence_index


# -------------------------------------------------------------------
# CLAIM AND CITATION PROCESSING
# -------------------------------------------------------------------

def _split_into_claims(answer: str) -> list[str]:
    """
    Split an answer into sentence-like claims while keeping source/page
    citations attached to the sentence they support.

    Handles:
    - Multiple sentences on the same line.
    - Citations between sentences.
    - Multiple citations attached to one sentence.
    - Decimal numbers such as 3.5.
    - Multiple lines and paragraphs.

    This is a lightweight sentence splitter, not a full linguistic parser.
    """
    if not answer or not answer.strip():
        return []

    lines = [
        line.strip()
        for line in answer.splitlines()
        if line.strip()
    ]

    claims = []

    for line in lines:
        # Protect decimal points so numbers such as 3.5 are not split.
        protected_line = re.sub(
            r"(?<=\d)\.(?=\d)",
            "<DECIMAL_POINT>",
            line,
        )

        # Keep citations attached to their preceding sentence.
        # Split after a citation only when another sentence follows.
        protected_line = re.sub(
            r"(\[Source:\s*.*?,\s*Page:\s*[^\]]+\])"
            r"\s+(?=[A-Z0-9'\"â€œâ€˜(])",
            r"\1<CLAIM_BOUNDARY>",
            protected_line,
            flags=re.IGNORECASE,
        )

        # Split ordinary sentence boundaries.
        protected_line = re.sub(
            r"(?<=[.!?])\s+(?=[A-Z0-9'\"â€œâ€˜(])",
            "<CLAIM_BOUNDARY>",
            protected_line,
        )

        # Restore decimal points and split into claims.
        protected_line = protected_line.replace(
            "<DECIMAL_POINT>",
            ".",
        )

        for part in protected_line.split("<CLAIM_BOUNDARY>"):
            claim = part.strip()

            if claim:
                claims.append(claim)

    return claims

def _remove_citations(claim: str) -> str:
    """
    Remove source/page citations and internal evidence IDs
    before sending the claim to the verification model.
    """
    claim = CITATION_PATTERN.sub("", claim)
    claim = EVIDENCE_ID_PATTERN.sub("", claim)

    return claim.strip()


def _extract_citations(
    claim: str,
) -> list[tuple[str, str]]:
    """Extract every source/page citation attached to a claim."""
    return [
        (_normalize(source), _normalize(page))
        for source, page in CITATION_PATTERN.findall(claim)
    ]


def _extract_evidence_ids(claim: str) -> list[str]:
    """
    Extract passage-level evidence IDs.

    Supports:
        [E1]
        [E1, E2]
    """
    evidence_ids = []

    for match in EVIDENCE_ID_PATTERN.findall(claim):
        for evidence_id in match.split(","):
            evidence_id = evidence_id.strip().upper()

            if evidence_id and evidence_id not in evidence_ids:
                evidence_ids.append(evidence_id)

    return evidence_ids



# -------------------------------------------------------------------
# DETERMINISTIC EXCLUSIVITY CHECK
# -------------------------------------------------------------------

def _explicit_exclusivity_contradiction(
    claim: str,
    evidence_passages: list[str],
) -> dict[str, str] | None:
    """
    Detect explicit evidence that disproves an exclusive-use claim.

    This is intentionally narrow. It handles explicit statements such as:
    "It does not use BM25 exclusively."

    It does not treat missing information as a contradiction.
    """
    match = re.search(
        r"\buses\s+(.+?)\s+exclusively\b",
        claim,
        re.IGNORECASE,
    )

    if not match:
        return None

    method = re.split(
        r"\s+to\s+",
        match.group(1).strip(),
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]

    method = method.strip(" .,:;")

    if not method:
        return None

    escaped_method = re.escape(method)

    explicit_negation_patterns = [
        rf"\bdoes\s+not\s+use\s+{escaped_method}\s+exclusively\b",
        rf"\bdo\s+not\s+use\s+{escaped_method}\s+exclusively\b",
        rf"\bdoesn't\s+use\s+{escaped_method}\s+exclusively\b",
        rf"\b{escaped_method}\s+is\s+not\s+used\s+exclusively\b",
        rf"\b{escaped_method}\s+is\s+not\s+the\s+only\b",
    ]

    for passage in evidence_passages:
        for pattern in explicit_negation_patterns:
            if re.search(pattern, passage, re.IGNORECASE):
                return {
                    "verdict": "CONTRADICTED",
                    "reason": (
                        f"The evidence explicitly states that {method} "
                        "is not used exclusively, contradicting the claim."
                    ),
                }

    return None


# -------------------------------------------------------------------
# CLAIM-LEVEL OLLAMA VERIFICATION
# -------------------------------------------------------------------
def _has_unresolved_evidence_conflict(
    claim: str,
    evidence_passages: list[str],
) -> bool:
    """
    Detect conflicting positive and negative evidence about the same
    subject and method.

    This targeted detector handles common wording variations. It is not
    a universal natural-language contradiction detector.
    """
    cleaned_claim = claim.strip().rstrip(".!?")

    match = re.fullmatch(
        r"(.+?)\s+uses\s+(.+)",
        cleaned_claim,
        re.IGNORECASE,
    )

    if not match:
        return False

    subject = match.group(1).strip()
    method_phrase = match.group(2).strip()

    # Remove a purpose clause, e.g. "cosine similarity to rank documents".
    method = re.split(
        r"\s+to\s+",
        method_phrase,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip(" .,:;")

    if not subject or not method:
        return False

    subject_pattern = re.escape(subject)
    method_pattern = re.escape(method)

    positive_patterns = [
        rf"\b{subject_pattern}\b.{{0,120}}"
        rf"\buses\s+{method_pattern}\b",
        rf"\b{subject_pattern}\b.{{0,120}}"
        rf"\branks?\b.{{0,80}}"
        rf"\busing\s+{method_pattern}\b",
    ]

    negative_patterns = [
        rf"\b{subject_pattern}\b.{{0,160}}"
        rf"\bdoes\s+not\s+use\s+{method_pattern}\b",
        rf"\b{subject_pattern}\b.{{0,160}}"
        rf"\bdoesn't\s+use\s+{method_pattern}\b",
        rf"\bdoes\s+not\s+use\s+{method_pattern}\b",
        rf"\bdoesn't\s+use\s+{method_pattern}\b",
    ]

    has_positive = any(
        re.search(pattern, passage, re.IGNORECASE | re.DOTALL)
        for passage in evidence_passages
        for pattern in positive_patterns
    )

    has_negative = any(
        re.search(pattern, passage, re.IGNORECASE | re.DOTALL)
        for passage in evidence_passages
        for pattern in negative_patterns
    )

    return has_positive and has_negative


def _verify_claim_with_ollama(
    claim: str,
    evidence_passages: list[str],
) -> dict[str, str]:
    """
    Ask Ollama whether the supplied evidence supports a claim.

    Returns:
        {
            "verdict": "SUPPORTED" | "CONTRADICTED" | "INSUFFICIENT",
            "reason": "Brief explanation"
        }
    """
    if not claim.strip():
        return {
            "verdict": "INSUFFICIENT",
            "reason": "The claim is empty.",
        }

    if not evidence_passages:
        return {
            "verdict": "INSUFFICIENT",
            "reason": "No evidence passages were supplied.",
        }

    # Resolve explicit exclusivity contradictions before asking the LLM.
    # Mere silence about other methods remains INSUFFICIENT.
    exclusivity_result = _explicit_exclusivity_contradiction(
        claim,
        evidence_passages,
    )

    # Check unresolved conflicts BEFORE returning a decisive exclusivity
    # contradiction. If the evidence contains both support and contradiction,
    # neither side should automatically win.
    if _has_unresolved_evidence_conflict(claim, evidence_passages):
        return {
            "verdict": "INSUFFICIENT",
            "reason": (
                "The supplied evidence contains both supporting and "
                "contradicting statements. The conflict cannot be resolved "
                "confidently from the supplied passages."
            ),
        }

    # Only accept a direct exclusivity contradiction when no unresolved
    # support-versus-contradiction conflict was detected.
    if exclusivity_result is not None:
        return exclusivity_result
    evidence_text = "\n\n".join(
        f"[Evidence {index}]\n{passage}"
        for index, passage in enumerate(evidence_passages, start=1)
    )

    prompt = f"""
You are Krith's strict claim-level evidence verifier.

Determine whether ALL material parts of the claim are supported
by the supplied evidence.

VERDICT DEFINITIONS:

SUPPORTED:
The evidence establishes every material part of the claim.
A partial match is NOT sufficient.

CONTRADICTED:
The evidence directly conflicts with the claim. Use this verdict when
the evidence explicitly states that a material part of the claim is
false. The evidence must not also contain unresolved conflicting
information about that same point.

INSUFFICIENT:
The evidence does not establish the full claim, supports only part
of it, or contains unresolved conflicting information.

STRICT EVALUATION RULES:

1. Use only the supplied evidence. Do not use outside knowledge.

2. Evaluate the exact claim as written. Do not add stronger
   requirements or implications that the claim does not state.

3. Every material detail in the claim must be supported for a
   SUPPORTED verdict.

4. Equivalent wording and faithful paraphrases count as support.
   The claim does not need to repeat the evidence word for word.

5. For compound claims, evaluate every material part. If one
   material part is unsupported, return INSUFFICIENT unless the
   evidence directly contradicts the claim.

6. Do not infer an algorithm, number, date, ranking method,
   guarantee, or implementation detail that is not stated.

7. Distinguish a reasonable paraphrase from an additional factual
   assertion. Accept the paraphrase only when its meaning is
   established by the evidence.

8. Do not infer an absolute or exclusive claim from a non-absolute
   statement. A statement that a system uses method A does not by
   itself establish that it uses method A exclusively.

9. If the claim says a method is used "exclusively", "only", "always",
   "never", or uses another absolute qualifier, check whether the
   evidence explicitly disproves that qualifier. If the evidence says
   another method is also used, an exclusive-use claim is CONTRADICTED,
   not merely INSUFFICIENT.

10. Distinguish absence of evidence from contradictory evidence.
    If the evidence simply does not say whether other methods are used,
    an exclusive-use claim is INSUFFICIENT. If the evidence explicitly
    says another method is also used, the exclusive-use claim is
    CONTRADICTED.

11. Examine ALL supplied evidence passages before deciding.

12. If supplied evidence directly conflicts with itself and the
    conflict cannot be resolved, return INSUFFICIENT.

13. Related information is not proof of an unstated detail.
    Do not invent facts or assume missing details.

14. Return exactly one JSON object with these keys:
    "verdict" and "reason".

15. "verdict" must be exactly one of:
    SUPPORTED, CONTRADICTED, INSUFFICIENT.

16. Keep the reason brief and identify what the evidence supports,
    contradicts, or fails to establish.

EXAMPLES:

Example A:
Claim: "The retriever finds relevant documents and ranks them by publication date."
Evidence: "The retriever searches for relevant documents."
Verdict: INSUFFICIENT
Reason: "The evidence does not establish ranking by publication date."

Example B:
Claim: "The generator uses retrieved context and always produces correct answers."
Evidence: "The generator uses retrieved context to produce an answer."
Verdict: INSUFFICIENT
Reason: "The evidence does not establish that answers are always correct."

Example C:
Claim: "The retriever does not search the knowledge base."
Evidence: "The retriever searches the knowledge base."
Verdict: CONTRADICTED
Reason: "The evidence directly conflicts with the claim."

Example D:
Claim: "The retriever uses cosine similarity."
Evidence 1: "The retriever uses cosine similarity."
Evidence 2: "The retriever does not use cosine similarity."
Verdict: INSUFFICIENT
Reason: "The supplied evidence contains an unresolved conflict."

Example E:
Claim: "The retriever uses BM25 exclusively to rank documents."
Evidence: "The retriever uses BM25 keyword scoring. It does not use BM25 exclusively; cosine similarity is also used."
Verdict: CONTRADICTED
Reason: "The evidence explicitly states that cosine similarity is also used, disproving the exclusivity claim."

Example F:
Claim: "The retriever uses BM25 exclusively to rank documents."
Evidence: "The retriever uses BM25 keyword scoring to rank documents."
Verdict: INSUFFICIENT
Reason: "The evidence does not establish whether BM25 is the only ranking method."

CLAIM TO EVALUATE:
{claim}

EVIDENCE PASSAGES:
{evidence_text}

Return JSON only. Do not include Markdown fences.
""".strip()

    try:
        raw_response = _call_ollama(prompt)
        cleaned_response = raw_response.strip()

        # Remove optional Markdown JSON fences.
        if cleaned_response.startswith("```"):
            cleaned_response = re.sub(
                r"\A```(?:json)?\s*|\s*```\Z",
                "",
                cleaned_response,
                flags=re.IGNORECASE,
            ).strip()

        result = json.loads(cleaned_response)

        if not isinstance(result, dict):
            raise ValueError("Expected a JSON object.")

        verdict = str(result.get("verdict", "")).strip().upper()
        reason = str(result.get("reason", "")).strip()

        if verdict not in VALID_VERDICTS:
            raise ValueError("Invalid verdict.")

        if not reason:
            reason = "No explanation was provided."

        return {
            "verdict": verdict,
            "reason": reason,
        }

    except (RuntimeError, ValueError, TypeError):
        return {
            "verdict": "INSUFFICIENT",
            "reason": (
                "The model returned invalid JSON or an unavailable "
                "or invalid response."
            ),
        }


# -------------------------------------------------------------------
# COMPLETE-ANSWER FAITHFULNESS AUDITING
# -------------------------------------------------------------------

def audit_answer_faithfulness(
    answer: str,
    retrieved_chunks: list[Any],
    evidence_map: dict[str, dict[str, str]] | None = None,
    require_evidence_ids: bool = False,
) -> dict[str, Any]:
    """
    Audit every sentence-like claim in a complete answer.

    Legacy mode:
        Validates source/page citations and uses page-level evidence.

    Strict passage mode:
        Requires authoritative evidence IDs and verifies claims
        using only the exact passages referenced by those IDs.
    """
    claims = _split_into_claims(answer)
    evidence_index = _build_evidence_index(retrieved_chunks)

    # Normalize authoritative passage-map keys once.
    normalized_evidence_map = {}

    if evidence_map is not None:
        normalized_evidence_map = {
            str(evidence_id).strip().upper(): passage
            for evidence_id, passage in evidence_map.items()
        }

    report: list[dict[str, Any]] = []

    for claim in claims:
        claim_text = _remove_citations(claim).strip()
        citations = _extract_citations(claim)

        # -------------------------------------------------------
        # STRICT PASSAGE-LEVEL MODE
        # -------------------------------------------------------
        if require_evidence_ids:
            evidence_ids = _extract_evidence_ids(claim)

            if not evidence_ids:
                report.append({
                    "claim": claim_text,
                    "citation_status": "MISSING_EVIDENCE_ID",
                    "verdict": "INSUFFICIENT",
                    "reason": (
                        "The claim does not reference a passage-level "
                        "evidence ID."
                    ),
                })
                continue

            if evidence_map is None:
                report.append({
                    "claim": claim_text,
                    "citation_status": "INVALID_EVIDENCE_ID",
                    "verdict": "INSUFFICIENT",
                    "reason": (
                        "No authoritative passage evidence map was "
                        "provided to validate the evidence IDs."
                    ),
                    "evidence_ids": evidence_ids,
                })
                continue

            cited_passages = []
            invalid_evidence_ids = []
            evidence_locations = set()

            for evidence_id in evidence_ids:
                passage = normalized_evidence_map.get(evidence_id)

                if not isinstance(passage, dict):
                    invalid_evidence_ids.append(evidence_id)
                    continue

                passage_text = passage.get("text")
                source = passage.get("source")
                page = passage.get("page")

                if (
                    not isinstance(passage_text, str)
                    or not passage_text.strip()
                    or source is None
                    or page is None
                ):
                    invalid_evidence_ids.append(evidence_id)
                    continue

                evidence_locations.add((
                    _normalize(str(source)),
                    _normalize(str(page)),
                ))

                cited_passages.append(passage_text)

            if invalid_evidence_ids:
                report.append({
                    "claim": claim_text,
                    "citation_status": "INVALID_EVIDENCE_ID",
                    "verdict": "INSUFFICIENT",
                    "reason": (
                        "At least one evidence ID is unknown or does "
                        "not contain valid passage metadata and text."
                    ),
                    "invalid_evidence_ids": invalid_evidence_ids,
                })
                continue

            # If visible page citations exist, they must agree with
            # the source/page metadata of the referenced passages.
            if citations:
                citation_locations = set(citations)

                if (
                    not evidence_locations.issubset(citation_locations)
                    or not citation_locations.issubset(evidence_locations)
                ):
                    report.append({
                        "claim": claim_text,
                        "citation_status": "CITATION_EVIDENCE_MISMATCH",
                        "verdict": "INSUFFICIENT",
                        "reason": (
                            "The visible source/page citations do not "
                            "match the referenced passage evidence IDs."
                        ),
                        "evidence_ids": evidence_ids,
                        "citations": [
                            {
                                "source": source,
                                "page": page,
                            }
                            for source, page in citations
                        ],
                    })
                    continue

            # Critical behaviour:
            # Only the exact passages referenced by the IDs are sent
            # to the verifier. Never retrieve all passages from a page.
            verification = _verify_claim_with_ollama(
                claim_text,
                cited_passages,
            )

            report.append({
                "claim": claim_text,
                "citation_status": "VALID",
                "verdict": verification["verdict"],
                "reason": verification["reason"],
                "evidence_ids": evidence_ids,
                "citations": [
                    {
                        "source": source,
                        "page": page,
                    }
                    for source, page in citations
                ],
            })

            continue

        # -------------------------------------------------------
        # LEGACY PAGE-LEVEL MODE
        # -------------------------------------------------------
        if not citations:
            report.append({
                "claim": claim_text,
                "citation_status": "MISSING_CITATION",
                "verdict": "INSUFFICIENT",
                "reason": "The claim does not contain a source citation.",
            })
            continue

        cited_passages = []
        invalid_citations = []

        for source, page in citations:
            key = (
                _normalize(source),
                _normalize(page),
            )

            if key not in evidence_index:
                invalid_citations.append({
                    "source": source,
                    "page": page,
                })
            else:
                cited_passages.extend(evidence_index[key])

        if invalid_citations:
            report.append({
                "claim": claim_text,
                "citation_status": "INVALID_CITATION",
                "verdict": "INSUFFICIENT",
                "reason": (
                    "At least one citation does not match the retrieved "
                    "evidence source and page metadata."
                ),
                "invalid_citations": invalid_citations,
            })
            continue

        verification = _verify_claim_with_ollama(
            claim_text,
            cited_passages,
        )

        report.append({
            "claim": claim_text,
            "citation_status": "VALID",
            "verdict": verification["verdict"],
            "reason": verification["reason"],
            "citations": [
                {
                    "source": source,
                    "page": page,
                }
                for source, page in citations
            ],
        })

    supported = sum(
        item["verdict"] == "SUPPORTED"
        for item in report
    )

    contradicted = sum(
        item["verdict"] == "CONTRADICTED"
        for item in report
    )

    insufficient = sum(
        item["verdict"] == "INSUFFICIENT"
        for item in report
    )

    return {
        "total_claims": len(report),
        "supported_claims": supported,
        "contradicted_claims": contradicted,
        "insufficient_claims": insufficient,
        "claims": report,
    }
