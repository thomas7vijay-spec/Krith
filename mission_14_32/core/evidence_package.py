from __future__ import annotations

from .contracts import EvidencePackage, EvidenceRef


class EvidencePackageError(ValueError):
    pass


def make_evidence_package(question: str, document_id: str, passages: list[dict], *,
                          max_items: int = 7, max_chars: int = 12000,
                          approved_quotes_by_chunk: dict[str, tuple[str, ...]] | None = None) -> EvidencePackage:
    if not isinstance(question, str) or not question.strip() or not isinstance(document_id, str):
        raise EvidencePackageError("Question or selected document is invalid.")
    if len(passages) > max_items:
        passages = passages[:max_items]
    items = []
    total = 0
    seen = set()
    for p in passages:
        if not isinstance(p, dict) or not isinstance(p.get("text"), str):
            raise EvidencePackageError("Retrieved passage is malformed.")
        m = p.get("metadata")
        if not isinstance(m, dict) or m.get("document_id") != document_id:
            raise EvidencePackageError("Retrieved passage is outside selected document scope.")
        evidence_id, source, page = m.get("chunk_id"), m.get("source"), m.get("page")
        if (not isinstance(evidence_id, str) or not evidence_id.strip() or evidence_id in seen
                or not isinstance(source, str) or not source.strip() or type(page) is not int or page < 1):
            raise EvidencePackageError("Retrieved passage has invalid provenance.")
        text = p["text"]
        if total + len(text) > max_chars:
            remaining = max_chars - total
            if remaining <= 0:
                break
            text = text[:remaining]
        if not text.strip():
            continue
        approved = tuple((approved_quotes_by_chunk or {}).get(evidence_id, ()))
        if approved_quotes_by_chunk is not None and (not approved or any(q not in text for q in approved)):
            raise EvidencePackageError("Evidence validator did not approve exact source quotations.")
        items.append(EvidenceRef(evidence_id, document_id, source, page, text, approved))
        seen.add(evidence_id)
        total += len(text)
        if total >= max_chars:
            break
    if not items:
        raise EvidencePackageError("No bounded evidence passages are available.")
    return EvidencePackage(document_id, question.strip(), tuple(items))

