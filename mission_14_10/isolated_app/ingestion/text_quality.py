import re

SUSPICIOUS_SEQUENCES = ["â¦"]


def inspect_text(text: str) -> dict:
    findings = []

    for sequence in SUSPICIOUS_SEQUENCES:
        for match in re.finditer(re.escape(sequence), text):
            findings.append({
                "sequence": sequence,
                "position": match.start(),
                "context": text[
                    max(0, match.start() - 40):
                    match.end() + 40
                ]
            })

    return {
        "is_clean": len(findings) == 0,
        "total_findings": len(findings),
        "findings": findings
    }


def apply_verified_corrections(
    text: str,
    corrections: dict
) -> tuple[str, list]:

    audit_log = []

    for original, corrected in corrections.items():
        for match in re.finditer(re.escape(original), text):
            audit_log.append({
                "original": original,
                "corrected": corrected,
                "position": match.start()
            })

        text = text.replace(original, corrected)

    return text, audit_log