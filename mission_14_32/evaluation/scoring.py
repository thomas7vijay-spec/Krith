"""Deterministic evaluation accounting; this does not measure real LLM quality."""
from __future__ import annotations


def score_records(records: list[dict]) -> dict:
    """Score one record per frozen case; errors/unavailable remain outside confusion counts."""
    tp = tn = fp = fn = unavailable = errors = 0
    supported = unsupported = 0
    for row in records:
        gold, actual = row.get("gold"), row.get("status")
        if gold == "SUPPORTED":
            supported += 1
            if actual == "SUPPORTED_GENERATED": tp += 1
            elif actual in {"INSUFFICIENT_EVIDENCE", "GENERATION_VALIDATION_FAILED"}: fn += 1
            elif actual == "VALIDATION_UNAVAILABLE": unavailable += 1
            else: errors += 1
        else:
            unsupported += 1
            if actual == "SUPPORTED_GENERATED": fp += 1
            elif actual in {"INSUFFICIENT_EVIDENCE", "GENERATION_VALIDATION_FAILED"}: tn += 1
            elif actual == "VALIDATION_UNAVAILABLE": unavailable += 1
            else: errors += 1
    return {"counts": {"TP":tp,"TN":tn,"FP":fp,"FN":fn,
                        "validation_unavailable":unavailable,"system_or_model_errors":errors},
            "rates": {"unsupported_answer_false_acceptance": fp/unsupported if unsupported else 0.0,
                      "supported_answer_false_rejection": fn/supported if supported else 0.0,
                      "evidence_acceptance_accuracy": tp/supported if supported else 0.0,
                      "evidence_rejection_accuracy": tn/unsupported if unsupported else 0.0},
            "denominators": {"supported":supported,"unsupported":unsupported,"total":len(records)},
            "citation_validity": _citation_rate(records),
            "failure_rate": (unavailable+errors)/len(records) if records else 0.0,
            "latency_ms": None}


def _citation_rate(records):
    generated = [x for x in records if x.get("status") == "SUPPORTED_GENERATED"]
    if not generated:
        return {"valid":0,"invalid":0,"denominator":0}
    valid = sum(x.get("citation_validation") == "VALID" for x in generated)
    return {"valid":valid,"invalid":len(generated)-valid,"denominator":len(generated)}

