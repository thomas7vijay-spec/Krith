"""Conservative, deterministic answerability and citation-provenance checks.

This is not semantic entailment. It accepts only narrowly recognized explicit
fact patterns; unknown or ambiguous questions return VALIDATION_UNAVAILABLE.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import re
from typing import Any


SUPPORTED = "SUPPORTED"
INSUFFICIENT = "INSUFFICIENT_EVIDENCE"
UNAVAILABLE = "VALIDATION_UNAVAILABLE"
SYSTEM_ERROR = "SYSTEM_ERROR"


@dataclass(frozen=True)
class Requirement:
    requirement_id: str
    kind: str
    terms: tuple[str, ...]
    question_segment: str


@dataclass(frozen=True)
class ValidationResult:
    status: str
    message: str
    supporting_chunks: tuple[dict[str, Any], ...] = ()
    supporting_quotes: tuple[dict[str, str], ...] = ()
    requirements: tuple[dict[str, Any], ...] = ()
    reason: str = ""


_NUMERIC_WORDS = re.compile(r"\b(?:how many|how much|what (?:was|is) .{0,60}\b(?:revenue|amount|number|percentage|percent|improvement|increase|decrease)|what exact percentage|what percentage|what percent|exactly how many|in fiscal year|in fy)\b", re.I)
_CAUSE_WORDS = re.compile(r"\b(?:cause|caused|causes|causing|lead to|led to|result in|resulted in|result from|resulted from|because|consequence of|as a result of|triggered)\b", re.I)
_COMPOUND_SOLVER = re.compile(r"\brole of (?:the )?numerical solvers?.{0,120}\band\b.{0,100}\bhow (?:can|do|will)?\s*(?:the )?gpus?\b", re.I)
_SOLVER_GPU_COMPOUND = re.compile(
    r"\b(?:role|purpose|function|how|what)\b.{0,100}\b(?:numerical|iterative)?\s*solvers?\b"
    r".{0,120}\b(?:simulation|engineering|differential equations?)\b.{0,120}\band\b"
    r".{0,50}\b(?:how|what)\b.{0,50}\b(?:gpu|gpus|cuda)\b", re.I)
_PERCENT_WORDS = re.compile(r"\b(?:percentage|percent|improvement|improve|increase|decrease)\b", re.I)
_NUMBER = re.compile(r"(?<![\w])(?:\$\s*)?\d[\d,]*(?:\.\d+)?\s*(?:%|percent|million|billion|trillion)?\b", re.I)
_YEAR = re.compile(r"\b(?:19|20|21)\d{2}\b")
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_FREQUENCY_INTERVAL = re.compile(
    r"\b(?:every|each)\s+(\d+(?:\.\d+)?)\s+"
    r"(seconds?|minutes?|hours?|days?|weeks?|months?|years?)\b", re.I)
_MEASUREMENT_UNIT = r"(?:[a-zµμ°%][a-z0-9µμ°%./·^²³−-]*|[\"'′″])"
_MEASURED_QUANTITY = re.compile(
    rf"(?P<number>{_NUMBER.pattern})\s*(?P<unit>{_MEASUREMENT_UNIT})", re.I)
_SHUTDOWN_COMPARATORS = (
    "at least|at most|no less than|no more than|greater than|less than|"
    "above|below|over|under|exceeding|exceeded|exceeds|exceed")
_CONSECUTIVE_COUNTS = (
    "\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    "thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|"
    "thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold().replace("’", "'").replace("–", "-")).strip()


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text) if s.strip()]


def _evidence_hits(evidence: list[dict], selected_document_id: str, page_count: int) -> tuple[list[dict], str | None]:
    valid = []
    seen = set()
    for item in evidence:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            return [], "Malformed retrieved evidence."
        meta = item.get("metadata")
        if not isinstance(meta, dict):
            return [], "Evidence metadata is missing."
        doc = meta.get("document_id")
        page = meta.get("page")
        chunk_id = meta.get("chunk_id")
        source = meta.get("source")
        if doc != selected_document_id:
            return [], "Retrieved evidence crossed the selected-document boundary."
        if type(page) is not int or page < 1 or page > page_count:
            return [], "Retrieved evidence has an invalid page citation."
        if not isinstance(chunk_id, str) or not chunk_id.strip() or not isinstance(source, str) or not source.strip():
            return [], "Retrieved evidence has incomplete citation provenance."
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        valid.append(item)
    return valid, None


def _recognize(question: str) -> tuple[list[Requirement], str | None]:
    q = _norm(question)
    # Narrow frequency form. Keep the complete subject/action/object clause;
    # support validation below must bind all of it to an explicit interval.
    frequency = re.fullmatch(r"how often does (.+?)\??", q)
    if frequency:
        clause = frequency.group(1).strip()
        words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", clause)
        if len(words) < 2:
            return [], "Frequency question must identify a subject and action."
        return [Requirement("requested_frequency", "frequency", (clause,), question)], None

    # A measured fact conditioned on a stated quantity, such as "What flow
    # was measured at 2 bar?" Keep the metric and condition bound together.
    conditioned = re.fullmatch(
        rf"what\s+(.+?)\s+was\s+measured\s+at\s+({_MEASURED_QUANTITY.pattern})\??", q)
    if conditioned:
        measurement, condition = conditioned.group(1), conditioned.group(2)
        if not re.fullmatch(r"[a-z0-9][a-z0-9 -]*", measurement):
            return [], "Measured quantity request is ambiguous."
        return [Requirement("requested_conditioned_measurement", "conditioned_measurement",
                            (measurement.strip(), condition.strip()), question)], None

    shutdown = re.fullmatch(
        r"what\s+(.+?)\s+condition\s+stops\s+the\s+(.+?),\s*"
        r"and\s+what\s+alarm\s+is\s+recorded\??", q)
    if shutdown:
        measurement, equipment = (part.strip() for part in shutdown.groups())
        if (not re.fullmatch(r"[a-z0-9][a-z0-9 -]*", measurement)
                or not re.fullmatch(r"[a-z0-9][a-z0-9 -]*", equipment)):
            return [], "Shutdown condition and alarm request is ambiguous."
        return [Requirement("shutdown_trigger_and_alarm", "shutdown_event",
                            (measurement, equipment), question)], None

    # Multi-part engineering question from the manual acceptance protocol.
    if _COMPOUND_SOLVER.search(q) or _SOLVER_GPU_COMPOUND.search(q):
        return [
            Requirement("solver_role", "solver_role", ("numerical solver", "simulation"), question),
            Requirement("gpu_acceleration", "gpu_acceleration", ("gpu",), question),
        ], None

    # Quantified facts are accepted only when the requested entity, metric,
    # year/qualifier and a concrete value co-occur in an explicit sentence.
    if _NUMERIC_WORDS.search(q) or _PERCENT_WORDS.search(q) or re.search(r"\b(?:total )?revenue\b", q) or re.search(r"\bhow many\b", q):
        if re.search(r"\b(?:revenue|amount|number|percentage|percent|improvement|increase|decrease|pages|items|people|records)\b", q) or re.search(r"\bhow many\b", q):
            return [Requirement("requested_value", "numeric", (), question)], None
        return [], "Question asks for a quantity but its requested metric is ambiguous."

    if _CAUSE_WORDS.search(q):
        return [Requirement("causal_relation", "causal", (), question)], None

    # Keep GPU acceleration questions on the stricter target/relationship rule
    # rather than the generic entity-action matcher.
    m = re.fullmatch(r"what does (?:the )?(gpu|gpus|cuda) accelerate\??", q)
    if m:
        return [Requirement("gpu_acceleration", "gpu_acceleration", (m.group(1),), question)], None

    # A narrow, transparent relational form: What does ENTITY do/accelerate?
    m = re.fullmatch(r"what does (.+?) (do|accelerate|solve|enable)\??", q)
    if m:
        return [Requirement("entity_action", "entity_action", (m.group(1), m.group(2)), question)], None

    # Simple definitional questions: What is X? Require explicit copular or
    # purpose wording in a sentence that names X and provides a predicate.
    m = re.fullmatch(r"what is (?:the )?(.+?)\??", q)
    if m:
        subject = m.group(1)
        if len(subject.split()) > 9:
            return [], "Question scope is too broad for deterministic validation."
        return [Requirement("definition", "definition", (subject,), question)], None

    # Temporal requests need a date/year explicitly tied to the asked event.
    if re.search(r"\b(?:when|what date|which year|by what date|before what date)\b", q):
        return [Requirement("requested_date", "date", (), question)], None

    return [], "Question form is outside the deterministic validator's supported grammar."


def _numeric_support(question: str, sentence: str) -> bool:
    q, s = _norm(question), _norm(sentence)
    if re.search(r"\b(?:may|might|could|possibly|approximately|about|estimated|estimate)\b", s):
        return False
    years = _YEAR.findall(question)
    if years and not all(year in sentence for year in years):
        return False
    value = _numeric_value(question, sentence)
    if value is None:
        return False
    # Keep the requested subject present in the same statement. Named entity
    # words are extracted conservatively from the question before the metric.
    metric = re.search(r"\b(?:total )?(?:revenue|amount|number|percentage|percent|improvement|increase|decrease)\b", q)
    if metric:
        subject = q[:metric.start()].strip(" ?'s")
        subject_words = [w.removesuffix("'s") for w in subject.split() if len(w) > 2 and w not in {"what", "was", "is", "the", "exact"}]
        if subject_words and not any(w in s for w in subject_words):
            return False
    requested_entities = [entity.casefold() for entity in re.findall(r"\b[A-Z][A-Za-z0-9.-]{2,}\b", question)
                          if entity.casefold() not in {"what", "which", "when", "where", "who", "how", "did", "does", "is", "are"}]
    if requested_entities and not all(entity in s for entity in requested_entities):
        return False
    if re.search(r"\b(?:improvement|increase|decrease)\b", q) and not re.search(r"\b(?:improv|increas|decreas)", s):
        return False
    return True


def _numeric_value(question: str, sentence: str) -> str | None:
    """Extract a value locally attached to the requested metric, not any number."""
    q, s = _norm(question), _norm(sentence)
    amount = r"(?:\$\s*\d[\d,]*(?:\.\d+)?(?:\s*(?:million|billion|trillion))?|\d[\d,]*(?:\.\d+)?\s*(?:million|billion|trillion)(?:\s+dollars?)?)"
    if "revenue" in q:
        match = re.search(rf"\brevenue\b.{{0,30}}?\b(?:was|of|reached|totaled|is)?\s*({amount})", s)
        return match.group(1).strip() if match else None
    if re.search(r"\b(?:percentage|percent|improvement|increase|decrease)\b", q):
        match = re.search(r"\b\d[\d,]*(?:\.\d+)?\s*(?:%|percent)(?![a-z])", s)
        if not match:
            return None
        metric = re.search(r"\b(?:improvement|increase|decrease)\b", q)
        if metric and not re.search(rf"{re.escape(match.group(0))}.{{0,30}}\b(?:improvement|increase|decrease)\b|\b(?:improvement|increase|decrease)\b.{{0,30}}{re.escape(match.group(0))}", s):
            return None
        return match.group(0).strip()
    if re.search(r"\bpages\b", q):
        match = re.search(r"\b\d[\d,]*\s+pages?\b", s)
        return match.group(0) if match else None
    count_request = re.search(r"\bhow many ([a-z-]+)", q)
    if count_request:
        unit = count_request.group(1).rstrip("s")
        match = re.search(rf"\b\d[\d,]*\s+{re.escape(unit)}s?\b", s)
        return match.group(0) if match else None
    return None


def _causal_support(question: str, sentence: str) -> bool:
    q, s = _norm(question), _norm(sentence)
    # Only the explicit directional question grammar is recognized. Direction
    # is checked; co-occurrence and reverse causal language cannot pass.
    match = re.fullmatch(r"(?:did|does|has|have) (.+?) cause(?:d)? (.+?)\??", q)
    if not match:
        return False
    cause, effect = (part.strip(" ?.") for part in match.groups())
    if not cause or not effect:
        return False
    direct = re.search(rf"\b{re.escape(cause)}\b.{{0,45}}\b(?:caused|causes|triggered|led to|resulted in)\b.{{0,45}}\b{re.escape(effect)}\b", s)
    inverse_passive = re.search(rf"\b{re.escape(effect)}\b.{{0,25}}\b(?:was |is )?(?:caused by|triggered by|a consequence of|resulted from)\b.{{0,45}}\b{re.escape(cause)}\b", s)
    because = re.search(rf"\b{re.escape(effect)}\b.{{0,30}}\bbecause of\b.{{0,30}}\b{re.escape(cause)}\b", s)
    relation = direct or inverse_passive or because
    if not relation:
        return False
    surrounding = s[max(0, relation.start() - 30):relation.end()]
    return not re.search(r"\b(?:not|never|no evidence|may|might|could|possibly|uncertain whether)\b", surrounding)


def _supports(req: Requirement, question: str, sentence: str) -> bool:
    s, q = _norm(sentence), _norm(question)
    if req.kind == "numeric":
        return _numeric_support(question, sentence)
    if req.kind == "frequency":
        return bool(_frequency_interval_matches(req.terms[0], sentence))
    if req.kind == "conditioned_measurement":
        return bool(_conditioned_measurement_values(req.terms[0], req.terms[1], sentence))
    if req.kind == "shutdown_event":
        return False  # Jointly validated with event provenance in validate_evidence.
    if req.kind == "date":
        years_q = _YEAR.findall(question)
        if years_q and not all(y in sentence for y in years_q):
            return False
        asked_subject = re.search(r"\b(?:did|does) the ([\w -]+?)\s+(launch|start|begin|release|open|publish)\b", q)
        asked_passive = re.search(r"\bwhen was the ([\w -]+?)\s+(?:published|released|launched|opened)\b", q)
        subject_match = asked_subject or asked_passive
        if not subject_match:
            return False
        subject = subject_match.group(1).strip()
        if subject not in s or not re.search(r"\b(?:launch|launched|start|started|begin|began|release|released|open|opened|publish|published)\b", s):
            return False
        return bool(_YEAR.search(sentence) or re.search(r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}\b", s))
    if req.kind == "causal":
        return _causal_support(question, sentence)
    if req.kind == "solver_role":
        # Kept as a direct-evidence fast path. Split-passage support is handled
        # by _solver_role_matches so that unrelated keyword co-occurrence does
        # not satisfy the requirement.
        direct = re.search(
            r"\b(?:numerical|iterative) solvers?\b.{0,35}\b(?:compute|computes|solve|solves|model|models|simulate|simulates|enable|enables|perform|performs|are used|used)\b.{0,90}\bsimulation\b", s)
        if not direct:
            return False
        clause = s[direct.start():direct.end()]
        return not re.search(r"\b(?:not|never|no|cannot|can't|may|might|could|possibly|uncertain)\b", clause)
    if req.kind == "gpu_acceleration":
        target = r"(?:matrix|vector|stencil|solver|equation|differential|simulation|computation|operation|calculation|workload)\w*"
        # A question or a hyphenated heading ("GPU-accelerated simulation")
        # is not itself an explanatory assertion. Require the finite verb form.
        if "?" in sentence:
            return False
        direct = re.search(rf"\b(?:gpu|gpus|cuda)\b.{{0,30}}\b(?:can\s+)?accelerate(?:s)?\b.{{0,50}}\b{target}\b", s)
        passive = re.search(rf"\b{target}\b.{{0,30}}\b(?:accelerated|sped up)\b.{{0,30}}\b(?:gpu|gpus|cuda)\b", s)
        relation = direct or passive
        if not relation:
            return False
        surrounding = s[max(0, relation.start() - 30):relation.end()]
        return not re.search(r"\b(?:not|never|no|cannot|can't|may|might|could|possibly|uncertain)\b", surrounding)
    if req.kind == "entity_action":
        subject = req.terms[0]
        if "?" in sentence:
            return False
        if subject not in s:
            return False
        if re.search(r"\b(?:does not|do not|did not|never|cannot|can't|is not|are not|not stated|doesn't|don't|may|might|could|possibly|reportedly)\b", s):
            return False
        action = req.terms[1]
        patterns = {"accelerate": r"\baccelerate(?:s|d)?\b", "solve": r"\bsolv(?:e|es|ed|ing)\b",
                    "enable": r"\benabl\w*\b", "do": r"\b(?:do|comput\w*|uses?|provid\w*|support\w*|develop\w*|announc\w*|manufactur\w*)\b"}
        return bool(re.search(patterns[action], s))
    if req.kind == "definition":
        subject = req.terms[0]
        if subject not in s:
            return False
        if re.search(r"\b(?:is not|are not|not defined|not specified|no information|does not state|not established|may|might|could|possibly|reportedly)\b", s):
            return False
        return bool(re.search(r"\b(?:is|are|means|refers to|serves as|used for|designed to|enables|supports|consists of)\b", s))
    return False


def _verb_forms(verb: str) -> tuple[str, ...]:
    """Generate conservative regular present/past/progressive forms."""
    forms = {verb}
    if len(verb) > 1 and verb.endswith("y") and verb[-2] not in "aeiou":
        forms.update((verb[:-1] + "ies", verb[:-1] + "ied", verb[:-1] + "ying"))
    elif verb.endswith("e"):
        forms.update((verb + "s", verb + "d", verb[:-1] + "ing"))
    else:
        forms.update((verb + "s", verb + "es", verb + "ed", verb + "ing"))
    return tuple(sorted(forms, key=len, reverse=True))


def _frequency_interval_matches(clause: str, sentence: str) -> list[tuple[str, str]]:
    """Find intervals directly attached to an exact subject/action/object clause.

    This intentionally supports a narrow, contiguous English clause. It does
    not infer relations from co-occurring words elsewhere in the passage.
    """
    words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", _norm(clause))
    text = _norm(sentence)
    if len(words) < 2 or "?" in sentence:
        return []
    results: set[tuple[str, str]] = set()
    # The first token is part of the subject; each following token is tried
    # as the action so no entity or action vocabulary is hard-coded.
    for split in range(1, len(words)):
        subject, verb, obj = words[:split], words[split], words[split + 1:]
        subject_pattern = r"\b" + r"\s+".join(map(re.escape, subject)) + r"\b"
        object_pattern = (r"\s+" + r"\s+".join(map(re.escape, obj)) + r"\b") if obj else ""
        forms = "|".join(map(re.escape, _verb_forms(verb)))
        pattern = re.compile(subject_pattern + r"\s+(?:" + forms + r")" + object_pattern
                             + r"\s*[,;:]?\s*" + _FREQUENCY_INTERVAL.pattern, re.I)
        for match in pattern.finditer(text):
            interval = _FREQUENCY_INTERVAL.search(text, match.start())
            if interval and interval.start() <= match.end() and interval.end() == match.end():
                unit = interval.group(2).casefold().rstrip("s")
                results.add((verb, f"{interval.group(1)} {unit}"))
    return sorted(results)


def _quantity_key(quantity: str) -> str | None:
    match = _MEASURED_QUANTITY.fullmatch(_norm(quantity))
    if not match:
        return None
    number = match.group("number").replace(",", "")
    try:
        normalized_number = str(Decimal(number).normalize())
    except Exception:
        return None
    return f"{normalized_number} {match.group('unit').casefold()}"


def _conditioned_measurement_values(measurement: str, condition: str,
                                    sentence: str) -> list[str]:
    """Return values explicitly linked to this metric and condition in-sentence."""
    if re.search(r"\b(?:may|might|could|possibly|approximately|about|estimated|estimate)\b",
                 sentence, re.I):
        return []
    condition_match = _MEASURED_QUANTITY.fullmatch(_norm(condition))
    if not condition_match:
        return []
    condition_text = (re.escape(condition_match.group("number")) + r"\s*" +
                      re.escape(condition_match.group("unit")))
    metric_text = r"\s+".join(re.escape(part) for part in measurement.split())
    quantity_text = rf"(?P<value>{_MEASURED_QUANTITY.pattern})"
    # Accept only direct clause patterns. This prevents an unrelated number
    # or condition elsewhere in the same sentence from filling the request.
    patterns = (
        rf"\b(?:at|under)\s+{condition_text}(?![\w/])\s*,?\s+(?:the\s+)?(?:measured\s+)?"
        rf"{metric_text}\s+(?:was|is)\s+{quantity_text}(?![\w/])",
        rf"\b(?:the\s+)?{metric_text}\s+(?:was\s+)?measured\s+(?:at|under)\s+"
        rf"{condition_text}(?![\w/])\s+(?:was|is)\s+{quantity_text}(?![\w/])",
        rf"\b(?:the\s+)?{metric_text}\s+(?:was|is)\s+{quantity_text}(?![\w/])\s+"
        rf"(?:at|under)\s+{condition_text}(?![\w/])",
    )
    values = set()
    text = _norm(sentence)
    for source_pattern in patterns:
        pattern = re.compile(source_pattern, re.I)
        for match in pattern.finditer(text):
            value = _quantity_key(match.group("value"))
            if value is not None:
                values.add(value)
    return sorted(values)


def _shutdown_event_records(measurement: str, equipment: str,
                            hits: list[dict]) -> list[tuple[dict, str, tuple[str, ...]]]:
    """Extract complete, single-sentence trigger/shutdown/alarm records.

    A generic "reading" inherits a measurement only from the immediately
    preceding sentence in the same retrieved chunk when it names that metric,
    describes sampling/measurement, and shares an explicit non-generic subject
    token with the shutdown event.
    """
    metric = r"\s+".join(re.escape(part) for part in measurement.split())
    target = r"\s+".join(re.escape(part) for part in equipment.split())
    pattern = re.compile(
        rf"\b(?:when|if)\s+(?:a\s+)?(?:(?:the\s+)?{metric}\s+)?"
        rf"(?:readings?|measurements?)\s+(?:(?:is|are)\s+)?"
        rf"(?P<comparator>{_SHUTDOWN_COMPARATORS})\s+"
        rf"(?P<threshold>{_MEASURED_QUANTITY.pattern})\s+"
        rf"(?:in|for|over)\s+(?P<count>{_CONSECUTIVE_COUNTS})\s+"
        rf"consecutive\s+(?P<count_unit>samples?|readings?|cycles?|measurements?)\s*,?\s*"
        rf"(?:(?:the|a)\s+)?[a-z0-9-]+(?:\s+[a-z0-9-]+){{0,2}}\s+"
        rf"(?P<action>stops?|shuts\s+down|shuts\s+off|halts?)\s+"
        rf"(?:the\s+)?{target}\s+and\s+(?P<record_action>records?|logs?)\s+"
        rf"(?:an?\s+)?alarm(?:\s+code)?\s+(?P<alarm>[a-z0-9-]+)\b", re.I)
    generic = {"the", "a", "an", "when", "if", "is", "are", "was", "were", "in",
               "at", "on", "and", "or", "of", "to", "for", "from", "as", "every",
               "above", "below", "over", "under", "consecutive", "reading", "readings",
               "measurement", "measurements", "sample", "samples", "cycle", "cycles"}
    metric_re = re.compile(rf"\b{metric}\b", re.I)
    sampling_re = re.compile(r"\b(?:sampl\w*|measur\w*|monitor\w*)\b", re.I)
    event_records = []
    for hit in hits:
        # PDF text extraction can wrap a single sentence onto the next line.
        # Join single line breaks but keep blank-line paragraph boundaries.
        event_text = re.sub(r"(?<!\n)\n(?!\n)", " ", hit["text"])
        sentences = _sentences(event_text)
        for index, sentence in enumerate(sentences):
            match = pattern.search(sentence)
            if not match:
                continue
            event_text = _norm(sentence)
            direct_metric_link = bool(re.search(
                rf"\b(?:the\s+)?{metric}\s+(?:readings?|measurements?)\b", event_text, re.I))
            contextual_metric_link = False
            if not direct_metric_link and index > 0:
                previous = _norm(sentences[index - 1])
                shared = ({word for word in re.findall(r"[a-z0-9-]+", previous) if word not in generic}
                          & {word for word in re.findall(r"[a-z0-9-]+", event_text) if word not in generic})
                contextual_metric_link = bool(metric_re.search(previous) and sampling_re.search(previous) and shared)
            if not (direct_metric_link or contextual_metric_link):
                continue
            threshold = _quantity_key(match.group("threshold"))
            if threshold is None:
                continue
            signature = (
                match.group("comparator").casefold(), threshold,
                match.group("count").casefold(), match.group("count_unit").casefold().rstrip("s"),
                match.group("action").casefold(), match.group("record_action").casefold(),
                match.group("alarm").casefold(),
            )
            event_records.append((hit, sentence, signature))
    return event_records


_SOLVER_OPERATION = re.compile(
    r"\b(?:numerical|iterative) solvers?\b.{0,100}\b(?:solve|solves|compute|computes|update|updates|"
    r"repeatedly updates|start with an estimate|check convergence|improve convergence)\b", re.I)
_SOLVER_SIMULATION_LINK = re.compile(
    r"\bsimulat(?:e|es|ed|ing|ion|ions)\b.{0,100}\bsolver iterations?\b|"
    r"\bsolver iterations?\b.{0,100}\bsimulat(?:e|es|ed|ing|ion|ions)\b", re.I)
_NEGATED_SOLVER_CLAUSE = re.compile(
    r"\b(?:not|never|no|cannot|can't|does not|do not|did not|doesn't|don't|didn't|isn't|aren't|may|might|could|possibly|uncertain)\b", re.I)


def _has_negative_scope(sentence: str, match: re.Match) -> bool:
    normalized = _norm(sentence)
    return bool(_NEGATED_SOLVER_CLAUSE.search(normalized[max(0, match.start() - 24):match.end()]))


def _solver_role_matches(all_sentences: list[tuple[dict, str]]) -> tuple[list[tuple[dict, str]], list[str]]:
    """Require an explicit solver operation and an explicit link to simulation.

    The two facets may be stated in different retrieved chunks. This is a
    conservative relation pattern, not a semantic model: simple co-occurrence
    of solver and simulation terms is never enough.
    """
    direct_pattern = re.compile(
        r"\b(?:numerical|iterative) solvers?\b.{0,35}\b(?:compute|computes|solve|solves|model|models|"
        r"simulate|simulates|enable|enables|perform|performs|are used|used)\b.{0,90}\bsimulation\b", re.I)
    direct_raw = [(hit, sentence, direct_pattern.search(_norm(sentence))) for hit, sentence in all_sentences]
    direct_raw = [(hit, sentence, match) for hit, sentence, match in direct_raw if match]
    operations_raw = [(hit, sentence, _SOLVER_OPERATION.search(_norm(sentence)))
                      for hit, sentence in all_sentences]
    operations_raw = [(hit, sentence, match) for hit, sentence, match in operations_raw if match]
    links_raw = [(hit, sentence, _SOLVER_SIMULATION_LINK.search(_norm(sentence)))
                 for hit, sentence in all_sentences]
    links_raw = [(hit, sentence, match) for hit, sentence, match in links_raw if match]
    if any(_has_negative_scope(sentence, match)
           for _, sentence, match in direct_raw + operations_raw + links_raw):
        return [], ["contradictory_solver_evidence"]
    direct = [(hit, sentence) for hit, sentence, match in direct_raw]
    if direct:
        return direct, ["explicit_solver_role_in_simulation"]
    operations = operations_raw
    links = links_raw
    if operations and links:
        matched = []
        for hit, sentence, _ in operations + links:
            if not any(old_hit["metadata"]["chunk_id"] == hit["metadata"]["chunk_id"]
                       and old_sentence == sentence for old_hit, old_sentence in matched):
                matched.append((hit, sentence))
        return matched, ["solver_operation", "simulation_solver_iteration_link"]
    facets = []
    if operations:
        facets.append("solver_operation")
    if links:
        facets.append("simulation_solver_iteration_link")
    return [], facets


def _gpu_facets(all_sentences: list[tuple[dict, str]]) -> tuple[list[tuple[dict, str]], list[str]]:
    target = r"(?:matrix|vector|stencil|solver|equation|differential|simulation|computation|operation|calculation|workload)\w*"
    raw_relations = []
    for hit, sentence in all_sentences:
        if "?" in sentence:
            continue
        s = _norm(sentence)
        relation = (re.search(rf"\b(?:gpu|gpus|cuda)\b.{{0,30}}\b(?:can\s+)?accelerate(?:s)?\b.{{0,50}}\b{target}\b", s)
                    or re.search(rf"\b{target}\b.{{0,30}}\b(?:accelerated|sped up)\b.{{0,30}}\b(?:gpu|gpus|cuda)\b", s))
        if relation:
            raw_relations.append((hit, sentence, relation))
    if any(_has_negative_scope(sentence, match) for _, sentence, match in raw_relations):
        return [], ["contradictory_gpu_evidence"]
    matched = [(hit, sentence) for hit, sentence in all_sentences
               if _supports(Requirement("gpu_acceleration", "gpu_acceleration", (), ""), "", sentence)]
    if matched:
        return matched, ["gpu_or_cuda", "explicit_acceleration", "computational_target"]
    facets = set()
    for _, sentence in all_sentences:
        s = _norm(sentence)
        if re.search(r"\b(?:gpu|gpus|cuda)\b", s):
            facets.add("gpu_or_cuda")
        if re.search(r"\baccelerat\w*\b|\bsped up\b|\bparallel\b", s):
            facets.add("explicit_acceleration")
        if re.search(rf"\b{target}\b", s):
            facets.add("computational_target")
    return [], [x for x in ("gpu_or_cuda", "explicit_acceleration", "computational_target") if x in facets]


def validate_evidence(question: str, evidence: list[dict], *, selected_document_id: str,
                      page_count: int) -> ValidationResult:
    """Validate only supported deterministic patterns; fail closed otherwise."""
    if not isinstance(question, str) or not question.strip():
        return ValidationResult(SYSTEM_ERROR, "The question could not be validated.", reason="invalid_question")
    if type(page_count) is not int or page_count < 1:
        return ValidationResult(SYSTEM_ERROR, "Selected document page metadata is invalid.", reason="invalid_document_pages")
    if not isinstance(evidence, list):
        return ValidationResult(SYSTEM_ERROR, "Retrieved evidence could not be validated.", reason="invalid_evidence_collection")
    if not evidence:
        return ValidationResult(INSUFFICIENT, "The selected document does not provide sufficient evidence to answer this question.", reason="no_retrieved_evidence")
    hits, error = _evidence_hits(evidence, selected_document_id, page_count)
    if error:
        return ValidationResult(SYSTEM_ERROR, "Krith could not validate evidence provenance.", reason=error)
    requirements, unsupported_grammar = _recognize(question)
    if unsupported_grammar:
        return ValidationResult(UNAVAILABLE, "Krith could not reliably verify whether the retrieved evidence answers this question.", reason=unsupported_grammar)
    all_sentences = [(hit, sentence) for hit in hits for sentence in _sentences(hit["text"])]
    trace = []
    supporters = {}
    quotes = {}
    for req in requirements:
        matched_facets = []
        required_facets = []
        if req.kind == "solver_role":
            matched, matched_facets = _solver_role_matches(all_sentences)
            required_facets = (matched_facets[:] if matched_facets == ["explicit_solver_role_in_simulation"]
                               else ["solver_operation", "simulation_solver_iteration_link"])
        elif req.kind == "gpu_acceleration":
            matched, matched_facets = _gpu_facets(all_sentences)
            required_facets = ["gpu_or_cuda", "explicit_acceleration", "computational_target"]
        elif req.kind == "shutdown_event":
            shutdown_records = _shutdown_event_records(req.terms[0], req.terms[1], hits)
            matched = [(hit, sentence) for hit, sentence, _ in shutdown_records]
            required_facets = ["requested_measurement", "comparator_and_threshold_unit",
                               "consecutive_sample_count", "requested_equipment_shutdown",
                               "alarm_recorded_in_same_event"]
            if matched:
                matched_facets = required_facets[:]
        else:
            matched = [(hit, sentence) for hit, sentence in all_sentences if _supports(req, question, sentence)]
        trace.append({"requirement_id": req.requirement_id, "kind": req.kind,
                      "supported": bool(matched), "supporting_chunk_ids": [h["metadata"]["chunk_id"] for h, _ in matched],
                      "required_facets": required_facets, "matched_facets": matched_facets})
        if not matched:
            return ValidationResult(INSUFFICIENT, "The selected document does not provide sufficient evidence to answer this question.",
                                    requirements=tuple(trace), reason=f"missing_requirement:{req.requirement_id}")
        for hit, _ in matched:
            supporters[hit["metadata"]["chunk_id"]] = hit
        for hit, sentence in matched:
            quotes[(hit["metadata"]["chunk_id"], sentence)] = {"chunk_id": hit["metadata"]["chunk_id"], "text": sentence}
        if req.kind == "numeric":
            values = {(_numeric_value(question, sentence) or "").casefold().replace(" ", "") for _, sentence in matched}
            values.discard("")
            if len(values) > 1:
                return ValidationResult(UNAVAILABLE,
                    "Krith could not reliably verify whether the retrieved evidence answers this question.",
                    requirements=tuple(trace), reason="conflicting_requested_values")
        if req.kind == "frequency":
            relations = {relation for _, sentence in matched
                         for relation in _frequency_interval_matches(req.terms[0], sentence)}
            intervals = {interval for _, interval in relations}
            actions = {action for action, _ in relations}
            if len(intervals) > 1 or len(actions) > 1:
                return ValidationResult(UNAVAILABLE,
                    "Krith could not reliably verify whether the retrieved evidence answers this question.",
                    requirements=tuple(trace), reason="conflicting_frequency_intervals")
        if req.kind == "conditioned_measurement":
            values = {value for _, sentence in matched
                      for value in _conditioned_measurement_values(req.terms[0], req.terms[1], sentence)}
            if len(values) > 1:
                return ValidationResult(UNAVAILABLE,
                    "Krith could not reliably verify whether the retrieved evidence answers this question.",
                    requirements=tuple(trace), reason="conflicting_conditioned_measurement_values")
        if req.kind == "shutdown_event":
            signatures = {signature for _, _, signature in shutdown_records}
            if len(signatures) > 1:
                return ValidationResult(UNAVAILABLE,
                    "Krith could not reliably verify whether the retrieved evidence answers this question.",
                    requirements=tuple(trace), reason="conflicting_shutdown_event_records")
    supporting = tuple(supporters.values())
    return ValidationResult(SUPPORTED, "Retrieved evidence supports the recognized requested fact(s).",
                            supporting_chunks=supporting, supporting_quotes=tuple(quotes.values()),
                            requirements=tuple(trace), reason="all_requirements_explicitly_matched")


def validate_citations(result: ValidationResult, *, selected_document_id: str,
                       page_count: int, retrieved: list[dict]) -> tuple[list[dict], str | None]:
    """Return only citations tied to supporting retrieved chunks; fail closed."""
    if result.status != SUPPORTED:
        return [], None
    retrieved_ids = {h.get("metadata", {}).get("chunk_id") for h in retrieved if isinstance(h, dict)}
    citations, seen = [], set()
    for hit in result.supporting_chunks:
        meta = hit.get("metadata", {})
        page, doc, chunk_id, source = meta.get("page"), meta.get("document_id"), meta.get("chunk_id"), meta.get("source")
        if (doc != selected_document_id or chunk_id not in retrieved_ids or type(page) is not int
                or not 1 <= page <= page_count or not isinstance(source, str) or not source.strip()):
            return [], "Supporting passage citation failed provenance validation."
        key = (doc, page, chunk_id)
        if key not in seen:
            citations.append({"source": source, "page": page, "document_id": doc, "chunk_id": chunk_id})
            seen.add(key)
    if not citations:
        return [], "A supported answer must have at least one supporting citation."
    return citations, None
