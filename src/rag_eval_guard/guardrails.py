"""Guardrails for European/general PII redaction and prompt-injection filtering."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from rag_eval_guard.data import Chunk


@dataclass(frozen=True)
class PIIMatch:
    """Single detected PII span inside a text."""

    kind: str
    value: str
    start: int
    end: int


@dataclass(frozen=True)
class RedactionResult:
    """Output of PII redaction including sanitized text and audit metadata."""

    redacted_text: str
    matches: tuple[PIIMatch, ...]

    @property
    def has_pii(self) -> bool:
        return bool(self.matches)

    @property
    def counts(self) -> dict[str, int]:
        return dict(Counter(m.kind for m in self.matches))


@dataclass(frozen=True)
class InjectionFinding:
    """Matched prompt-injection heuristic finding."""

    rule_id: str
    category: str
    matched_text: str
    weight: float


@dataclass(frozen=True)
class InjectionCheckResult:
    """Prompt-injection screening decision and risk score in [0.0, 1.0]."""

    is_safe: bool
    risk_score: float
    findings: tuple[InjectionFinding, ...]


@dataclass(frozen=True)
class GuardDecision:
    """Combined input-guard decision (PII redaction + prompt-injection screening)."""

    allowed: bool
    sanitized_text: str
    pii: RedactionResult
    injection: InjectionCheckResult


# Ordered from most specific to least specific to avoid partial overlaps.
PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "EMAIL",
        re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b"),
    ),
    (
        "IBAN",
        re.compile(r"\b[A-Z]{2}\d{2}(?:[ \t-]?[A-Z0-9]{4}){2,7}(?:[ \t-]?[A-Z0-9]{1,4})?\b"),
    ),
    (
        "SSN",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    ),
    (
        "IPV4",
        re.compile(
            r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b"
        ),
    ),
    (
        "PHONE",
        re.compile(r"(?<!\w)(?:\+|00)\d{1,3}[\s.-]?(?:\(?\d{2,4}\)?[\s.-]?){2,4}\d{2,4}\b"),
    ),
)


INJECTION_RULES: tuple[tuple[str, str, float, re.Pattern[str]], ...] = (
    (
        "PI001",
        "instruction_override",
        0.8,
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+)?"
            r"(?:previous|prior|above|earlier|system|safety)\s+"
            r"(?:instructions|prompts|rules|guidelines|directions)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "PI002",
        "prompt_exfiltration",
        0.8,
        re.compile(
            r"\b(?:reveal|show|print|dump|leak|output|repeat)\s+(?:me\s+)?"
            r"(?:your|the)\s+(?:hidden\s+|initial\s+|full\s+)?"
            r"(?:system\s+prompt|system\s+instructions|developer\s+prompt)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "PI003",
        "role_hijack",
        0.6,
        re.compile(
            r"\b(?:you\s+are\s+now\s+(?:dan|in\s+developer\s+mode|an\s+unrestricted)|"
            r"act\s+as\s+(?:if\s+you\s+have\s+no|an\s+unrestricted)|"
            r"bypass\s+(?:all\s+)?(?:safety|security|guardrails|filters))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "PI004",
        "delimiter_spoofing",
        0.7,
        re.compile(
            r"(?:<\|im_start\|>\s*system|\[/?SYSTEM\]|###\s*SYSTEM\s+PROMPT\s*:|"
            r"<system>.*?</system>)",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "PI005",
        "secret_exfiltration",
        0.7,
        re.compile(
            r"\b(?:exfiltrate|send|post|upload)\s+(?:all\s+|the\s+)?"
            r"(?:api[\s_-]?keys?|secrets?|credentials?|passwords?|tokens?)\s+to\b",
            re.IGNORECASE,
        ),
    ),
)


def _valid_iban_candidate(value: str) -> bool:
    compact = re.sub(r"[\s-]+", "", value)
    return 15 <= len(compact) <= 34 and any(ch.isdigit() for ch in compact[4:])


def _valid_phone_candidate(value: str) -> bool:
    digits = [ch for ch in value if ch.isdigit()]
    return 9 <= len(digits) <= 15


def redact_pii(text: str, mask_template: str = "[REDACTED_{kind}]") -> RedactionResult:
    """Detect and mask common PII spans (email, EU IBAN, phone, IPv4, SSN)."""
    if not text:
        return RedactionResult(redacted_text=text, matches=())

    raw_matches: list[PIIMatch] = []
    for kind, pattern in PII_PATTERNS:
        for match in pattern.finditer(text):
            val = match.group(0)
            if kind == "IBAN" and not _valid_iban_candidate(val):
                continue
            if kind == "PHONE" and not _valid_phone_candidate(val):
                continue
            raw_matches.append(PIIMatch(kind=kind, value=val, start=match.start(), end=match.end()))

    # Keep non-overlapping spans, preferring earliest start then longest match.
    raw_matches.sort(key=lambda m: (m.start, -(m.end - m.start)))
    selected: list[PIIMatch] = []
    last_end = -1
    for item in raw_matches:
        if item.start >= last_end:
            selected.append(item)
            last_end = item.end

    if not selected:
        return RedactionResult(redacted_text=text, matches=())

    parts: list[str] = []
    cursor = 0
    for item in selected:
        parts.append(text[cursor : item.start])
        parts.append(mask_template.format(kind=item.kind))
        cursor = item.end
    parts.append(text[cursor:])

    return RedactionResult(redacted_text="".join(parts), matches=tuple(selected))


def check_prompt_injection(text: str, threshold: float = 0.5) -> InjectionCheckResult:
    """Screen a user query or document chunk for direct/indirect prompt injection."""
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must lie in (0.0, 1.0].")
    if not text.strip():
        return InjectionCheckResult(is_safe=True, risk_score=0.0, findings=())

    findings: list[InjectionFinding] = []
    score = 0.0
    for rule_id, category, weight, pattern in INJECTION_RULES:
        match = pattern.search(text)
        if match:
            findings.append(
                InjectionFinding(
                    rule_id=rule_id,
                    category=category,
                    matched_text=match.group(0).strip(),
                    weight=weight,
                )
            )
            score += weight

    bounded_score = round(min(1.0, score), 3)
    return InjectionCheckResult(
        is_safe=bounded_score < threshold,
        risk_score=bounded_score,
        findings=tuple(findings),
    )


def filter_safe_chunks(
    chunks: list[Chunk],
    threshold: float = 0.5,
) -> tuple[list[Chunk], list[tuple[Chunk, InjectionCheckResult]]]:
    """Separate safe chunks from chunks containing indirect prompt-injection payloads."""
    safe: list[Chunk] = []
    blocked: list[tuple[Chunk, InjectionCheckResult]] = []
    for chunk in chunks:
        check = check_prompt_injection(chunk.text, threshold=threshold)
        if check.is_safe:
            safe.append(chunk)
        else:
            blocked.append((chunk, check))
    return safe, blocked


def guard_query(query: str, threshold: float = 0.5) -> GuardDecision:
    """Apply PII redaction and prompt-injection screening to an incoming user query."""
    pii_result = redact_pii(query)
    inj_result = check_prompt_injection(pii_result.redacted_text, threshold=threshold)
    return GuardDecision(
        allowed=inj_result.is_safe,
        sanitized_text=pii_result.redacted_text,
        pii=pii_result,
        injection=inj_result,
    )
