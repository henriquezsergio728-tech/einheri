from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from valhalla_ai.api.schemas import ChatMessage


@dataclass(frozen=True)
class FindingSummary:
    type: str
    severity: str
    count: int


@dataclass(frozen=True)
class ScanResult:
    messages: list[ChatMessage]
    findings: list[FindingSummary]
    redacted: bool
    blocked: bool


@dataclass(frozen=True)
class SecretPattern:
    name: str
    severity: str
    regex: re.Pattern[str]
    placeholder: str
    group: str = "value"


PATTERNS = [
    SecretPattern(
        "private_key",
        "critical",
        re.compile(
            r"(?P<value>-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----)",
            re.S,
        ),
        "PRIVATE_KEY",
    ),
    SecretPattern(
        "seed_phrase",
        "critical",
        re.compile(
            r"(?i)\b(seed|recovery|mnemonic)\s+phrase\s*[:=]\s*(?P<value>[a-z]+(?:\s+[a-z]+){11,23})"
        ),
        "SEED_PHRASE",
    ),
    SecretPattern(
        "database_url",
        "critical",
        re.compile(r"(?P<value>\b[a-z][a-z0-9+.-]*://[^/\s:@]+:[^@\s]+@[^)\]\s]+)", re.I),
        "DATABASE_URL",
    ),
    SecretPattern(
        "authorization_header",
        "credential",
        re.compile(r"(?im)(authorization\s*:\s*bearer\s+)(?P<value>[A-Za-z0-9._~+/=-]{12,})"),
        "BEARER_TOKEN",
    ),
    SecretPattern(
        "bearer_token",
        "credential",
        re.compile(r"(?i)\bbearer\s+(?P<value>[A-Za-z0-9._~+/=-]{20,})"),
        "BEARER_TOKEN",
    ),
    SecretPattern(
        "jwt",
        "credential",
        re.compile(r"(?P<value>eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,})"),
        "JWT",
    ),
    SecretPattern(
        "openai_key",
        "credential",
        re.compile(r"(?P<value>\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b)"),
        "API_KEY",
    ),
    SecretPattern(
        "github_token",
        "credential",
        re.compile(r"(?P<value>\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{20,}\b)"),
        "API_KEY",
    ),
    SecretPattern(
        "api_key",
        "credential",
        re.compile(
            r"(?im)\b([A-Z0-9_]*(?:TOKEN|SECRET|PASSWORD|API_KEY|PRIVATE_KEY)[A-Z0-9_]*\s*=\s*)(?P<value>[^\s#'\"]+)"
        ),
        "API_KEY",
    ),
]


def scan_and_redact(messages: list[ChatMessage]) -> ScanResult:
    counts: Counter[tuple[str, str]] = Counter()
    placeholder_counts: Counter[str] = Counter()
    blocked = False
    redacted_messages: list[ChatMessage] = []

    for message in messages:
        content = message.content
        for pattern in PATTERNS:
            matches = list(pattern.regex.finditer(content))
            if not matches:
                continue
            counts[(pattern.name, pattern.severity)] += len(matches)
            if pattern.severity == "critical":
                blocked = True
                continue

            placeholder_name = pattern.placeholder
            group_name = pattern.group

            def replace(
                match: re.Match[str],
                placeholder_name: str = placeholder_name,
                group_name: str = group_name,
            ) -> str:
                placeholder_counts[placeholder_name] += 1
                placeholder = (
                    f"[REDACTED_{placeholder_name}_{placeholder_counts[placeholder_name]}]"
                )
                start, end = match.span(group_name)
                return (
                    match.string[match.start() : start]
                    + placeholder
                    + match.string[end : match.end()]
                )

            content = pattern.regex.sub(replace, content)
        redacted_messages.append(ChatMessage(role=message.role, content=content))

    findings = [
        FindingSummary(type=name, severity=severity, count=count)
        for (name, severity), count in sorted(counts.items())
    ]
    return ScanResult(
        messages=redacted_messages,
        findings=findings,
        redacted=any(severity == "credential" for _, severity in counts),
        blocked=blocked,
    )
