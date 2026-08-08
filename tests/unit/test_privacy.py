from __future__ import annotations

from valhalla_ai.api.schemas import ChatMessage
from valhalla_ai.privacy import scan_and_redact


def test_api_key_redaction():
    result = scan_and_redact([ChatMessage(role="user", content="API_KEY=secret-value")])
    assert result.redacted is True
    assert "secret-value" not in result.messages[0].content
    assert "[REDACTED_API_KEY_1]" in result.messages[0].content


def test_private_key_blocks_without_returning_value():
    result = scan_and_redact(
        [
            ChatMessage(
                role="user",
                content="-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----",
            )
        ]
    )
    assert result.blocked is True
    assert result.findings[0].type == "private_key"


def test_email_and_uuid_are_not_secrets():
    content = "user@example.com 123e4567-e89b-12d3-a456-426614174000"
    result = scan_and_redact([ChatMessage(role="user", content=content)])
    assert result.findings == []
    assert result.messages[0].content == content
