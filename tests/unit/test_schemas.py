from __future__ import annotations

import pytest
from pydantic import ValidationError

from einheri.api.schemas import ChatMessage, ChatRequest


def test_rejects_invalid_role():
    with pytest.raises(ValidationError):
        ChatMessage(role="tool", content="nope")


def test_rejects_empty_messages():
    with pytest.raises(ValidationError):
        ChatRequest(messages=[])
