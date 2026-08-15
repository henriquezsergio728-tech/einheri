from __future__ import annotations

from pydantic import BaseModel

STRUCTURED_JSON_SYSTEM_PROMPT = (
    "Return only valid JSON matching the requested schema. Do not include markdown fences, "
    "comments, or explanatory text."
)


class LocalClassification(BaseModel):
    label: str
    confidence: float
    rationale: str
