from __future__ import annotations

import re
from dataclasses import dataclass

from valhalla_ai.config import Settings

CODE_BLOCK_RE = re.compile(
    r"```|^\s*(def|class|function|const|let|var|import|SELECT)\b", re.I | re.M
)
MULTI_STEP_RE = re.compile(
    r"\b(step by step|multi[- ]step|trade[- ]offs?|compare|plan|design)\b", re.I
)

HEAVY_TASK_TYPES = {
    "architecture",
    "system_design",
    "debugging",
    "code_review",
    "security",
    "planning",
}
LIGHT_TASK_TYPES = {"definition", "extraction", "classification", "summarization", "rewrite"}


@dataclass(frozen=True)
class RouteDecision:
    selected_alias: str
    selected_model: str
    reason: str
    complexity_score: int
    forced: bool


class UnknownModelAlias(ValueError):
    pass


class DeterministicRouter:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def route(
        self,
        *,
        prompt: str,
        task_type: str | None = None,
        force_model: str | None = None,
        message_count: int = 1,
    ) -> RouteDecision:
        if force_model is not None:
            if force_model not in self.settings.local_model_aliases:
                raise UnknownModelAlias(f"Unknown local model alias: {force_model}")
            return RouteDecision(
                selected_alias=force_model,
                selected_model=self.settings.local_model_aliases[force_model],
                reason=f"Explicit local model override selected {force_model}",
                complexity_score=self._score(prompt, task_type, message_count)[0],
                forced=True,
            )

        score, reasons = self._score(prompt, task_type, message_count)
        alias = (
            "local-general" if score >= self.settings.routing.complexity_threshold else "local-fast"
        )
        return RouteDecision(
            selected_alias=alias,
            selected_model=self.settings.local_model_aliases[alias],
            reason="; ".join(reasons) if reasons else "Default lightweight local routing",
            complexity_score=score,
            forced=False,
        )

    def _score(
        self, prompt: str, task_type: str | None, message_count: int
    ) -> tuple[int, list[str]]:
        score = 1
        reasons = ["Base local request"]
        normalized_task = (task_type or "").strip().lower().replace("-", "_")
        prompt_lower = prompt.lower()

        if normalized_task in HEAVY_TASK_TYPES:
            score += 2
            reasons.append(f"{normalized_task} tasks usually need deeper reasoning")
        if normalized_task in LIGHT_TASK_TYPES:
            score -= 1
            reasons.append(f"{normalized_task} is usually lightweight")
        if any(word in prompt_lower for word in ("architecture", "system design", "distributed")):
            score += 2
            reasons.append("Architecture or distributed-system language detected")
        if any(word in prompt_lower for word in ("debug", "bug", "stack trace", "code review")):
            score += 2
            reasons.append("Debugging or code-review language detected")
        if any(word in prompt_lower for word in ("security", "threat", "vulnerability", "exploit")):
            score += 2
            reasons.append("Security analysis language detected")
        if MULTI_STEP_RE.search(prompt):
            score += 2
            reasons.append("Multi-step analysis requested")
        if len(prompt) > 2000:
            score += 1
            reasons.append("Prompt length is over 2000 characters")
        if message_count > 1:
            score += 1
            reasons.append("Multiple conversation messages supplied")
        if CODE_BLOCK_RE.search(prompt):
            score += 1
            reasons.append("Code-like content detected")
        if len(prompt) < 160 and any(
            phrase in prompt_lower
            for phrase in ("what is", "define", "briefly explain", "one sentence")
        ):
            score -= 1
            reasons.append("Short definition-style request")
        if len(prompt) < 600 and any(
            phrase in prompt_lower for phrase in ("summarize", "extract", "classify")
        ):
            score -= 1
            reasons.append("Short extraction/classification/summarization request")

        return max(0, min(10, score)), reasons
