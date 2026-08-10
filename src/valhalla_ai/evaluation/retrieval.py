from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources
from typing import Any

from valhalla_ai.knowledge.models import Collection, SearchResult
from valhalla_ai.knowledge.service import KnowledgeService
from valhalla_ai.orchestration.knowledge_context import KnowledgeContextBuilder

CASE_RESOURCE = "retrieval_cases.valhalla-eval"


@dataclass(frozen=True)
class RetrievalEvalCase:
    id: str
    query: str
    families: list[str]


def load_retrieval_cases() -> list[RetrievalEvalCase]:
    raw = resources.files(__package__).joinpath(CASE_RESOURCE).read_text(encoding="utf-8")
    data = json.loads(raw)
    return [
        RetrievalEvalCase(
            id=str(item["id"]),
            query=str(item["query"]),
            families=[str(family) for family in item["families"]],
        )
        for item in data
    ]


def classify_retrieval_source(
    *,
    display_name: str,
    path: str,
    text: str,
    families: list[str],
) -> str:
    haystack = f"{display_name} {path} {text}".lower()
    if any(family.lower() in haystack for family in families):
        return "relevant"
    if any(part.lower() in haystack for family in families for part in family.split("/")):
        return "partially_relevant"
    return "noise"


def classify_results(
    results: list[SearchResult],
    families: list[str],
) -> list[dict[str, Any]]:
    return [
        {
            "rank": index,
            "display_name": result.display_name,
            "path": result.path,
            "start_line": result.start_line,
            "end_line": result.end_line,
            "method": result.method,
            "score": result.score,
            "classification": classify_retrieval_source(
                display_name=result.display_name,
                path=result.path,
                text=result.text,
                families=families,
            ),
        }
        for index, result in enumerate(results, start=1)
    ]


def classification_counts(results: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "relevant": sum(result["classification"] == "relevant" for result in results),
        "partially_relevant": sum(
            result["classification"] == "partially_relevant" for result in results
        ),
        "noise": sum(result["classification"] == "noise" for result in results),
    }


async def evaluate_retrieval(
    service: KnowledgeService,
    collection_ref: str,
    *,
    raw_top_k: int,
    final_top_k: int,
    final_context_chars: int,
    final_max_chunks_per_source: int | None,
    modes: list[str] | None = None,
) -> list[dict[str, Any]]:
    selected_modes = modes or ["lexical", "vector", "hybrid"]
    collection = service.get_collection(collection_ref)
    report = []
    for case in load_retrieval_cases():
        stages = {}
        raw_results: dict[str, list[SearchResult]] = {}
        for mode in selected_modes:
            results = await service.search(collection_ref, case.query, top_k=raw_top_k, mode=mode)
            raw_results[mode] = results
            classified = classify_results(results, case.families)
            stages[mode] = {
                "results": classified,
                "counts": classification_counts(classified),
            }
        if "hybrid" in raw_results:
            final_results = _final_context_results(
                collection=collection,
                results=raw_results["hybrid"],
                families=case.families,
                query=case.query,
                raw_top_k=raw_top_k,
                final_top_k=final_top_k,
                final_context_chars=final_context_chars,
                final_max_chunks_per_source=final_max_chunks_per_source,
            )
            stages["final_context"] = final_results
        report.append(
            {
                "id": case.id,
                "query": case.query,
                "expected_families": case.families,
                "stages": stages,
            }
        )
    return report


def _final_context_results(
    *,
    collection: Collection,
    results: list[SearchResult],
    families: list[str],
    query: str,
    raw_top_k: int,
    final_top_k: int,
    final_context_chars: int,
    final_max_chunks_per_source: int | None,
) -> dict[str, Any]:
    builder = KnowledgeContextBuilder(
        max_chars=final_context_chars,
        max_evidence=final_top_k,
        max_chunks_per_source=final_max_chunks_per_source,
        query=query,
    )
    context = builder.build(
        collections=[collection],
        mode="hybrid",
        results=results,
        retrieval_latency_ms=0,
        allow_knowledge_cloud=False,
    )
    by_chunk = {result.chunk_id: result for result in results}
    selected = [
        by_chunk[citation.chunk_id]
        for citation in context.info.citations
        if citation.chunk_id in by_chunk
    ]
    classified = classify_results(selected, families)
    return {
        "candidate_count": len(results),
        "candidate_top_k": raw_top_k,
        "context_chars": context.info.context_chars,
        "evidence_selected": context.info.evidence_selected,
        "results": classified,
        "counts": classification_counts(classified),
    }
