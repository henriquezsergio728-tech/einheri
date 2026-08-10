from __future__ import annotations

from valhalla_ai.evaluation.retrieval import (
    CASE_RESOURCE,
    classification_counts,
    classify_retrieval_source,
    load_retrieval_cases,
)
from valhalla_ai.knowledge.sources import SUPPORTED_SUFFIXES


def test_retrieval_eval_cases_load_from_unindexed_resource():
    cases = load_retrieval_cases()

    assert [case.id for case in cases] == ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6"]
    assert all(case.query for case in cases)
    assert all(case.families for case in cases)
    assert "." + CASE_RESOURCE.rsplit(".", maxsplit=1)[-1] not in SUPPORTED_SUFFIXES


def test_retrieval_eval_classifies_expected_families_without_content_output():
    phrase = "workspace storage records interrupted index runs"

    assert (
        classify_retrieval_source(
            display_name="workspace.py",
            path="/repo/storage/workspace.py",
            text=phrase,
            families=["storage/workspace.py"],
        )
        == "relevant"
    )
    assert (
        classify_retrieval_source(
            display_name="workspace_notes.md",
            path="/repo/docs/workspace_notes.md",
            text=phrase,
            families=["storage/workspace.py"],
        )
        == "partially_relevant"
    )
    assert (
        classify_retrieval_source(
            display_name="budget.py",
            path="/repo/budget.py",
            text="cloud reservation",
            families=["storage/workspace.py"],
        )
        == "noise"
    )


def test_retrieval_eval_counts_are_stable():
    counts = classification_counts(
        [
            {"classification": "relevant"},
            {"classification": "partially_relevant"},
            {"classification": "partially_relevant"},
            {"classification": "noise"},
        ]
    )

    assert counts == {"relevant": 1, "partially_relevant": 2, "noise": 1}
