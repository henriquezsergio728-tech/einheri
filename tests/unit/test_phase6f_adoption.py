from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_documentation_index_targets_exist():
    required = [
        "docs/getting-started/quickstart.md",
        "docs/getting-started/installation.md",
        "docs/getting-started/concepts.md",
        "docs/getting-started/troubleshooting.md",
        "docs/integrations/native-api.md",
        "docs/integrations/openai-compatible.md",
        "docs/integrations/python-sdk.md",
        "docs/integrations/mcp.md",
        "docs/integrations/valhalla.md",
        "docs/security/security-model.md",
        "docs/release/beta-readiness.md",
        "docs/release/external-consumer-acceptance.md",
    ]
    for relative in required:
        assert (ROOT / relative).is_file(), relative


def test_local_markdown_links_resolve():
    missing = []
    markdown_files = [
        *ROOT.glob("*.md"),
        *ROOT.glob("docs/**/*.md"),
        *ROOT.glob("examples/**/*.md"),
        *ROOT.glob(".github/**/*.md"),
    ]
    for path in sorted(markdown_files):
        text = path.read_text(encoding="utf-8")
        for target in re.findall(r"\[[^\]]+\]\(([^)]+)\)", text):
            if _is_external_or_anchor(target):
                continue
            clean = target.split("#", 1)[0]
            if not clean:
                continue
            destination = (path.parent / clean).resolve()
            try:
                destination.relative_to(ROOT)
            except ValueError:
                missing.append((path.relative_to(ROOT).as_posix(), target))
                continue
            if not destination.exists():
                missing.append((path.relative_to(ROOT).as_posix(), target))
    assert missing == []


def test_python_examples_compile_and_avoid_server_internals():
    forbidden_prefixes = (
        "einheri.api",
        "einheri.cli",
        "einheri.config",
        "einheri.main",
        "einheri.orchestration",
        "einheri.providers",
        "einheri.storage",
        "einheri.tools",
    )
    for path in sorted(ROOT.glob("examples/**/*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                assert not name.startswith(forbidden_prefixes), (path, name)


def test_reference_consumer_uses_bounded_adoption_demo_prompts():
    tree = ast.parse((ROOT / "examples/reference-consumer/consumer.py").read_text(encoding="utf-8"))
    constants = [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant)]

    assert 256 in constants
    assert "Explain Einheri as infrastructure in two concise sentences." in constants
    assert "Explain Einheri as infrastructure." not in constants


def test_mcp_example_uses_default_anyio_backend():
    tree = ast.parse((ROOT / "examples/mcp-tool/server.py").read_text(encoding="utf-8"))
    anyio_run_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "run"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "anyio"
    ]

    assert len(anyio_run_calls) == 1
    assert all(keyword.arg != "backend" for keyword in anyio_run_calls[0].keywords)


def test_active_identity_residue_absent_from_runtime_and_examples():
    needles = [
        "VALHALLA" + "_HOME",
        "VALHALLA" + "_AI_",
        "~/" + "Valhalla",
        "/home/serge728/" + "Valhalla",
        "services/" + "ai",
    ]
    paths = [
        *ROOT.glob("src/**/*.py"),
        *ROOT.glob("tests/**/*.py"),
        *ROOT.glob("scripts/**/*"),
        *ROOT.glob("examples/**/*"),
        ROOT / "pyproject.toml",
        ROOT / "README.md",
        ROOT / ".env.example",
        ROOT / "Dockerfile",
        *ROOT.glob(".github/**/*"),
    ]
    hits = []
    for path in paths:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for needle in needles:
            if needle in text:
                hits.append((path.relative_to(ROOT).as_posix(), needle))
    assert hits == []


def _is_external_or_anchor(target: str) -> bool:
    return (
        target.startswith("#")
        or target.startswith("http://")
        or target.startswith("https://")
        or target.startswith("mailto:")
    )
