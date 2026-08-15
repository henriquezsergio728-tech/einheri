from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def ein_command() -> list[str]:
    if executable := shutil.which("ein"):
        return [executable]
    return [sys.executable, "-m", "einheri.cli.main"]


def cli_env(tmp_path: Path, *, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["HOME"] = str(tmp_path)
    env["EINHERI_DATABASE_PATH"] = str(tmp_path / "einheri.db")
    env.update(extra or {})
    return env


def run_ein(
    tmp_path: Path,
    *args: str,
    cwd: Path | None = None,
    extra_env: dict[str, str] | None = None,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [*ein_command(), *args],
        cwd=cwd or tmp_path,
        env=cli_env(tmp_path, extra=extra_env),
        check=check,
        text=True,
        capture_output=True,
    )


def test_ein_console_script_help_reports_standalone_product(tmp_path: Path):
    result = run_ein(tmp_path, "--help", check=True)

    assert "Einheri local-first CLI" in result.stdout
    assert "val ai" not in result.stdout


def test_ein_has_no_legacy_launcher_install_surface(tmp_path: Path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    unrelated = bin_dir / "ein"
    unrelated.write_text("#!/usr/bin/env bash\necho unrelated\n", encoding="utf-8")

    result = run_ein(tmp_path, "cli", "install", extra_env={"PATH": str(bin_dir)})

    assert result.returncode != 0
    assert "No such command" in result.stderr
    assert unrelated.read_text(encoding="utf-8").endswith("echo unrelated\n")


def test_ein_preserves_arguments_in_typer_errors(tmp_path: Path):
    result = run_ein(tmp_path, "ask", "hello spaced", "semi;colon")

    assert result.returncode != 0
    assert "semi;colon" in result.stderr


def test_ein_uses_caller_cwd_without_repository_launcher(tmp_path: Path):
    caller = tmp_path / "caller cwd"
    caller.mkdir()

    result = run_ein(tmp_path, "inspect", "workspace", "--json", cwd=caller, check=True)

    assert '"workspace": null' in result.stdout
    assert str(caller) in result.stdout


def test_ein_honors_existing_invoke_cwd(tmp_path: Path):
    caller = tmp_path / "caller"
    invoked = tmp_path / "invoked"
    caller.mkdir()
    invoked.mkdir()

    result = run_ein(
        tmp_path,
        "inspect",
        "workspace",
        "--json",
        cwd=caller,
        extra_env={"EINHERI_INVOKE_CWD": str(invoked)},
        check=True,
    )

    assert '"workspace": null' in result.stdout
    assert str(invoked) in result.stdout
    assert str(caller) not in result.stdout


def test_ein_preserves_exit_status_for_missing_command(tmp_path: Path):
    result = run_ein(tmp_path, "missing-command")

    assert result.returncode == 2
    assert "No such command" in result.stderr


def test_ein_missing_config_path_falls_back_cleanly(tmp_path: Path):
    missing = tmp_path / "missing.yaml"

    result = run_ein(
        tmp_path,
        "perf",
        "status",
        "--json",
        extra_env={"EINHERI_CONFIG": str(missing)},
    )

    assert result.returncode == 0
    assert '"local-fast": "qwen3:4b-instruct"' in result.stdout


def test_ein_perf_status_reports_installation_state(tmp_path: Path):
    result = run_ein(tmp_path, "perf", "status", "--json", check=True)

    assert '"stores_prompt_or_response": false' in result.stdout
    assert '"default_attempted": false' in result.stdout
