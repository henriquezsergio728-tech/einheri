from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
ROOT_VAL = REPO_ROOT / "val"


def cli_env(tmp_path: Path, bin_dir: Path, *, path_prefix: bool = True) -> dict[str, str]:
    env = os.environ.copy()
    path = env.get("PATH", "")
    env["HOME"] = str(tmp_path)
    env["VALHALLA_CLI_BIN_DIR"] = str(bin_dir)
    env["PATH"] = f"{bin_dir}{os.pathsep}{path}" if path_prefix else path
    return env


def run_val(
    tmp_path: Path,
    bin_dir: Path,
    *args: str,
    path_prefix: bool = True,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(ROOT_VAL), *args],
        cwd=tmp_path,
        env=cli_env(tmp_path, bin_dir, path_prefix=path_prefix),
        check=check,
        text=True,
        capture_output=True,
    )


def test_cli_install_creates_idempotent_thin_launcher(tmp_path: Path):
    bin_dir = tmp_path / "bin"

    first = run_val(tmp_path, bin_dir, "cli", "install", check=True)
    second = run_val(tmp_path, bin_dir, "cli", "install", check=True)

    launcher = bin_dir / "val"
    content = launcher.read_text(encoding="utf-8")
    assert "Valhalla CLI installed:" in first.stdout
    assert "Valhalla CLI installed:" in second.stdout
    assert launcher.exists()
    assert launcher.stat().st_mode & stat.S_IXUSR
    assert "Valhalla global CLI launcher" in content
    assert f"DEFAULT_VALHALLA_HOME={REPO_ROOT}" in content
    assert 'exec "$VALHALLA_HOME/val" "$@"' in content
    assert "api_get()" not in content


def test_cli_install_reports_missing_path_without_shell_mutation(tmp_path: Path):
    bin_dir = tmp_path / "bin"

    result = run_val(tmp_path, bin_dir, "cli", "install", path_prefix=False, check=True)

    assert "PATH setup required:" in result.stdout
    assert 'export PATH="$HOME/.local/bin:$PATH"' in result.stdout


def test_cli_install_refuses_unrelated_file(tmp_path: Path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    launcher = bin_dir / "val"
    launcher.write_text("#!/usr/bin/env bash\necho unrelated\n", encoding="utf-8")

    result = run_val(tmp_path, bin_dir, "cli", "install")

    assert result.returncode == 1
    assert "Refusing to overwrite non-Valhalla file" in result.stderr
    assert launcher.read_text(encoding="utf-8").endswith("echo unrelated\n")


def test_cli_uninstall_removes_only_valhalla_launcher_and_is_idempotent(tmp_path: Path):
    bin_dir = tmp_path / "bin"

    run_val(tmp_path, bin_dir, "cli", "install", check=True)
    launcher = bin_dir / "val"
    removed = run_val(tmp_path, bin_dir, "cli", "uninstall", check=True)
    repeated = run_val(tmp_path, bin_dir, "cli", "uninstall", check=True)

    assert "Valhalla CLI launcher removed:" in removed.stdout
    assert not launcher.exists()
    assert "not installed" in repeated.stdout

    bin_dir.mkdir(exist_ok=True)
    launcher.write_text("not valhalla\n", encoding="utf-8")
    refused = run_val(tmp_path, bin_dir, "cli", "uninstall")
    assert refused.returncode == 1
    assert "Refusing to remove non-Valhalla file" in refused.stderr
    assert launcher.exists()


def test_launcher_preserves_arguments_exit_status_and_caller_cwd(tmp_path: Path):
    bin_dir = tmp_path / "bin"
    fake_home = tmp_path / "Fake Valhalla"
    caller = tmp_path / "caller cwd"
    fake_home.mkdir()
    caller.mkdir()
    (fake_home / "val").write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "printf 'cwd=%s\\n' \"$PWD\"",
                "printf 'invoke=%s\\n' \"${VALHALLA_AI_INVOKE_CWD:-}\"",
                'for arg in "$@"; do printf \'arg=<%s>\\n\' "$arg"; done',
                "exit 42",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (fake_home / "val").chmod(0o755)
    run_val(tmp_path, bin_dir, "cli", "install", check=True)

    env = os.environ.copy()
    env["VALHALLA_HOME"] = str(fake_home)
    result = subprocess.run(
        [str(bin_dir / "val"), "ai", "ask", "hello spaced", "semi;colon"],
        cwd=caller,
        env=env,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 42
    assert f"cwd={caller}" in result.stdout
    assert f"invoke={caller}" in result.stdout
    assert "arg=<ai>" in result.stdout
    assert "arg=<ask>" in result.stdout
    assert "arg=<hello spaced>" in result.stdout
    assert "arg=<semi;colon>" in result.stdout


def test_launcher_does_not_overwrite_existing_invoke_cwd(tmp_path: Path):
    bin_dir = tmp_path / "bin"
    fake_home = tmp_path / "fake-home"
    caller = tmp_path / "caller"
    fake_home.mkdir()
    caller.mkdir()
    (fake_home / "val").write_text(
        "#!/usr/bin/env bash\nprintf 'invoke=%s\\n' \"$VALHALLA_AI_INVOKE_CWD\"\n",
        encoding="utf-8",
    )
    (fake_home / "val").chmod(0o755)
    run_val(tmp_path, bin_dir, "cli", "install", check=True)

    env = os.environ.copy()
    env["VALHALLA_HOME"] = str(fake_home)
    env["VALHALLA_AI_INVOKE_CWD"] = "/already/correct"
    result = subprocess.run(
        [str(bin_dir / "val"), "ai", "status"],
        cwd=caller,
        env=env,
        check=True,
        text=True,
        capture_output=True,
    )

    assert result.stdout == "invoke=/already/correct\n"


def test_launcher_missing_repo_fails_cleanly(tmp_path: Path):
    bin_dir = tmp_path / "bin"
    run_val(tmp_path, bin_dir, "cli", "install", check=True)

    env = os.environ.copy()
    env["VALHALLA_HOME"] = str(tmp_path / "missing")
    result = subprocess.run(
        [str(bin_dir / "val"), "--help"],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 127
    assert "Valhalla installation not found:" in result.stderr
    assert (
        "Reinstall the launcher from the new repository location or set VALHALLA_HOME."
        in result.stderr
    )


def test_cli_status_reports_installation_state(tmp_path: Path):
    bin_dir = tmp_path / "bin"
    run_val(tmp_path, bin_dir, "cli", "install", check=True)

    status_result = run_val(tmp_path, bin_dir, "cli", "status", check=True)

    assert "CLI" in status_result.stdout
    assert "global command     ready" in status_result.stdout
    assert f"launcher           {bin_dir / 'val'}" in status_result.stdout
    assert f"Valhalla home      {REPO_ROOT}" in status_result.stdout
    assert f"caller cwd         {tmp_path}" in status_result.stdout
