from __future__ import annotations

from typer.testing import CliRunner

from einheri.cli import main as cli_main
from einheri.config import Settings


def test_root_version_reports_package_identity():
    result = CliRunner().invoke(cli_main.app, ["--version"])

    assert result.exit_code == 0
    assert result.output.strip().startswith("einheri ")


def test_serve_rejects_non_loopback_bind(monkeypatch, tmp_path):
    settings = Settings(storage={"database_path": tmp_path / "einheri.db"})
    monkeypatch.setattr(cli_main, "load_settings", lambda: settings)

    result = CliRunner().invoke(cli_main.app, ["serve", "--host", "0.0.0.0"])

    assert result.exit_code == 2
    assert "refusing non-loopback" in result.output


def test_serve_preflights_and_reports_runtime_metadata(monkeypatch, tmp_path):
    settings = Settings(storage={"database_path": tmp_path / "einheri.db"})
    calls = []

    class Uvicorn:
        @staticmethod
        def run(*args, **kwargs):
            calls.append((args, kwargs))

    monkeypatch.setattr(cli_main, "load_settings", lambda: settings)
    monkeypatch.setattr(cli_main, "_preflight_bind", lambda _host, _port: None)
    monkeypatch.setitem(__import__("sys").modules, "uvicorn", Uvicorn)

    env = {
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
    }
    result = CliRunner().invoke(cli_main.app, ["serve", "--port", "8123"], env=env)

    assert result.exit_code == 0
    assert "service: einheri" in result.output
    assert "bind: http://127.0.0.1:8123" in result.output
    assert str(settings.storage.database_path) in result.output
    assert calls[0][0] == ("einheri.main:create_app",)
    assert calls[0][1]["factory"] is True
    assert calls[0][1]["host"] == "127.0.0.1"
    assert calls[0][1]["port"] == 8123


def test_serve_reports_config_errors_without_traceback(monkeypatch):
    monkeypatch.setattr(cli_main, "load_settings", lambda: (_ for _ in ()).throw(ValueError("bad")))

    result = CliRunner().invoke(cli_main.app, ["serve"])

    assert result.exit_code == 2
    assert "config error: bad" in result.output
    assert "Traceback" not in result.output
