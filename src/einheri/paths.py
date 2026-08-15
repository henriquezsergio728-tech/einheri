from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EinheriPaths:
    config_dir: Path
    data_dir: Path
    cache_dir: Path

    @property
    def config_file(self) -> Path:
        return self.config_dir / "config.yaml"

    @property
    def database_file(self) -> Path:
        return self.data_dir / "einheri.db"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> EinheriPaths:
        values = env if env is not None else os.environ
        home = Path(values.get("HOME", "~")).expanduser()
        return cls(
            config_dir=_xdg_dir(values, "XDG_CONFIG_HOME", home / ".config") / "einheri",
            data_dir=_xdg_dir(values, "XDG_DATA_HOME", home / ".local" / "share") / "einheri",
            cache_dir=_xdg_dir(values, "XDG_CACHE_HOME", home / ".cache") / "einheri",
        )


def _xdg_dir(values: Mapping[str, str], key: str, fallback: Path) -> Path:
    configured = values.get(key)
    if configured:
        return Path(configured).expanduser()
    return fallback


def default_paths(env: Mapping[str, str] | None = None) -> EinheriPaths:
    return EinheriPaths.from_env(env)
