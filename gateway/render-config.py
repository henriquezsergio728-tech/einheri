from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / "litellm.config.yaml.template"
OUTPUT = ROOT / "litellm.config.yaml"


def main() -> None:
    OUTPUT.write_text(TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"rendered {OUTPUT}")


if __name__ == "__main__":
    main()
