# Phase 6 Baseline

This repository began Phase 6A.1 from the pre-identity-rename checkpoint.

Empirical raw extracted baseline:

- `pytest -q`: 204 passed, 8 failed
- The 8 failures were all in `tests/unit/test_global_cli.py`
- Those failures relied on the former Valhalla repository-root `/home/val` launcher
- `ruff check .`: passed
- `ruff format --check .`: passed
- `uv run ein` did not exist yet, as expected before the identity rename

Expected pre-rename facts at that checkpoint:

- Active source namespace was still `valhalla_ai`
- Active product environment variables were still `VALHALLA_AI_*`
- The old `val`, `val ai`, and `val-ai` launch surfaces still belonged to Valhalla and were not to be recreated in Einheri
