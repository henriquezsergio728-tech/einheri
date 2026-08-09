from __future__ import annotations

from pathlib import Path


def test_pull_models_script_uses_instruct_lightweight_model():
    script = Path("scripts/pull-models.sh").read_text(encoding="utf-8")
    light_model_defaults = [line for line in script.splitlines() if line.startswith("LIGHT_MODEL=")]
    assert light_model_defaults == ['LIGHT_MODEL="${VALHALLA_AI_LIGHT_MODEL:-qwen3:4b-instruct}"']
    assert 'LIGHT_MODEL="${VALHALLA_AI_LIGHT_MODEL:-qwen3:4b}"' not in script
    assert 'ollama pull "${LIGHT_MODEL}"' in script
    assert 'GENERAL_MODEL="${VALHALLA_AI_GENERAL_MODEL:-qwen3:8b}"' in script
    assert 'EMBED_MODEL="${VALHALLA_AI_EMBED_MODEL:-qwen3-embedding:0.6b}"' in script
    assert 'ollama pull "${EMBED_MODEL}"' in script
