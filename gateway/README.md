Valhalla AI LiteLLM Gateway

This gateway is cloud-only. Local Ollama traffic bypasses LiteLLM and continues to use the direct Ollama provider.

Required gateway environment:

- `OPENAI_API_KEY`
- `VALHALLA_AI_OPENAI_FAST_MODEL`
- `VALHALLA_AI_OPENAI_EXPERT_MODEL`
- `LITELLM_MASTER_KEY`

Run natively:

```bash
cd services/ai
uv add 'litellm[proxy]'
services/ai/gateway/run-gateway.sh
```

The checked-in template uses LiteLLM `model_list` aliases (`cloud-fast`, `cloud-expert`) and `os.environ/NAME` values for secrets and physical OpenAI model IDs, matching LiteLLM proxy config behavior. The rendered `litellm.config.yaml` is generated locally and ignored by git.
