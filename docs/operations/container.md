# Container

The OCI image definition installs the built Einheri wheel into a slim Python runtime and
runs as a non-root user. It does not bundle Ollama or model weights.

The container command keeps the native API bound to `127.0.0.1` inside the container. For
local-only Linux operation, prefer host networking when that boundary is desired:

```bash
podman run --rm --network host -v einheri-data:/data einheri:local
```

If using port publishing, publish only to host loopback:

```bash
podman run --rm -p 127.0.0.1:8090:8090 -v einheri-data:/data einheri:local
```

Containerized Einheri reaches Ollama through the configured `EINHERI_OLLAMA_URL`; Ollama
remains an external local provider.
