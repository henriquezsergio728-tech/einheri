from __future__ import annotations

import json
import os

import httpx


def main() -> int:
    base_url = os.environ.get("EINHERI_BASE_URL", "http://127.0.0.1:8090").rstrip("/")
    endpoint = f"{base_url}/v1/chat/completions"
    payload = {
        "model": "local-fast",
        "messages": [{"role": "user", "content": "Say hello from the compatibility API."}],
        "max_tokens": 120,
    }
    with httpx.Client(timeout=60.0) as client:
        response = client.post(endpoint, json=payload)
        response.raise_for_status()
        data = response.json()
        print(data["choices"][0]["message"]["content"])

        stream_payload = dict(payload)
        stream_payload["stream"] = True
        stream_payload["messages"] = [{"role": "user", "content": "Give two short streaming tips."}]
        with client.stream("POST", endpoint, json=stream_payload) as stream:
            stream.raise_for_status()
            for line in stream.iter_lines():
                if not line.startswith("data: "):
                    continue
                body = line.removeprefix("data: ")
                if body == "[DONE]":
                    print()
                    break
                chunk = json.loads(body)
                delta = chunk["choices"][0].get("delta", {})
                print(delta.get("content", ""), end="", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
