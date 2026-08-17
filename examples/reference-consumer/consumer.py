from __future__ import annotations

import json
import os

import httpx


def main() -> int:
    base_url = os.environ.get("EINHERI_BASE_URL", "http://127.0.0.1:8090").rstrip("/")
    with httpx.Client(base_url=base_url, timeout=60.0) as client:
        print("health:", client.get("/health").json())
        print("models:", client.get("/v1/models").json())
        chat = client.post(
            "/v1/chat",
            json={
                "force_model": "local-fast",
                "max_tokens": 256,
                "messages": [
                    {
                        "role": "user",
                        "content": "Explain Einheri as infrastructure in two concise sentences.",
                    }
                ],
            },
        )
        chat.raise_for_status()
        print("chat:", chat.json()["content"])

        with client.stream(
            "POST",
            "/v1/chat/stream",
            json={
                "force_model": "local-fast",
                "max_tokens": 160,
                "messages": [{"role": "user", "content": "Give two concise setup tips."}],
            },
        ) as stream:
            stream.raise_for_status()
            print("stream:", end=" ", flush=True)
            for line in stream.iter_lines():
                if not line.startswith("data: "):
                    continue
                event = json.loads(line.removeprefix("data: "))
                if event.get("event") == "response.delta":
                    print(event.get("delta", ""), end="", flush=True)
            print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
