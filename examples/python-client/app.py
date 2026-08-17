from __future__ import annotations

import os

from einheri import EinheriAPIError, EinheriClient, EinheriConnectionError


def main() -> int:
    base_url = os.environ.get("EINHERI_BASE_URL", "http://127.0.0.1:8090")
    try:
        with EinheriClient(base_url) as client:
            print("health:", client.health())
            print("ready:", client.ready().get("status"))
            print("models:", [model["alias"] for model in client.models()["models"]])
            response = client.chat(
                "Explain why host policy matters in one sentence.",
                model="local-fast",
                max_tokens=120,
            )
            print("chat:", response["content"])
            print("stream:", end=" ", flush=True)
            for event in client.chat_stream(
                "Give two short integration tips.",
                model="local-fast",
                max_tokens=120,
            ):
                if event.get("event") == "response.delta":
                    print(event.get("delta", ""), end="", flush=True)
            print()
    except EinheriConnectionError as exc:
        print(f"Einheri is unreachable at {base_url}: {exc}")
        return 2
    except EinheriAPIError as exc:
        print(f"Einheri API error {exc.status_code} {exc.code}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
