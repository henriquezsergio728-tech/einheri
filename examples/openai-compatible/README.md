# OpenAI-Compatible Example

This example uses raw HTTP so it does not add an application dependency on the external
OpenAI Python SDK.

Einheri implements a chat completions subset, not the full OpenAI API.

Run against a local Einheri server:

```bash
EINHERI_BASE_URL=http://127.0.0.1:8090 python raw_http.py
```
