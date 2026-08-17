# Reference Consumer

This is a small external consumer application. Copy this directory outside the Einheri
repository and run it against a normal Einheri server.

```bash
EINHERI_BASE_URL=http://127.0.0.1:8090 python consumer.py
```

It performs a health check, lists models, sends a concise bounded chat request, and streams
a second bounded response over HTTP.
