# Valhalla Consumer Contract

Valhalla is a sibling project and should consume Einheri like any other external
application. This document is a contract proposal only. It does not require or perform any
Valhalla implementation.

Preferred integration boundaries:

- Native HTTP API at `http://127.0.0.1:8090`
- OpenAI-compatible chat completions subset at `http://127.0.0.1:8090/v1`
- Python SDK as an HTTP client
- MCP where Valhalla needs governed tool exchange

Avoid:

- importing from `~/einheri/src`
- relying on Einheri internal modules
- filesystem coupling between sibling repositories
- Valhalla-specific behavior inside Einheri

Valhalla should select a normal client surface, register any desired workspace explicitly,
and let Einheri host policy determine authority.
