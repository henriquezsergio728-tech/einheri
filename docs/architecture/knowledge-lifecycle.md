# Knowledge Lifecycle

Einheri knowledge is local, filesystem-scoped, and SQLite-backed.

## Freshness

Knowledge freshness is deterministic and provider-free. Einheri discovers the same allowed
source set used for indexing, compares canonical source URIs and content hashes against
the SQLite index, and classifies the collection as:

- `FRESH`: indexed source hashes match the current filesystem.
- `STALE`: files were added, modified, or deleted.
- `UNINDEXED`: no indexed filesystem source root is recorded.
- `ERROR`: the source root cannot be scanned safely or completely.

Freshness checks do not call Ollama and do not require embedding models.

## Refresh

`ein knowledge refresh <collection> [path]` uses the existing incremental indexer. Modified
and added files are embedded and stored, deleted files are removed from retrieval, and
unchanged files are left alone. A failed refresh does not mark stale knowledge fresh.

Workspace refresh remains available through:

```bash
ein index
```

## Grounded Ask

Grounded workspace ask does not hidden-refresh stale knowledge. If the resolved workspace
collection is stale, `ein ask` returns a structured `KNOWLEDGE_STALE` error with an explicit
refresh action. API orchestration likewise refuses stale real filesystem collections before
retrieval.

## Boundaries

Knowledge indexing respects existing source restrictions: unrestricted roots are refused,
ignored/generated paths are skipped, secret-like files are excluded, binary files are
skipped, and normal telemetry does not store source text.
