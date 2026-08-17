# Migrations

Einheri stores explicit SQLite schema state in `einheri_metadata` and
`einheri_schema_migrations`.

The current schema version is `1`. Migrations are deterministic, ordered by integer
version, and recorded only after the migration body succeeds. Re-running startup or
`ein migrate apply` is idempotent.

Older binaries refuse databases whose recorded schema version is newer than the binary's
supported version with `DATABASE_SCHEMA_TOO_NEW`. There is no destructive fallback.

Rollback is backup-based in Phase 6E. Migration records include a rollback class; current
schema creation is `BACKUP_REQUIRED`.
