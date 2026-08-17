# Backup And Restore

Einheri backups include the SQLite application database and backup metadata. They do not
include environment variables, API keys, JWT signing material, external secret files, raw
Ollama models, or arbitrary workspace source files.

Create a backup:

```bash
ein backup create
```

Inspect:

```bash
ein backup inspect ~/.local/share/einheri/backups/einheri-backup-*.zip
```

Restore requires explicit confirmation:

```bash
ein backup restore backup.zip --yes
```

Restore validates format, checksum, and schema compatibility, then atomically replaces the
configured database where the platform allows. Stop `ein serve` before restore; Phase 6E
does not restore under an actively writing service.
