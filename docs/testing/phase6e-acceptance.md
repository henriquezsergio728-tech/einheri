# Phase 6E Acceptance

Phase 6E validates that Einheri can be built, installed, migrated, backed up, restored, and
released as a local software product without source-checkout assumptions.

Required evidence:

- baseline test/static gates
- wheel and sdist build
- fresh wheel install from `/tmp`
- version agreement across package, CLI, app, health, and wheel metadata
- schema version and migration safety tests
- backup/restore integrity tests
- systemd unit source-path audit
- container definition audit and live run when a container runtime is available
- checksums, CycloneDX SBOM, and release manifest
- artifact residue scan for secrets and sibling project paths
