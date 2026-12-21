# Versioning and preservation

The artifact follows semantic versioning:

- patch releases fix implementation, diagnostics, documentation, or
  packaging without changing the scientific contract;
- minor releases may improve a public workflow while preserving the paper's
  scientific contract;
- major releases change the benchmark scientific contract.

Every source archive is identified by its SHA-256 checksum. A run report
records the release edition, environment, selected devices, input identities,
stage outputs, and review-bundle checksum. The package manifest is verified
when a run is continued. Results from different package manifests must not be
silently combined.

Continuation is fail-closed: reused stages must be strict PASS, package and
scientific-contract inventories must match, and every declared reused output
must retain its recorded SHA-256. Recomputed downstream stages remain subject
to the same intermediate and final paper-result gates as a new run.
