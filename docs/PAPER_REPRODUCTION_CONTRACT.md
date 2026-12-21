# Submitted-paper reproduction contract

This release is bound to the final version of the paper, accepted at the KDD
2027 Datasets and Benchmarks Track. Its SHA-256, byte size, and page count
are stored in one place, `reference/paper_contract/manifest.json`.

The reference values are those of the submitted run; the final version of
the paper reports the same values. A completed Full run must reproduce the
released result inventory below; changing a reference value is not an
accepted way to make verification pass.

The PDF is not redistributed with the release. Instead, the release contains
a machine-readable extraction of its result, asset, and claim contract plus
the PDF identity in the manifest. Supplying a local copy of the final version
performs a direct identity check:

```bash
slmr-bench paper-contract --paper-pdf /path/to/paper.pdf
```

Without `--paper-pdf`, the command still verifies the bundled extraction,
conceptual-figure sources, result inventory, and publication-asset inventory.
With the option, it additionally proves that the comparison contract belongs
to the exact final PDF rather than a similarly named file. The identity is
that of the authors' final version as submitted for publication; a copy
served by the publisher can differ from it in bytes, and the identity check
then reports a mismatch.

| Result set | Required rows | Full-run source |
|---|---:|---|
| RQ1 distortion | 7,666 | family and population aggregation |
| RQ2 decisions | 5,920 | decisions selected from the observed evaluation labels, and aggregation |
| RQ3 stability | 4,080 | split- and mask-stability analysis |
| RQ4 corrections and intervals | 4,000 | correction and interval evaluation |
| End-to-end extensions | 12,001 | registered validation-only extensions |

The comparison key is `result_id`. The gate requires the same result-ID set,
column schema, null and finite-value structure, support status, analysis tier,
primary/secondary designation, eligibility, and decision labels. Numeric
effects, intervals, test statistics, corrected q-values, and diagnostics must
agree under `configs/reproduction_tolerances.json` and the registered
model-reduction warning boundary. Strict numeric identity is reported
separately. A finite numeric-only difference above strict identity but no
greater than `1e-4` is recorded as a warning; a larger difference fails.
Missing or additional results, changed schema or null/non-finite structure,
non-exact integer counts, or changed status, eligibility, support, or decision
labels always fail and can never be downgraded to a numerical warning.

`reference/result_semantic_registry.parquet` contains only the public semantic
role needed to distinguish RQ2 primary and sensitivity results that otherwise
have the same visible family key. It supplies no effect, interval, test
statistic, status, or decision and therefore cannot substitute for a
calculation.

## Raw-to-paper path

| Step | Required operation | Main verification |
|---|---|---|
| Preflight | resolve 22 tasks, 177 task-split cells, and nine models | Full matrix has 1,593 model cells |
| Acquisition | obtain all external sources | exact filename, byte size, and SHA-256 |
| Preparation | parse raw provider payloads and create stable rows | schema, label, row identity, and declared exclusions |
| Partitioning | assign train, validation, and evaluation partitions | split identity and leakage checks |
| Prediction | fit on train and predict validation and evaluation | checkpoint contract, row coverage, score validity |
| Observation | compute policies, propensities, and masks | public seeds and exact mask identity |
| Decisions | choose the deployment threshold on validation and score evaluation | the deployment threshold is selected without evaluation labels |
| Corrections | compute all registered corrections and intervals | method identity, validity, and coverage |
| Aggregation | aggregate task-split to family and population | declared equal-weighting and eligibility |
| Projection | build the five submitted result sets | semantic result-ID comparison |
| Publication tables | write the publication tables, figure sources, and claim registry | figure sources and headline values are connected to the recorded result tables |

The Full profile runs this path and invokes the submitted-paper gate
automatically. It does not regenerate the paper tables and figures: Quick
checks the 18 table hashes, the headline-audit hash, the hash of the
generating script, and the two conceptual-source hashes on the bundled
reference; the five data-driven figures are checked for a valid PDF
structure, and their hashes are recorded for information. The gate can also
be rerun without recomputing earlier stages:

```bash
slmr-bench verify-paper --run-root /path/to/completed-full-run
```

Here `--run-root` is the folder that contains `setup/run`. For a run made with
`validate-track --track full` that is the `full` folder inside the track root,
for example `runs/official-full/full`.

The authoritative output is
`<run-root>/setup/run/verification/paper_reproduction.json`. A releasable
result has
`paper_reproduction_status: PASS` and zero missing, extra, exact, null, and
blocking out-of-tolerance numeric mismatches for every result set. Any allowed
finite model-reduction warning is retained in the Stage 14 report and means
the run is not bitwise numerically identical. Stage 6 prediction warnings
never waive an exact-field, structural, decision-label, or blocking Stage 14
submitted-result mismatch.

## Scope of the four profiles

- **Quick** checks the bundled reference archive and regenerates 18 tables
  (the 11 that the paper prints and seven further result tables), one
  headline audit, and five data-driven figures (three printed). It also
  verifies the source hashes for the two conceptual figures. It does not
  establish raw-to-paper reproducibility.
- **Representative raw** verifies three source-to-partition paths covering
  repeated-stratified, group-preserving, and chronological splitting.
- **Semi-full** runs one split for each of the 22 tasks through all nine model
  adapters and registered downstream components. It is a coverage and
  integration check, not a substitute for the submitted Full result set.
- **Full** runs all 177 task-split cells and is the only profile that can pass
  the submitted-paper reproduction gate.

New datasets, policies, costs, metrics, or models must use new public IDs and a
separate extension result namespace. Extensions cannot silently replace a
submitted result or change the reference contract.
