# Reproducibility modes

The accompanying manuscript is the publication-facing source for reported
values, claims, and conclusions. The artifact uses four verification scopes.

## Quick

Verifies the bundled aggregate publication tables by SHA-256, row count, and
column count, then regenerates the paper tables and figures. It is CPU-only
and requires neither raw data nor model checkpoints.

## Representative raw

Starts from three provider archives and verifies acquisition, parsing, class
counts, feature schema, row identity, and partition assignment. The selected
tasks cover repeated stratified, group-preserving, and chronological splits.

## Semi-full

Selects one split for every one of the 22 tasks. It is intended to exercise
every dataset family, all nine model adapters, policies, budgets, metrics,
costs, and corrections with a bounded runtime.
Both pinned foundation-model checkpoints are required and there is no
fallback: without them `validate-track` stops with `INPUT_REQUIRED` and
`reproduce` fails at the model stage.

## Full

Covers all 177 task-split cells and all nine registered models, followed by
the registered policies, metrics, corrections, intervals, extensions, and
family-level aggregation. It requires every source dataset and both external
foundation-model checkpoints.

The executable order is:

1. source acquisition and exact payload verification;
2. raw parsing, stable row IDs, leakage audit, and partitions;
3. train-only fitting plus validation and evaluation prediction;
4. policy scores, exact propensities, and observation draws;
5. validation-selected deployment thresholds, metrics, and decisions;
6. corrections, intervals, empirical coverage, registered sensitivities, and
   family-level aggregation;
7. publication-table and figure-source generation;
8. projection and semantic comparison of every submitted-paper result.

## Comparison contract

Reproduced outputs are joined by semantic keys rather than filesystem order.
Exact checks apply to:

- registry and schema identity;
- task, split, model, partition, and row identifiers;
- row counts, shapes, finite-value status, and eligibility;
- target labels and thresholded decision labels.

The final gate covers 7,666 RQ1, 5,920 RQ2, 4,080 RQ3, 4,000 RQ4, and 12,001
end-to-end rows. It joins by `result_id`, requires an identical result set and
schema, and compares every released field. Floating-point comparisons apply
only the tolerances documented in `NUMERICAL_REPRODUCIBILITY.md`.

Run the final gate on an already completed Full run with:

```bash
slmr-bench verify-paper --run-root /path/to/completed-full-run
```

Here `--run-root` is the folder that contains `setup/run`. For a run made with
`validate-track --track full` that is the `full` folder inside the track root,
for example `runs/official-full/full`.

See `PAPER_REPRODUCTION_CONTRACT.md` for the complete raw-to-paper mapping and
pass criteria.

F2 uses one global normalization order, `none` followed by `power`, for every
cell. There are no dataset- or cell-specific normalization settings.

The submitted run's model and mask seeds are materialized in
`reference/frozen_seed_registry.parquet`. This public registry is the complete
seed contract for registered cells; it has no dependency on an execution
history or machine path. The code looks a seed up by its key
(`src/slmr_bench/seeds.py`) and stops on a key that is not registered; it does
not evaluate a formula for a registered cell.

Every registered value follows one rule: the seed is the unsigned 32-bit
big-endian integer formed by the first four bytes of the SHA-256 digest of a
UTF-8 string.

- Model seed (1,593 rows): `SLMR-RUN-AUTH-01|<task_id>|<split_id>|<model_id>`.
- Mask seed, policy score from C1 (141,600 rows):
  `SLMR-RUN-AUTH-01|<task_id>|<split_id>|<policy_id>|<budget>|<mask_repeat>`.
- Mask seed, policy score from C5 (141,600 rows): the C1 string followed by
  `|C5`.

`<split_id>` has the form `M01-T1::split_00`; `<budget>` is written with 12
significant digits (`0.01`, `0.5`, `1`); `<mask_repeat>` runs from 0 to 19.
Masks drawn by the `supplementary` option are not in the registry. Their seed
string is the mask string followed by the item name and one token for the
varied parameter; the `summary.json` of each item states its definition. The
bootstrap seeds of the statistical stages are looked up in
`reference/statistical_seed_registry.parquet`.
