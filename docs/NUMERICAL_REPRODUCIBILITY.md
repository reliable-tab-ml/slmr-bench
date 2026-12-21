# Numerical reproducibility

## Exact structural checks

Exact hashes are used for source archives, checkpoint files, registry files,
and bundled aggregate publication tables. Row identity, row order, partition
assignment, semantic keys, shapes, validity states, and decision labels are
also checked exactly.

## Floating-point portability

Probability scores and derived metrics may differ in their final floating-
point bits across:

- operating systems and CPU instruction sets;
- BLAS/OpenMP implementations and thread counts;
- native tree-library versions;
- CUDA, PyTorch, and GPU architectures;
- parallel reduction order.

Numerical results can differ slightly across hardware and numerical-library
configurations; the reference results were produced on NVIDIA H100 GPUs.

For the submitted-paper reproduction path, Stage 6 therefore defaults to the
canonical task/split/model execution order used by the submitted experiment.
The optional accelerated scheduler is a throughput diagnostic and cannot
replace the canonical result contract merely because it completes all cells.
Scheduler policy is part of every prediction cache key.

## Numerical limits

Every numerical limit is read from one of two files.

| Limit | Value | File and key | Applied by |
|---|---:|---|---|
| Identity tolerance, absolute | `1e-10` | `configs/reproduction_tolerances.json`, `numeric.absolute` | Stage 9 gate, Stage 10 gate, final comparison |
| Identity tolerance, relative | `1e-8` | `configs/reproduction_tolerances.json`, `numeric.relative` | Stage 9 gate, Stage 10 gate, final comparison |
| Warning boundary | `1e-4` | `configs/prediction_guard.json`, `early_guard.warning_max_absolute_difference` | Stage 6 cell guard, Stage 9 gate, Stage 10 gate, final comparison |
| Stop boundary of the cell guard | `1e-3` | `configs/prediction_guard.json`, `early_guard.fatal_above_absolute_difference` | Stage 6 cell guard |
| Deployment-threshold tolerance | `1e-12` | `configs/prediction_guard.json`, `early_guard.deployment_threshold_absolute_tolerance` | Stage 6 cell guard |

The cell guard reads its copy of the identity tolerance from
`final_paper_tolerance` in `configs/prediction_guard.json`.

The two gates and the final comparison judge a finite numeric difference in the
same way: within the identity tolerance it passes; above it and at most `1e-4`
it is recorded as a warning and does not fail; above `1e-4` it fails. The
three checks read the same `1e-4`, so a change of that value moves the
boundary of the final verdict as well. A run with warnings is not numerically
identical to the submitted run; strict identity is reported separately.

The Stage 6 cell guard compares the 17 full-label metrics and the deployment
threshold of each model cell with `reference/prediction_cell_contract.parquet`.
A metric within the identity tolerance passes; a difference of at most `1e-4`
is a warning; a difference above `1e-4` and at most `1e-3` is reported as
moderate drift and execution continues; a difference above `1e-3`, or a
changed validity state or undefined reason, stops the scheduling of new cells.
A deployment threshold that differs by more than `1e-12` is a warning up to
`1e-3` and stops the scheduling above it. The guard compares metric values. It
does not compare row-level scores, the release contains no reference scores,
and no model-specific score tolerance is applied anywhere. The guard does not
relax the final comparison, and the final comparison does not compare only
after manuscript rounding.

With `SLMR_SUBMITTED_VALUE_CHECKS=record` the cell guard, the two gates and
the row-coverage check write their verdicts and do not stop the run. A run in
which one of them records a failure is not a pass against the submitted
values. The final comparison decides the status of the run in both modes.

Full also applies two intermediate submitted-value gates. After Stage 9 it
compares 3,360 registered RQ4 correction rows, and after Stage 10 it compares
2,560 RQ3 family variance/stability rows. The Stage 9 gate requires an exact
semantic key domain and exact null and categorical structure. The Stage 10
gate compares the rows that the run produced, with exact null structure; it
has no categorical column and does not detect a missing key, which the final
comparison does. Both gates then apply the identity tolerance and the warning
boundary of the table above in the same way as the final comparison. Failure
stops the pipeline before later stages. These gates
exist to detect an upstream numerical divergence near its source; they do not
replace the complete Stage 14 comparison.

The verification hierarchy is strict:

1. semantic keys, row IDs, validity states, eligibility, and decision labels
   must be exact;
2. integer counts are exact and are never downgraded to a warning;
3. every other submitted-result numeric cell passes within the identity
   tolerance, is a recorded warning up to the warning boundary, and fails
   above it;
4. null structure, statuses, eligibility, practical/statistical flags,
   support labels, and every other decision remain exact blocking checks.

No tolerance can convert a missing row, changed validity state, changed
thresholded decision, changed support label, or changed paper conclusion into
a pass.

## Foundation-model normalization

F2 uses the single declared sequence:

1. `none`
2. `power`

The sequence applies globally. Hash-derived container order and cell-specific
transform selection are not part of the public execution contract.
