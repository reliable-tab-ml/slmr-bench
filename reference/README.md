# Aggregate publication tables

`reference_results.zip` contains the aggregate benchmark registry and the
RQ1--RQ4 and end-to-end tables consumed by `scripts/make_assets.py`.

These files support quick regeneration of the accompanying manuscript's
tables and figures. Publication-facing values and their interpretation are
defined by that manuscript.

The archive contains no raw dataset, row-level prediction, model checkpoint,
credential, execution log, or machine-specific path. `manifest.json` records
the SHA-256, row count, and column count of every CSV member.

The 160 RQ2 rows of the endpoint
`fixed_threshold_optimization_gap_diagnostic` belong to the 5,920-row RQ2
inventory and are not eligible for a scientific claim.

`camera_ready_tables/` contains the reference values that the camera-ready
paper uses beyond the archive (realized label counts, policy-score generator
sensitivity, and the size of the 22 source tables); its own README describes
them. They are rendered by `scripts/make_assets.py` together with the tables
of the archive.

`frozen_seed_registry.parquet` contains the registered model and observation
draw seeds needed to reproduce the submitted-paper run without depending on
previous execution records or machine-specific paths. It covers all 1,593 model cells and all registered primary
and policy-generator-sensitivity observation draws. New extensions must define
their own public seed namespace rather than silently reusing these rows. The
rule that generates these values is stated in `docs/REPRODUCIBILITY.md`.

`statistical_seed_registry.parquet` contains the public bootstrap seeds for
RQ1--RQ3 and the excluded fixed-threshold diagnostic. It is keyed only by the
released research-question, population, endpoint, policy, budget, metric, and
task-role fields.

`result_semantic_registry.parquet` maps the 5,920 submitted RQ2 result IDs to
their public primary or sensitivity role. The compact RQ2 table intentionally
does not repeat this role as a visible family column. The registry contains no
effect, interval, test statistic, status, or decision value.

`prediction_cell_contract.parquet` is the compact early-diagnostic contract
for all 1,593 submitted task/split/model cells and all 17 registered metrics.
Its full-label values use the submitted deployment threshold selected from
validation predictions by the registered 10:1 cost-utility rule. It also
records that threshold and the validation-prediction hash used to select it.
The contract contains no row-level labels or predictions. Cell checks provide
early diagnostics; the final Full result comparison remains the authoritative
paper-reproduction verdict.
