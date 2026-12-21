# Submitted-paper reproduction guide

This guide covers only reproduction and comparison of the submitted-paper
results. Extension experiments are documented separately in
[`EXTENSION_GUIDE.md`](EXTENSION_GUIDE.md).

Run every command from the unpacked directory that directly contains
`pyproject.toml`.

## Reproduction modes

The command names exactly preserve the reproduction modes defined by the
paper. The artifact does not name, require, or reject a particular GPU model
or deployment type.

| Paper mode | Core purpose |
|---|---|
| Quick | Detect changes to the submitted-paper contract, bundled reference, asset generator, tables, and figure structure without raw data or model execution |
| Representative raw | Verify three representative provider-to-partition paths and the principal split mechanisms |
| Semi-full | Exercise every registered task, parser, model adapter, policy, metric, cost, and correction on one split per task |
| Full | Recompute all 177 task-split cells and compare the complete result and paper-asset contract |

Only Full is complete data-based reproduction validation of the submitted
paper. A PASS from any lower-cost mode applies only to that mode's stated
scope.

### Full stage verdict basis

Full stops at the first failed stage. Each PASS therefore confirms the
following paper-defined contract before the next stage begins:

| Stage | What a PASS establishes |
|---:|---|
| 01 | The released protocol has 16 families, 22 tasks, 177 task-split cells, nine models, and 1,593 pending model attempts under the pinned environment. The submitted statistical registry has exactly 4,320 unique keys, partitioned as 2,240 RQ1, 1,840 RQ2, and 240 RQ3 keys; the RQ2 reference has 5,920 rows and exactly 160 primary-only fixed-diagnostic keys. |
| 02 | All 22 dataset source contracts are available through the declared public or provider-controlled route. |
| 03 | Prepared source files satisfy the registered acquisition and preparation manifests. |
| 04 | Every source filename, byte size, SHA-256, and runtime registry entry matches its declared contract. |
| 05 | Raw parsing and the fixed split hierarchy produce 177 non-empty train/validation/evaluation triplets (531 partition files) with deterministic identities and train-only preprocessing. |
| 06 | All 1,593 model cells complete with the registered package/checkpoint versions, immutable cache identity, expected rows, and no failed-cell substitution. Each completed cell is immediately checked against the submitted-run full-label metric and validation-threshold contract. |
| 07 | The five exact-propensity policies, eight budgets, 20 draws, 100% aliases, undefined-mask handling, and shared-across-model masks match the paper. |
| 08 | The 17 metrics, validation-selected 10:1 operating thresholds, validity states, and model/threshold decision endpoints are complete and preserve undefined outcomes. |
| 09 | The seven registered correction variants obey their eligibility, propensity, normalization, clipping, and deterministic score-bin rules without replacing invalid values by zero. Before Stage 10 starts, the 3,360 registered RQ4 correction rows are compared with the submitted reference by exact semantic-key domain, null/status/eligibility/decision structure, and registered numerical tolerances. |
| 10 | RQ3 intervals, AUPRC winner stability, descriptive variance components, deterministic seeds, and registered coverage diagnostics are complete. Before Stage 11 starts, the family-level variance/stability rows that the run produced (2,560 in a complete run) are compared with the submitted reference: exact null structure plus registered numerical tolerances. A missing row is not detected here; the Stage 14 comparison detects it. |
| 11 | The registered additional analyses are enumerated over their complete registered domains. Six tables are written and listed in `setup/run/manifests/stage08_extension_manifest.parquet`; in a Full run they have 4,779 (calibration), 1,204,308 (policy-scorer sensitivity and concentration), 1,116,693 (deterministic stress, oracle-MNAR and self-triggered policies), 209 (fairness subgroups), 129 (deduplication) and 12,001 (end-to-end case) rows. Raw calibration (ECE and Brier) and the end-to-end case are computed here. The Platt and isotonic rows are recorded as `not_evaluable`; the concentration, stress, oracle-MNAR and self-triggered rows record the registered configuration and a status without a metric; the policy-scorer rows record mask counts; the fairness rows record subgroup support counts; the deduplication rows record duplicate counts. The policy-scorer sensitivity itself is computed by the main computation: Stage 8 scores the masks drawn from the second policy-score generator and Stage 12 aggregates them. The values of the other analyses are not computed by the main computation (see the supplementary analyses in `README.md`). This is not an open-ended user extension stage. |
| 12 | Aggregation follows mask, split, task, family, then population order; family weighting, bootstrap, sign tests, and BH-FDR are applied without task pseudo-replication. BH-FDR is applied within five groups of tests: one for each of the four confirmatory endpoints (absolute distortion, excess distortion, AUPRC model-selection regret, 10:1 threshold regret) and one for the remaining RQ2 endpoints. The result tables compared at Stage 14 recompute the q-values with the RQ3 tests joined to that fifth group. The complete 4,320-key registry must pass its global audit, and Stage 12's computed population-inference domain must exactly equal its 4,080 owned RQ1/RQ2 seed keys. The fixed-threshold optimization-gap sensitivity rows remain audit-only and are not promoted into population inference. The resulting RQ1-RQ4 statistical projections are checked by semantic key, null/status structure, and registered numerical tolerances. |
| 13 | Publication tables, figure sources, headline values, and claim links are generated from recorded result tables with no manually transcribed numbers. The paper's own tables and figures are regenerated only by Quick, from the bundled reference. Registered table projections, claim rows, end-to-end summaries, and CSV/Parquet figure pairs must agree before Stage 14 starts. |
| 14 | The complete RQ1, RQ2, RQ3, RQ4, and end-to-end result tables match the bundled submitted-paper reference by exact result identity, schema, null/status/eligibility/decision fields, and documented numeric tolerances. Stage 12's structurally non-evaluable RQ1 audit rows remain preserved but are outside the submitted result projection; only rows with strict null/not-evaluable provenance may be excluded. The RQ3 winner-stability consumer domain must exactly equal its 240 owned seed keys. |

The Stage 06 cell guard is an early time-saving diagnostic, not the final
paper verdict. A metric difference above the identity tolerance and up to
`1e-4` is reported as a numerical warning; a difference above `1e-4` and up
to `1e-3` is reported as moderate drift and execution continues; a
difference above `1e-3`, a validity mismatch, or a large deployment-threshold
mismatch stops new cells.
Stage 14 remains authoritative and applies the stricter submitted-paper
comparison contract.

### Early numerical gates

Full does not postpone every value comparison until Stage 14. Stage 9 writes
`setup/run/verification/stage09_submitted_values.json`, and Stage 10 writes
`setup/run/verification/stage10_submitted_values.json`. At Stage 9 a missing
or extra semantic key, changed null or finite structure, changed categorical
verdict, or value that differs by more than the warning boundary of `1e-4`
stops the pipeline before the next expensive stage. The Stage 10 gate compares
the rows that the run produced: changed null or finite structure or a value
beyond the same boundary stops the pipeline; it has no categorical column and
does not detect a missing key, which Stage 14 does. A finite difference above
the identity tolerance and at most `1e-4` is recorded as a warning. These
checks compare actual computed values; they are not manifest-only or
metadata-only checks.

The early domains are the paper-bearing outputs available at those boundaries:
3,360 RQ4 correction rows after Stage 9 and 2,560 RQ3 family
variance/stability rows after Stage 10. Stage 14 is still required because it
checks the complete 33,667-row submitted result projection, combined
statistical inference, end-to-end results, and publication assets that do not
exist at Stage 9 or Stage 10.

Stages 11-13 also perform their own structural and scientific-contract checks.
None of these intermediate checks replaces Stage 14, whose 33,667-row
submitted-result comparison is the only complete paper-result verdict.

## Common setup

Required environment:

- Python 3.12
- PyTorch 2.11.0 with CUDA 12.8 (`2.11.0+cu128`) for Semi-full and Full
- package versions pinned by `pyproject.toml` and `configs/environment.json`

### Linux shell

```bash
test -f pyproject.toml || {
  echo "ERROR: enter the inner slmr-bench-1.7.0 directory first"
  exit 1
}
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[classical,foundation,data,plots,test]"
python -c "import torch, xlrd; assert torch.__version__ == '2.11.0+cu128', torch.__version__; assert xlrd.__version__ == '2.0.2', xlrd.__version__; print('Environment lock: PASS', torch.__version__, 'xlrd', xlrd.__version__)"
python -m unittest discover -s tests -v
slmr-bench paper-contract
```

### Windows PowerShell

Run this complete block from the extracted inner `slmr-bench-1.7.0`
directory:

```powershell
if (-not (Test-Path .\pyproject.toml)) {
    throw "Enter the inner slmr-bench-1.7.0 directory first."
}
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[classical,foundation,data,plots,test]"
python -c "import torch, xlrd; assert torch.__version__ == '2.11.0+cu128', torch.__version__; assert xlrd.__version__ == '2.0.2', xlrd.__version__; print('Environment lock: PASS', torch.__version__, 'xlrd', xlrd.__version__)"
python -m unittest discover -s tests -v
slmr-bench paper-contract
```

If PowerShell blocks `Activate.ps1`, run
`Set-ExecutionPolicy -Scope Process Bypass` once in that PowerShell window,
then repeat the activation command. This changes policy only for the current
process.

### Windows Git Bash

Run this complete block from the extracted inner `slmr-bench-1.7.0`
directory:

```bash
test -f pyproject.toml || {
  echo "ERROR: enter the inner slmr-bench-1.7.0 directory first"
  exit 1
}
py -3.12 -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[classical,foundation,data,plots,test]"
python -c "import torch, xlrd; assert torch.__version__ == '2.11.0+cu128', torch.__version__; assert xlrd.__version__ == '2.0.2', xlrd.__version__; print('Environment lock: PASS', torch.__version__, 'xlrd', xlrd.__version__)"
python -m unittest discover -s tests -v
slmr-bench paper-contract
```

The unit suite includes a blocking `pyflakes` undefined-name check over the
runtime source. Do not start a scientific track unless the complete suite
finishes with `OK`.

Use an otherwise idle GPU. Resource reports include device-wide utilization.

## M04 and M05 automatic-first acquisition

M04-T1 through M04-T5 (OpenML) and M05-T1 (Mendeley Data) always use the
same policy:

1. reuse a package-local file when its exact filename, byte size, and SHA-256
   match the public source contract;
2. otherwise attempt automatic download, with up to three attempts for
   transient network failures;
3. if automatic acquisition still cannot complete, return `INPUT_REQUIRED`
   and print the provider page, exact filename, destination, byte size, and
   SHA-256 for manual download;
4. after placing the file, rerun the same reproduction command.

HTTP responses that do not benefit from retry, such as a provider API
returning `403 Forbidden`, move directly to step 3. This is an input-access
condition, not a scientific experiment failure.

For M04, open the task's OpenML page and download the ARFF file:

| Task | Provider page | Exact filename | Bytes | SHA-256 |
|---|---|---|---:|---|
| M04-T1 | <https://www.openml.org/d/45536> | `openml_45536_v1.arff` | 684,675 | `dab12633ceb8ed43b6db68ef153a0ff66f40d8971a7873144383e85fa9017c23` |
| M04-T2 | <https://www.openml.org/d/45537> | `openml_45537_v1.arff` | 688,952 | `c5a3acc9884b25582742d66cf7f54434b6fb6d22008d3ccf92978f28b2ba7222` |
| M04-T3 | <https://www.openml.org/d/45538> | `openml_45538_v1.arff` | 694,124 | `94c81762411f8bf8580c88a2d9b212c8a64abc236b1ab234f9c77f828a1a24e7` |
| M04-T4 | <https://www.openml.org/d/45539> | `openml_45539_v1.arff` | 691,528 | `fed1792fc42acb41c85f79b3d52cd1665e0c1566fe5c20d459fdca0cb4975934` |
| M04-T5 | <https://www.openml.org/d/45540> | `openml_45540_v1.arff` | 697,625 | `e9352aac1598afa0c77d4ee432513fae6828fa1dbeb190a7505915f987292333` |

Place each file at the task-specific path printed by the command, for example
`data/datasets/M04-T1/downloads/openml_45536_v1.arff`.

For M05, open
<https://data.mendeley.com/datasets/rwh8kjzdch/2>, select the Version 2
`Download All` archive, and place it at:

```text
data/datasets/M05-T1/downloads/Resistance Spot Welding Insights A Dataset Integrating Process Parameters, Infrared, and Surface Imaging.zip
```

Its required size is 61,407,900 bytes and its SHA-256 is
`59736c48f8139e329ec00b64f539fdd6349af0b616233f584da59bde06191406`.
Use the exact contracted filename even if the browser suggests another name.

After manual placement, run the input commands again. `fetch` accepts a
placed file that matches the contract, and `verify` then checks the recorded
payloads:

```bash
slmr-bench inputs fetch
slmr-bench inputs verify
```

Rerunning the same reproduction command has the same effect.

## Bosch M06 manual input

`M06-T1`, Bosch Production Line Performance, is intentionally excluded from
automatic acquisition. The artifact does not invoke the Kaggle CLI or attempt
to bypass Kaggle terms.

The Bosch data and row-level outputs derived from them are not part of this
release; the data are obtained from Kaggle under the competition rules. Users
are responsible for reading those rules and determining what use and
redistribution they permit.

Before a Semi-full or Full run:

1. Sign in at the
   [Bosch Production Line Performance competition](https://www.kaggle.com/competitions/bosch-production-line-performance).
2. Accept the competition rules.
3. Download these three archives without renaming them.
4. Place them below `data/datasets/M06-T1/downloads/` in the unpacked package.

| Filename | Bytes | SHA-256 |
|---|---:|---|
| `train_numeric.csv.zip` | 283,091,778 | `03147ce75f9bc8c402fa4df518b1fe37c6833f30491dcc7e01c847e35b6e24b8` |
| `train_categorical.csv.zip` | 18,964,425 | `a02ef93d98fb77edf5f7e417fbfa9a15088a8e6b051ace7a3e5b2326c0dd51ce` |
| `train_date.csv.zip` | 61,622,893 | `a9ebea04c935f40b2402ad9dcd354fbb39b235a6ad06e6b86924f29c715fd519` |

Create the destination if needed:

```bash
mkdir -p data/datasets/M06-T1/downloads
```

The reproduction command checks all three filenames, byte sizes, and SHA-256
values before execution. If they are absent, automatic acquisition finishes
with a `NOTICE` and the track returns `INPUT_REQUIRED`, not an experiment
failure. Place the files and rerun the same command.

## Preferred reproduction commands

The recommended diagnostic order is Quick, Representative raw, Semi-full,
then Full. The minimum submitted-paper reproduction path is Quick followed
by Full. Representative raw and Semi-full are useful localization gates but
are not prerequisites for Full and are not substitutes for its final
comparison.

Run the selected paper modes with:

```bash
slmr-bench validate-track --track quick
slmr-bench validate-track --track representative-raw
SLMR_GPU_DEVICES=0 slmr-bench validate-track --track semi-full
SLMR_GPU_DEVICES=0 slmr-bench validate-track --track full
```

Windows PowerShell uses this equivalent syntax:

```powershell
slmr-bench validate-track --track quick
slmr-bench validate-track --track representative-raw
$env:SLMR_GPU_DEVICES = "0"
slmr-bench validate-track --track semi-full
slmr-bench validate-track --track full
```

For a Full run with multiple GPUs, list the devices once:

```bash
SLMR_GPU_DEVICES=0,1 slmr-bench validate-track --track full
```

```powershell
$env:SLMR_GPU_DEVICES = "0,1"
slmr-bench validate-track --track full
```

The public reproduction default is the submitted canonical cell order:
task, split, then model. One cell completes and is checked before the next
cell starts. With one listed GPU, F1 and F2 share that device. With two listed
GPUs, F1 uses the first listed device and F2 the second, matching the submitted
model-lane rule; cells are still evaluated in canonical order. This is
independent-cell execution, not distributed training of one model.

`SLMR_PREDICTION_SCHEDULER=accelerated` enables the work-conserving CPU/GPU
queue only as a non-authoritative throughput diagnostic. It is not the public
submitted-paper reproduction default because parallel worker and GPU mapping
can change final floating-point score reductions. An accelerated run is
reproduction evidence only if its complete final numerical gate independently
passes. Scheduler choice is included in cache identity and the hardware/log
record, so outputs from the two policies cannot be silently mixed.

These commands create package-local `data/`, `checkpoints/`, and
`runs/official-<track>/` directories. No path argument is required.

Publicly obtainable reproduction datasets are downloaded and cached
automatically. M04 and M05 use the automatic-first/manual-fallback procedure
above; Bosch M06 remains manual-only. The two pinned foundation-model
checkpoints are downloaded and verified automatically; provider licence
acceptance or authentication may still be required. If a provider requires
user action, the command reports `INPUT_REQUIRED` and can be rerun unchanged.

The HTRU2/AdaBoost extension is not executed by any reproduction mode.

### Integrity-locked Stage 9 continuation

A Full run that failed at Stage 9 or later may reuse Stages 1-8 and recompute
Stages 9-14 only. A run that was killed before it wrote its reports cannot be
continued.
This boundary is fixed because corrections, stability, registered
sensitivities, aggregation, publication assets, and final comparison all
depend on the Stage 9 calculation rules. It is not a general arbitrary-stage
resume interface.

Point `--run-root` to the existing `runs/official-full` directory. If its
package was relocated, provide the recorded package with
`--continuation-parent-package-root`:

```bash
SLMR_GPU_DEVICES=0,1 slmr-bench validate-track --track full \
  --run-root /absolute/path/to/parent-package/runs/official-full \
  --resume-from-stage 9 \
  --continuation-parent-package-root /absolute/path/to/parent-package
```

The selected GPU list is retained in the execution record. Predictions are
not rerun because Stage 6 is among the hash-verified reused stages.

Before Stage 9 starts, the command requires all of the following:

- the parent is a non-dry-run Full execution whose `verification_report.json`
  and `track_report.json` exist, whose track status is `FAIL`, and whose
  Stages 1-8 are strict PASS;
- both complete package inventories match their `MANIFEST.sha256`;
- the protocol, submitted reference, configurations, dataset cards, model
  cards, and the files under `extensions/` are byte-identical;
- all Stage 1-8 verification reports and Parquet manifests are present and
  readable; and
- every scientific output declared by those manifests still matches its
  recorded SHA-256.

Stages 1-8 are reported as `REUSED: HASH-VERIFIED`. Stages 9-14 are recomputed
from those verified inputs. Schema, result identity, null/non-finite
structure, integer counts, statuses, support, eligibility, and decisions
remain exact. Finite numeric-only differences inside the registered
model-reduction boundary are warnings; larger differences are blocking.

Continuation cannot bypass the early numerical gates: Stage 9 must pass its
3,360-row gate and Stage 10 must pass its gate on the family
variance/stability rows before Stage 11 is scheduled.

The eligible parent reports are preserved before any live report is replaced.
Continuation provenance and superseded downstream reports are included in
the review bundle.

### What each command establishes

| Command | What it verifies | Evidence used | PASS does not claim |
|---|---|---|---|
| `slmr-bench validate-track --track quick` | Submitted-paper contract, public-reference identity and schema, and complete regeneration of registered paper tables and figures | Bundled publication-facing reference archive, paper contract, asset contract, and asset-generation code | Raw-data parsing, model execution, or raw-to-result reproduction |
| `slmr-bench validate-track --track representative-raw` | Acquisition, identity, parsing, row identity, leakage controls, and deterministic partitioning for A02-T1 stratified, M03-T1 group-preserving, and M01-T1 chronological cases | The three registered provider archives, dataset cards, split contracts, and source hashes | Model execution, RQ results, or paper assets |
| `SLMR_GPU_DEVICES=0 slmr-bench validate-track --track semi-full` | One split from each of 22 tasks through all nine models, P1-P5, budgets, repeated draws, metrics, costs, and corrections: 198 model attempts | All registered raw datasets, two pinned foundation checkpoints, locked configurations, packages and seeds, plus the 17-metric cell guard for those 198 attempts | Complete 177-split aggregation, full inference, or complete paper reproduction |
| `SLMR_GPU_DEVICES=0 slmr-bench validate-track --track full` | All 177 task-split cells, 1,593 model attempts, all registered downstream analyses, 33,667 submitted result rows, and the publication tables and figure sources | All registered raw datasets and checkpoints, locked protocol and seeds, the 17-metric guard for all 1,593 cells, and the publication-facing paper reference contract | Nothing within the submitted-paper reproduction scope; every R0-R10 module must pass |

`PASS` always applies only to the selected row above. `INPUT_REQUIRED` means
a provider-controlled input is still needed. `NOT_RUN_BY_MODE` is outside
that mode and is never counted as a pass.

Before policies, propensities, and masks are generated, Semi-full and Full
derive the required prediction count from the active execution matrix and
require an exact strict Stage 6 match: 198 cells for Semi-full or 1,593 cells
for Full. Incomplete predictions, missing files or hashes, row-identity
mismatches, cache-hash mismatches, or any Stage 6 blocker stop the run.

Quick uses exact normalized hashes for generated text tables. Generated PDFs
are checked against the exact asset-generator source and portable PDF
structure because font embedding, compression, and PDF object order can
differ across operating systems without changing a figure. Reference PDF
byte hashes remain diagnostic evidence and are not a cross-platform failure
gate.

## Full resource recommendation

The Full-mode recommendation is Python 3.12, at least 256 GiB system RAM, one
CUDA-capable GPU with at least 80 GiB VRAM, and at least 50 GiB free working
disk in addition to downloaded datasets and checkpoints. It is based on a
successful complete Full run; lower modes were not used to infer it. The
artifact records actual resources and does not reject another GPU model or
device count.

Lower-resource execution is best-effort. A conservative starting point is:

```bash
SLMR_CPU_WORKERS=1 \
SLMR_CLASSICAL_N_JOBS=1 \
SLMR_GPU_DEVICES=0 \
SLMR_PREDICTION_BATCH_SIZE=8192 \
slmr-bench validate-track --track full
```

These controls reduce concurrency and prediction-batch memory but can greatly
increase elapsed time and cannot guarantee that the largest dataset fits the
host or container memory limit. Changing thread layout, batching, operating
system, or accelerator can also change final floating-point bits. The Full
gate still requires exact semantic structure and the published numerical
tolerances. A lower-resource run is reproducibility evidence only if the
entire Full gate passes.

## Terminal status and detailed reports

Dataset and checkpoint acquisition prints one terminal status per item:

- `[PASS][CACHED]`: an existing file passed filename, byte-size, and SHA-256
  checks;
- `[PASS][DOWNLOADED]`: a file downloaded in this invocation passed the same
  checks;
- `[INPUT REQUIRED]`: a provider action or a manual contracted file is
  required;
- `[FAIL]`: a cached payload or integrity check is invalid.

At startup, scientific execution prints the complete numbered stage plan.
Every later line is prefixed with `[current/total stage_name]` and reports
`[START]`, `[RUNNING]`, `[PASS]`, or `[FAIL]`. Long-running stages print a
heartbeat every 30 seconds with elapsed time and stages remaining. The model
stage additionally prints the current task/split/model cell, target device,
CPU or GPU worker lane, completed count, and cells remaining. The metrics and
decisions stage prints completed and remaining task-splits plus completed and
remaining datasets after every task-split. Full has 14 scientific pipeline
stages, Semi-full has 9, and Quick has 3. The partitions stage also reports
each of the 22 task parsers and approximately 10-percent increments while
writing its 531 partition files.

Derived scientific outputs are written below `setup/run/derived/`. In a new
Full run the directories are `stage05`, `stage06`, `stage07`, `stage11`,
`stage12` and `stage13`. `stage05` holds the partitions (Stage 5) and the
metric and decision tables (Stage 8); `stage06` holds the predictions
(Stage 6) and the correction tables (Stage 9); `stage07` holds the masks and
propensities (Stage 7) and the interval and stability tables (Stage 10).
Stages 11, 12 and 13 use the directory of their own number. Every manifest
under `setup/run/manifests/` records the path of each file, so a reader never
has to derive a path from a stage number. Manifest and verification file names
keep the implementation module number (for example
`stage06_correction_manifest.parquet` belongs to Stage 9). The two gate
reports `stage09_submitted_values.json` and `stage10_submitted_values.json`
are the exception: they carry the public stage number. The terminal stage
number always matches the public 14-stage pipeline.

Set `SLMR_PROGRESS_INTERVAL_SECONDS` to another positive number to change the
heartbeat interval, or to `0` to disable heartbeat output. For example:

```bash
SLMR_PROGRESS_INTERVAL_SECONDS=60 SLMR_GPU_DEVICES=0 \
  slmr-bench validate-track --track full
```

In Windows PowerShell:

```powershell
$env:SLMR_PROGRESS_INTERVAL_SECONDS = "60"
$env:SLMR_GPU_DEVICES = "0"
slmr-bench validate-track --track full
```

The default final output is a short summary. Complete details are always
written to `runs/official-<track>/track_report.json` and the stage-specific
`verification_report.json`.

Resource samples are flushed during execution to
`resource_samples.jsonl`. This preserves process-tree RSS, cgroup memory, and
GPU samples collected before a worker failure or operating-system kill. Large
cells run in isolated workers so the parent can normally record the failed
cell and create final diagnostic outputs even if that worker is killed.

Each model cell is checked immediately after prediction. Row identity, row
count, schema, finite probability range, validity state, and undefined reason
are blocking invariants. The artifact also compares all 17 registered
full-label metrics for that task/split/model with the compact submitted-run
cell contract. Differences within the final paper tolerance pass; absolute
differences above that tolerance and at most `0.0001` emit a warning and
continue; differences above `0.0001` and at most `0.001` are reported as
moderate drift and continue; a larger difference or any validity-state
mismatch stops scheduling new model cells. Cells already running on another
CPU/GPU lane are allowed to
finish and are recorded before the stage closes. The compact contract contains
no row-level predictions.

Every `validate-track` invocation also creates one self-contained UTF-8
diagnostic log:

```text
runs/official-<track>/logs/validate-track-<track>-<UTC>-pid<PID>.log
```

The log captures stdout, stderr, acquisition progress, stage progress and
heartbeats, warnings, the final summary, and the structured stage logs
appended after execution. Its path, byte size, and SHA-256 are recorded under
`execution_log` in `track_report.json`. For debugging, return this single log;
the JSON report and review bundle remain the authoritative scientific audit
outputs.

Use `--json` only when the complete machine-readable track report is also
needed on standard output:

```bash
slmr-bench validate-track --track full --json
```

## Reproduction-module coverage

Every `track_report.json` contains an explicit R0-R10 module matrix. A module
outside a paper mode is reported as `NOT_RUN_BY_MODE`; it is never counted as
a pass. Provider-controlled access that prevents execution is
`INPUT_REQUIRED`, distinct from a scientific or integrity `FAIL`.

| Module | Quick | Representative raw | Semi-full | Full |
|---|---|---|---|---|
| R0 Paper/reference | Full bundled identity | Contract and archive identity | Inputs and reference | Full identity |
| R1 Acquisition | `NOT_RUN_BY_MODE` | Three archives | All 22 tasks | All 22 tasks |
| R2 Parsing/schema | Bundled table schema | Three tasks | All 22 tasks | 177 task-split cells |
| R3 Row/partition | `NOT_RUN_BY_MODE` | Three principal split mechanisms | One split per task | 177 task-split cells |
| R4 Model/prediction | `NOT_RUN_BY_MODE` | `NOT_RUN_BY_MODE` | 198 attempts | 1,593 attempts |
| R5 Observation | Bundled structure | `NOT_RUN_BY_MODE` | One-split roster | Full roster |
| R6 Measurement/correction | Bundled structure and asset inputs | `NOT_RUN_BY_MODE` | One-split scope | Full downstream scope |
| R7 Decisions | Bundled structure and asset inputs | `NOT_RUN_BY_MODE` | All registered costs, one split | Full decision and end-to-end scope |
| R8 Aggregation/inference | Bundled aggregates | `NOT_RUN_BY_MODE` | `NOT_RUN_BY_MODE` | Full paper inference |
| R9 Paper assets | Full regeneration from references | `NOT_RUN_BY_MODE` | `NOT_RUN_BY_MODE` | Publication tables, figure sources, and comparison of the submitted result rows |
| R10 Provenance/resources | Measured | Measured | Measured | Measured |

The authoritative machine-readable descriptions are in
`configs/reproduction_modules.json`. Semi-full diagnostics must not be
described as complete paper reproduction.

## Paper comparison

The paper's PDF is not needed for a run. The bundled machine-readable paper
contract is always checked.

Optionally place the final version of the paper as
`SLMR-Bench-Full-paper.pdf` in `paper/` to perform a direct PDF identity
check on the compute machine. Which file matches the identity is stated in
[`PAPER_REPRODUCTION_CONTRACT.md`](PAPER_REPRODUCTION_CONTRACT.md).

The Full run compares all 33,667 submitted result rows by `result_id` and
writes the publication tables and figure sources; the paper tables and figures
are regenerated by Quick from the bundled reference.

## Reports of a run

A `validate-track` run writes:

- `runs/official-<paper-mode>/track_report.json`;
- the execution log whose path is recorded as `execution_log.path` in that
  report;
- one `*-review-bundle.zip` for each executed profile, with its SHA-256
  printed at the end of the run.

The reports include the R0-R10 status matrix and record the actual execution
environment, total and per-stage elapsed time, CPU utilization,
process-tree RAM, GPU utilization, peak VRAM, disk I/O, run-root size,
worker settings, and cache state. Review bundles exclude raw datasets,
row-level predictions, masks, checkpoints, and credentials.

Component-level diagnostics are documented in
[`PARTIAL_RERUNS.md`](PARTIAL_RERUNS.md).
