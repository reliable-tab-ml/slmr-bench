# SLMR-Bench

This repository is the public artifact of the paper

> *When Monitoring Labels Are Selective: SLMR-Bench for
> Measurement-to-Decision Reliability in Tabular ML*

which has been accepted at the KDD 2027 Datasets and Benchmarks Track. What
the artifact reproduces of the paper, and how the paper is identified, is
stated in
[`docs/PAPER_REPRODUCTION_CONTRACT.md`](docs/PAPER_REPRODUCTION_CONTRACT.md).

Repository: <https://github.com/reliable-tab-ml/slmr-bench>

Where to look:

- Computation rules and definitions:
  [`docs/SCHEMA.md`](docs/SCHEMA.md).
- Task documentation and the source, citation, and license of each dataset:
  [`dataset_cards/`](dataset_cards/).
- How to run: [`docs/REPRODUCTION_GUIDE.md`](docs/REPRODUCTION_GUIDE.md).

## What is included

- The 22-task benchmark and 16-family aggregation specification.
- Nine model definitions, package pins, and external checkpoint checksums.
- Data-source, policy, budget, metric, statistical, and extension registries.
- Raw acquisition, parsing, partitioning, model-adapter, resource-control,
  verification, and paper-asset code.
- Aggregate publication tables used by the paper asset generator.
- A submitted-paper identity, asset, result, and claim contract.
- Dataset cards (`dataset_cards/`): for each of the 22 tasks, the task
  documentation (the label as stated by the provider, why selective label
  observation is plausible, and what is not claimed) and the source,
  citation, and license of the dataset.
- Separate paper-reproduction and extension namespaces.
- Per-stage elapsed-time, CPU, process-tree memory, GPU/VRAM, disk I/O, and
  cache measurements.
- A privacy-preserving result bundle for independent review.
- Unit tests, release-boundary checks, and reproducibility documentation.

Raw datasets, row-level predictions, credentials, and model checkpoints are
not distributed.

## Installation

Python 3.12 is required.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[classical,foundation,data,plots,test]"
```

Windows PowerShell users should follow the complete copy-and-run setup in
[`docs/REPRODUCTION_GUIDE.md`](docs/REPRODUCTION_GUIDE.md); activation alone
does not install the exact environment lock required by Semi-full and Full.

PyTorch 2.11.0 with CUDA 12.8 is part of that lock. The data-parser lock
also includes `xlrd==2.0.2`, which is required for the contracted A06-T1
legacy `.xls` source.

## Verification profiles

First verify the contract:

```bash
python -m unittest discover -s tests -v
slmr-bench paper-contract
slmr-bench check-release
```

For official validation, the preferred interface uses the paper's reproduction
mode names and records the actual execution environment without requiring a
particular hardware model:

```bash
slmr-bench validate-track --track quick
slmr-bench validate-track --track representative-raw
SLMR_GPU_DEVICES=0 slmr-bench validate-track --track semi-full
SLMR_GPU_DEVICES=0 slmr-bench validate-track --track full
```

The recommended diagnostic order is Quick, Representative raw, Semi-full,
then Full. The minimum path is Quick followed by Full. Quick checks the
bundled submitted-paper contract and generated assets; Representative raw
checks three raw-to-partition paths; Semi-full exercises one split per task;
Full alone performs complete data-based reproduction and final paper
comparison.

Each command verifies hardware and the paper contract, runs the assigned
mode, records resources, and creates review bundles. It automatically creates
`data/`, `checkpoints/`, and `runs/official-<mode>/` below the package root.
Permitted dataset and checkpoint downloads are automatic, cached, and
verified by filename, byte size, and SHA-256.

During execution, every scientific stage reports its current position, total
stage count, elapsed time, and stages remaining. A `RUNNING` heartbeat is
printed every 30 seconds for long stages; the interval can be changed with
`SLMR_PROGRESS_INTERVAL_SECONDS`. The metrics-and-decisions stage also
reports completed and remaining task-splits and datasets. Derived scientific
outputs are written below `setup/run/derived/`; the manifests under
`setup/run/manifests/` record the path of every output (see
`docs/REPRODUCTION_GUIDE.md` for the directory names).

Every `validate-track` invocation automatically writes one complete
diagnostic log below `runs/official-<mode>/logs/`. It contains stdout,
stderr, progress, warnings, the final summary, and appended structured stage
diagnostics. `track_report.json` records the exact log path, size, and
SHA-256.

After each model cell finishes, its row/schema invariants and all 17
registered full-label metrics are compared with the compact submitted-run
cell contract. A difference above the final paper tolerance and at most
`0.0001` is recorded as a warning; a difference above `0.0001` and at most
`0.001` is recorded as moderate drift; execution continues in both cases. A
difference above `0.001` or a validity-state mismatch stops scheduling new
cells, avoiding an unnecessarily long failed prediction stage. The final Full
gate applies the limits in `docs/NUMERICAL_REPRODUCIBILITY.md`.

OpenML M04 and Mendeley M05 are automatic-first. Transient network failures
receive limited retries; if acquisition still cannot complete, the command
prints a task-specific manual fallback with the provider page, exact file
contract, package-local destination, and rerun instruction and returns
`INPUT_REQUIRED`.

Bosch M06 is intentionally manual-only. The Bosch data and row-level outputs
derived from them are not part of this release; the data are obtained from
Kaggle under the competition rules. Users are responsible for reading those
rules and determining what use and redistribution they permit. Place the
three contracted archives below `data/datasets/M06-T1/downloads/` as
documented in `docs/REPRODUCTION_GUIDE.md`. Missing Bosch files return
`INPUT_REQUIRED` rather than an experiment failure.

The TabPFN checkpoint is released by its provider under the TABPFN-2.5
License v1.1, which limits the model and its outputs to non-commercial use
(<https://huggingface.co/Prior-Labs/tabpfn_2_5/blob/main/LICENSE>).
It may require one-time licence acceptance and Hugging Face authentication.
No reproduction path option is required.

The paper's PDF is not required on a compute machine; the machine contract is
checked there. A copy of the final version placed at
`paper/SLMR-Bench-Full-paper.pdf` is detected automatically for an additional
direct identity check against `reference/paper_contract/manifest.json`.

Each `track_report.json` lists R0-R10 reproduction modules with one of
`PASS`, `FAIL`, `INPUT_REQUIRED`, or `NOT_RUN_BY_MODE`. The latter explicitly
identifies work outside that paper mode rather than treating an unexecuted
module as a pass. The mode-by-mode matrix is in
`docs/REPRODUCTION_GUIDE.md`.

Quick verification is CPU-only and does not require raw data or checkpoints.

```bash
slmr-bench reproduce --profile quick --run-root runs/quick
```

The bundled reference tables are the submitted-paper values. Their manifest
is checked before any asset is generated. The command writes regenerated
tables and figures below `runs/quick/`.

### Supplementary analyses

`validate-track --track semi-full` and `--track full` accept
`--supplementary`. After the main computation it computes seven additional
sensitivity analyses (`calibration`, `concentration`, `deterministic_stress`,
`oracle_mnar`, `self_triggered`, `fairness`, `dedup`) from the stored outputs
and writes them to the sibling folder `<run-root>-supplementary/`;
`--supplementary-only` computes them on a finished run folder. These analyses
were registered with the submitted run; their values are computed by this
option and are not part of the paper's reference results, and no reference
values are provided for them. The
`summary.json` of each item states its definition.

## Raw-data verification

The representative raw profile exercises repeated stratified,
group-preserving, and chronological partitions:

```bash
slmr-bench reproduce --profile representative-raw \
  --data-root /path/to/representative-raw-cache \
  --run-root runs/representative-raw
```

If an automatic download is unavailable, use the destination printed by the
input-status command and rerun. Bosch M06 is always placed by hand, in
`M06-T1/downloads/` below the dataset folder that the command uses: for
`reproduce` that is the `--data-root` folder; `validate-track` uses the
package-local `data/datasets/`, or `<data-root>/datasets/` when `--data-root`
is given. Filename, byte size, and SHA-256 are checked before parsing.

`reproduce` runs a profile directly. It downloads the datasets that can be
fetched automatically but not the checkpoints: place them first with
`slmr-bench inputs checkpoints --checkpoint-root <folder>`. With a missing
input `reproduce` ends with a failure; only `validate-track` acquires both
kinds of input and reports `INPUT_REQUIRED`.

Semi-full executes one split from each of the 22 tasks through all nine
models, policies, budgets, metrics, costs, and corrections:

```bash
slmr-bench reproduce --profile semi-full \
  --data-root /path/to/dataset-cache \
  --checkpoint-root /path/to/checkpoints \
  --run-root /path/to/slmr-semi-full
```

Full executes all 177 task-split cells, 1,593 model cells,
validation-selected thresholds, observation masks and propensities, all
registered downstream analyses, publication-table generation, and the final
submitted-paper reproduction gate:

```bash
SLMR_GPU_DEVICES=0 slmr-bench reproduce --profile full \
  --data-root /path/to/dataset-cache \
  --checkpoint-root /path/to/checkpoints \
  --run-root /path/to/slmr-full
```

Use `--dry-run` first to validate the complete execution matrix and resource
assignment without fitting a model.

The artifact does not enforce a GPU model or device count. Researchers may
explicitly select one or more devices; the detected hardware, device
selection, and resource usage are recorded for later analysis.

For a completed Full run, the final gate can be repeated independently:

```bash
slmr-bench verify-paper --run-root /path/to/slmr-full
```

Here `--run-root` is the folder that contains `setup/run`. For a run made with
`validate-track --track full` that is the `full` folder inside the track root,
for example `runs/official-full/full`.

It compares all 7,666 RQ1, 5,920 RQ2, 4,080 RQ3, 4,000 RQ4, and 12,001
end-to-end results by `result_id`. Result coverage, schema, null/finite
structure, statuses, eligibility, and decisions are exact; numeric values pass
within the tolerances in `configs/reproduction_tolerances.json`, and a finite
difference up to `1e-4` is recorded as a warning
(`docs/NUMERICAL_REPRODUCIBILITY.md`).

## Resource controls

CPU and GPU selection is user-controlled:

```bash
SLMR_CPU_WORKERS=8 \
SLMR_CLASSICAL_N_JOBS=8 \
SLMR_GPU_DEVICES=0 \
SLMR_PREDICTION_BATCH_SIZE=32768 \
slmr-bench resources
```

Use `SLMR_GPU_DEVICES=cpu` for CPU-only commands. Foundation-model feasibility
depends on dataset size and available device memory.

The public default uses the submitted canonical task/split/model order.
`SLMR_GPU_DEVICES=0` assigns F1 and F2 to that device. With
`SLMR_GPU_DEVICES=0,1`, F1 uses the first listed device and F2 the second;
additional listed devices are recorded but do not alter the submitted model
lanes. This is independent-cell execution, not distributed execution of one
fit. `SLMR_PREDICTION_SCHEDULER=accelerated` enables an optional shared GPU
queue and concurrent CPU lanes as a separately recorded throughput
diagnostic. Such a run is reproduction evidence only if its complete Full
gate passes.

Every reproduction and extension run writes `resource_report.json`, including
stage elapsed time, sampled system CPU utilization, process-tree RSS where
available, device-wide VRAM and GPU utilization, system disk I/O, run-root
footprint, worker settings, prediction batch size, and cache state.

Create the compact bundle to return for review:

```bash
slmr-bench bundle-results --run-root /path/to/completed-run
```

The bundle excludes raw data, row-level predictions, masks, checkpoints, and
credentials.

## Extension validation

The implemented extension modules are Dataset extension and Model extension.
The bundled example exercises both by adding HTRU2 and AdaBoost,
with a 15% budget, existing P2 parameterization at concentration 1.5, and a
3:1 cost ratio without changing a paper ID:

```bash
slmr-bench extend validate extensions/htru2_adaboost.yaml
slmr-bench extend plan extensions/htru2_adaboost.yaml
slmr-bench extend run extensions/htru2_adaboost.yaml \
  --data-root extension-inputs/datasets \
  --model-root extension-inputs/models \
  --run-root runs/extensions/htru2-adaboost
```

Extension datasets and externally sourced model files are manual-only. Place
`htru2.zip` at
`extension-inputs/datasets/EXT-HTRU2-T1/downloads/htru2.zip`. The example
models train from scratch, so no external model file is needed. The first run
records the provider payload hash; pin that hash before treating a later run
as extension evidence.

Existing P1-P5 policy families, policy parameters, binary metrics, budgets,
and cost ratios are experiment settings for those two modules. Independent
acquisition-rule, correction-estimator, and drift-detector extension modules
are not implemented in this release.

## Numerical reproducibility

Source archives, checkpoints, row identities, partitions, and registry files
use exact structural checks. Floating-point results can differ in their final
bits across operating systems, CPU instruction sets, thread layouts, CUDA
libraries, and device types. Such differences are expected only within the
documented numerical tolerances; shapes, semantic keys, validity states, and
decision labels remain exact.

Numerical results can differ slightly across hardware and numerical-library
configurations; the reference results were produced on NVIDIA H100 GPUs.

See:

- `docs/GUIDE_INDEX.md`
- `docs/REPRODUCIBILITY.md`
- `docs/REPRODUCTION_GUIDE.md`
- `docs/EXTENSION_GUIDE.md`
- `docs/PAPER_REPRODUCTION_CONTRACT.md`
- `docs/NUMERICAL_REPRODUCIBILITY.md`
- `docs/DATA_ACCESS.md`
- `docs/SCHEMA.md`
- `docs/EXTENDING.md`
- `docs/EXTENSION_VALIDATION.md`
- `docs/HARDWARE_VALIDATION.md`

## Licensing

- Source code: Apache License 2.0 (`LICENSE`).
- Benchmark specification, original documentation, and the reference results
  under `reference/`: CC BY-NC 4.0 (`LICENSE-BENCHMARK`).
- Third-party datasets, checkpoints, and packages retain their own licenses
  and provider terms and are not redistributed here. The TabPFN checkpoint
  (model F1) is under the TABPFN-2.5 License v1.1 of Prior Labs GmbH
  (<https://huggingface.co/Prior-Labs/tabpfn_2_5/blob/main/LICENSE>),
  which limits the model and its outputs to non-commercial use. The source,
  citation, and license of each dataset are in `dataset_cards/`.
