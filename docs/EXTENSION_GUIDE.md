# Extension experiment guide

This guide covers experiments that extend only the dimensions stated by the
paper. Submitted-paper reproduction is documented separately in
[`REPRODUCTION_GUIDE.md`](REPRODUCTION_GUIDE.md).

Extensions use the shared scientific core but have separate IDs, seeds,
inputs, outputs, and result namespaces. They cannot overwrite a submitted
task, model, policy, metric, seed, or `result_id`.

## Implemented modules

The public runner implements exactly two extension modules:

- Dataset extension: add a binary tabular dataset with a complete evaluation
  reference and run it through the shared protocol.
- Model extension: add a scikit-learn-compatible classical probability model
  from the pinned package set and evaluate it through the shared protocol.

Both modules may use the runner's existing P1-P5 policy families and their
implemented parameters, labeling budgets, binary metrics, and cost ratios.
These are experiment settings, not independent extension modules.

The paper's reference to new acquisition rules, estimators, and drift
detectors describes future use of the released protocol, propensities, and
observation draws. This artifact does not implement independent
acquisition-rule, correction-estimator, or drift-detector extension modules.
Deep-model training, multiclass targets, new correction families, and
selective-label retraining are also outside this artifact.

## Manual-input policy

Extension inputs are manual by default because the artifact cannot know in
advance which provider dataset or model a researcher will select.

The extension runner:

- never downloads a dataset;
- never downloads an external model or checkpoint;
- requires explicit dataset, model, and output root arguments;
- verifies declared checksums before execution;
- records the resolved folders and input locks in the result.

Use these designated roots:

```bash
mkdir -p extension-inputs/datasets
mkdir -p extension-inputs/models
mkdir -p runs/extensions
```

Dataset files use:

```text
<data-root>/<task-id>/downloads/<filename>
```

Externally sourced model files, when declared by an extension configuration,
use:

```text
<model-root>/<extension-id>/<model-id>/<filename>
```

Models configured for training from scratch require no downloaded model file,
but `--model-root` is still required so the input policy and provenance remain
uniform. Declare those models with `input_mode: train_from_scratch`. Declare a
provider model file with `input_mode: manual_file` and a `source` object.

## Bundled HTRU2/AdaBoost validation

Validate and inspect the plan without downloading:

```bash
slmr-bench extend validate extensions/htru2_adaboost.yaml
slmr-bench extend plan extensions/htru2_adaboost.yaml
```

Download `htru2.zip` manually from the UCI HTRU2 provider URL declared in
`extensions/htru2_adaboost.yaml`, then place it at:

```text
extension-inputs/datasets/EXT-HTRU2-T1/downloads/htru2.zip
```

Run:

```bash
slmr-bench extend run extensions/htru2_adaboost.yaml \
  --data-root extension-inputs/datasets \
  --model-root extension-inputs/models \
  --run-root runs/extensions/htru2-adaboost
```

If a required manual file is absent, the command returns `INPUT_REQUIRED` and
prints its exact destination. It does not attempt a network download.

The HTRU2 example trains Logistic Regression and AdaBoost from scratch, so its
model directory may be empty. It exercises both implemented modules with a
15% labeling budget, the existing P2 parameterization at concentration 1.5,
and a 3:1 cost ratio.

Every extension run uses one stratified 60/20/20 split into train, validation
and evaluation partitions, drawn from the `seed` of the extension. The `split`
block of the example file describes that split; the runner does not read it,
so editing it has no effect.

## External model files

If a supported estimator requires a manually obtained file, add a `source`
object to its model entry:

```yaml
input_mode: manual_file
source:
  url: https://provider.example/model
  filename: model.bin
  sha256: <exact-sha256>
  constructor_parameter: model_path
```

The runner checks the file below the designated model root and passes its path
through the declared constructor parameter. No provider request is made.

## Validation and result files

The first run of a dataset whose checksum is not predeclared records the
observed checksum in `source_lock.json`. Pin that checksum in the extension
YAML and rerun, so that the result is bound to the declared file.

A run writes:

- `extension_verification.json`;
- `extension_input_policy.json`;
- `source_lock.json`;
- `model_input_lock.json`;
- `resource_report.json`;
- the extension result tables.

The principal result tables are dataset/split coverage, model coverage,
distortion by policy and budget, and model/threshold regret.
