# Extending SLMR-Bench

The benchmark separates registries from execution code so additions do not
require editing the scientific core.

The authoritative execution procedure and manual-input layout are in
[`EXTENSION_GUIDE.md`](EXTENSION_GUIDE.md).

This public release implements two extension modules stated by Appendix D:

- Dataset extension for a new binary tabular task.
- Model extension for a new scikit-learn-compatible classical probability
  model.

An extension experiment may use the runner's existing registered P1-P5 policy
families and declared policy parameters, labeling budgets, binary metrics, and
cost ratios. Those fields parameterize a Dataset or Model extension
experiment; they are not independent modules for registering a new
acquisition rule, correction estimator, metric family, or drift detector.
The paper identifies such components as possible future users of the released
protocol and code, which can generate the propensities and observation draws.
This release does not claim that those future-use modules are implemented.

Deep-model training, multiclass targets, new correction families, and
selective-label retraining are outside this release. Reproduction may assign
independent foundation-model cells to multiple selected GPUs; this execution
option does not expand the scientific extension scope.

## Dataset

Describe the dataset in the `dataset` block of the extension YAML: a task ID
that starts with `EXT-`, `target_type: binary_classification`, the column list
with the target column, and a `source` with at least `url` and `filename`.
The `source` block also documents the provider, the dataset identifier or
DOI, and the license of the dataset, as in `extensions/htru2_adaboost.yaml`.
The target column is binary, with the positive class coded as 1.
The row and positive counts under `expected` are checked when the file is
read. No file under `configs/` is edited: the extension runner reads only the
extension YAML.

## Model

List the models in the `models` block of the extension YAML: IDs that start
with `EXT-`, an estimator from scikit-learn, LightGBM, XGBoost or CatBoost, at
least two models, and at least one marked `new_model: true`. A model is fitted
on the train partition only and returns one probability per requested row. A
model file obtained elsewhere is declared with `input_mode: manual_file` and a
`source` that gives its `filename`, `sha256` and `constructor_parameter`.

## Experiment parameters

Select an existing P1-P5 base policy in the extension YAML and give it a new
`EXT-` experiment ID. The runner reads the parameter fields implemented for
those registered families (`alpha`, `epsilon`, `hybrid_lambda`) and ignores
other keys. For every draw it stores the mask seed and the expected and
realized budget, not the propensity vector. It also accepts the implemented
binary metrics, labeling budgets, and cost ratios as experiment settings.

Do not add a new policy family, metric family, correction estimator, or drift
detector through this interface. Such work requires a separately designed,
implemented, tested, and documented module and is not part of this release.

## Validation

Every extension needs:

- schema and uniqueness checks;
- deterministic seed and row-order tests;
- a small synthetic test;
- at least one raw or reference integration test;
- explicit aggregation and evaluability rules.

Extensions must also use new public identifiers and a separate result
namespace. They may be reported beside the submitted benchmark, but they must
not overwrite a registered task, model, policy, metric, cost, seed, or
`result_id`. The submitted-paper gate always evaluates the fixed registered
result inventory; an extension receives its own verification manifest.

Validate, inspect the execution plan, run, and summarize with:

```bash
slmr-bench extend validate /path/to/extension.yaml
slmr-bench extend plan /path/to/extension.yaml
slmr-bench extend run /path/to/extension.yaml \
  --data-root /path/to/extension-datasets \
  --model-root /path/to/extension-models \
  --run-root /path/to/extension-run
slmr-bench extend summarize --run-root /path/to/extension-run
```

The extension runner performs no dataset or model download. Dataset files use
`<data-root>/<task-id>/downloads/<filename>`. Declared external model files
use `<model-root>/<extension-id>/<model-id>/<filename>`. Models trained from
scratch need no external file.

Use `extensions/htru2_adaboost.yaml` as the schema example. It exercises both
implemented modules by adding HTRU2 and AdaBoost, with a 15% budget, existing
P2 parameterization at concentration 1.5, and a 3:1 cost ratio while leaving
every submitted-paper identifier unchanged.
