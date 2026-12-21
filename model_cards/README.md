# Model cards

The nine registered model adapters share the data-split and exclusion contract
defined in `protocol/configs/datasets.yaml`.  All preprocessing is fitted on
the training partition only.  Validation labels select the deployment
threshold of each model; the calibration transforms of the `supplementary`
option are fitted on validation labels as well.  Evaluation labels are never
used to fit a model, to select its deployment threshold, or to fit a
calibration transform.

This statement is about the model adapters.  The benchmark's analyses use the
evaluation labels that an observation policy reveals, because that use is what
they measure: the decision analysis selects a model and a threshold from the
observed part of the evaluation partition and scores the choice on the whole
partition, the correction estimators use the labels inside each observation
draw, and the end-to-end case selects actions from the observed labels of its
first window.  The `oracle_mnar` item of the `supplementary` option draws its
masks from the evaluation labels and is non-deployable by construction.

The classical estimators C2, C3, C5, C6 and C7 take the user-selected
`SLMR_CLASSICAL_N_JOBS` setting (C7 as its thread count); C1 and C4 take no
parallelism setting from the package.
Foundation checkpoints are not distributed and are accepted only after their
filename, byte size, and SHA-256 match `configs/models.json`.

