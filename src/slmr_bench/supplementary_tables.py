"""Supplementary analyses on a finished run: calibration, fairness, dedup.

The sensitivity-analysis stage of the main computation registers these three
analyses as status rows (raw calibration values, subgroup sizes, duplicate
counts) and computes nothing further. The functions here compute the results
from the stored outputs of the main run and write them to the item folder of
the ``supplementary`` option. The main run folder is only read.

Every item writes a summary table with exactly one row per registered status
row (same keys, same order) and detailed tables next to it:

``calibration``
    ECE (10 bins) and Brier score of the raw, Platt and isotonic scores, and
    two selection-overlap values that must not be confused: the overlap of the
    stored mask with the mask redrawn from the calibrated policy score
    (``selection_jaccard_policy_redraw``, the default) and the overlap of the
    top-k rows of the raw and the calibrated ranking
    (``selection_jaccard_topk_rank``, the comparison value).

``fairness``
    The four representative metrics on the registered subgroups, with the
    masks of the main run restricted to the subgroup rows, the three support
    conditions applied per mask, and the range across the subgroups.

``dedup``
    Step 1 evaluates the stored predictions on the evaluation rows left after
    removing exact duplicates. Step 2 removes duplicates in every partition,
    fits the models again and repeats the measurement.

Shared conventions: distortion is observed minus reference; a value counts
only when the reference and the observed value are both defined; means follow
the order model, draw, split, task, family.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

from .config import ConfigError, load_yaml
from .hashing import sha256_file, sha256_json, stable_uint32
from .seeds import DERIVED_SEED_RUN_ID
from .io import atomic_write_json, atomic_write_parquet
from .options import OptionContext
from .registries import (
    DatasetSpec,
    MetricSpec,
    ModelSpec,
    load_dataset_registry,
    load_metric_registry,
    load_model_registry,
)
from .stage03 import (
    FOUNDATION_MODEL_IDS,
    PREDICTION_COLUMNS,
    Stage03Paths,
    _actual_device,
    _binary_target,
    _checkpoint_probe,
    _cuda_inventory,
    _feature_columns,
    _fit_predict_classical,
    _fit_predict_foundation,
    _installed_version,
    _model_seed,
    _raw_model_configs,
    default_stage03_paths,
    validate_prediction_frame,
)
from .stage04 import (
    EPSILON_DEFAULT,
    PRIMARY_GENERATOR,
    PRIMARY_POLICY_IDS,
    _draw_mask,
    _hash_bytes,
    _mask_seed,
    _normalise_budget,
    _pack_mask,
    _row_id_hash,
    policy_propensity,
)
from .stage05 import (
    PRIMARY_MASK_SCOPE,
    Stage05Paths,
    _best_validation_threshold,
    _ece10,
    _load_predictions,
    _load_targets,
    _load_validation_predictions,
    _partition_path,
    _split_dir_name,
    _unpack_mask,
    compute_metric_set,
    default_stage05_paths,
)
from .stage08 import (
    CALIBRATION_METHODS,
    DEDUP_TASKS,
    FAIRNESS_GROUPS,
    STATUS_COMPLETE,
    STATUS_NOT_EVALUABLE,
    _assign_quartile,
    _brier,
    _quartile_edges,
    _resolve_column,
    _row_hash_frame,
    default_stage08_paths,
)
from .stage_layout import derived_stage_root


MODULE_VERSION = "supplementary-tables-v1"

# Run identifier inside the seed string of a mask an item draws itself (see
# seeds.DERIVED_SEED_RUN_ID and docs/REPRODUCIBILITY.md); the item appends
# its own name. Stored masks of the main computation keep their registered
# seeds.
SEED_PREFIX = DERIVED_SEED_RUN_ID

# Policies whose propensity depends on the policy score (P1 does not).
SCORE_DEPENDENT_POLICY_IDS = tuple(
    policy_id for policy_id in PRIMARY_POLICY_IDS if policy_id != "P1"
)

# Budgets at which the top-k ranking overlap is taken.
TOPK_RANK_BUDGETS = (0.05, 0.10, 0.20, 0.50)

# The fairness measurement covers the policies P1-P5 and every registered
# budget (the budgets of policies.yaml, read from the run's protocol).
FAIRNESS_POLICY_IDS = PRIMARY_POLICY_IDS

DEDUP_ITEM = "dedup"
STEP_ALL_ROWS = "all_rows"
STEP_STORED = "step1_stored_predictions"
STEP_REFIT = "step2_refit"
HASH_CHUNK_ROWS = 50_000

VALUE_COLUMNS = (
    "reference_value",
    "observed_value",
    "distortion",
    "absolute_distortion",
)
TEXT_COLUMNS = (
    "level",
    "family_id",
    "task_id",
    "split_id",
    "step",
    "registered_group",
    "subgroup_value",
    "mask_id",
    "policy_id",
    "model_id",
    "metric_id",
    "undefined_reason",
    "reference_undefined_reason",
)


# ---------------------------------------------------------------- small helpers
def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _log(message: str) -> None:
    print(f"[slmr-bench] {message}", file=sys.stderr, flush=True)


def _write_table(item_root: Path, name: str, frame: pd.DataFrame) -> dict[str, Any]:
    path = item_root / f"{name}.parquet"
    atomic_write_parquet(path, frame)
    return {
        "path": path.relative_to(item_root).as_posix(),
        "rows": int(len(frame)),
        "sha256": sha256_file(path),
    }


def _as_text(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    """Give text columns one type whether or not they hold missing values."""

    for column in columns:
        if column in frame.columns:
            frame[column] = frame[column].astype("str")
    return frame


def _nanmean(values: np.ndarray, axis: int) -> np.ndarray:
    """Mean of the finite entries; NaN where there is none."""

    finite = np.isfinite(values)
    count = finite.sum(axis=axis)
    total = np.where(finite, values, 0.0).sum(axis=axis)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _optional(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _item_mask_seed(
    item: str,
    task_id: str,
    split_id: str,
    policy_id: str,
    budget: float,
    mask_repeat: int,
) -> tuple[int, str]:
    """Seed of a mask an item draws itself.

    The seed rule of the main masks (same run identifier; see
    docs/REPRODUCIBILITY.md) with the item name appended.
    """

    text = "|".join(
        [
            SEED_PREFIX,
            str(task_id),
            str(split_id),
            str(policy_id),
            _normalise_budget(budget),
            str(int(mask_repeat)),
            str(item),
        ]
    )
    return stable_uint32(text), text


class _Progress:
    """Progress lines on stderr and a small status file in the item folder."""

    def __init__(self, context: OptionContext, total: int, unit: str) -> None:
        self.path = Path(context.item_root) / "progress.json"
        self.prefix = f"[{context.option}] [{context.item}]"
        self.total = int(total)
        self.unit = unit
        self.completed = 0
        self.started = time.monotonic()
        self.seconds: dict[str, float] = {}
        self._mark = self.started

    def note(self, message: str) -> None:
        _log(f"{self.prefix} {message}")

    def done(self, label: str, *, announce: bool = True) -> None:
        now = time.monotonic()
        self.seconds[label] = round(now - self._mark, 3)
        self._mark = now
        self.completed += 1
        if announce:
            _log(
                f"{self.prefix} [{self.unit} {self.completed}/{self.total}] "
                f"{label} | {self.seconds[label]:.1f}s | "
                f"elapsed={now - self.started:.1f}s"
            )
        atomic_write_json(
            self.path,
            {
                "unit": self.unit,
                "completed": self.completed,
                "total": self.total,
                "last": label,
                "elapsed_seconds": round(now - self.started, 3),
                "seconds_by_unit": self.seconds,
                "updated_at_utc": _utc_now(),
            },
        )


# ---------------------------------------------------------------- the main run
@dataclass(frozen=True)
class _MainRun:
    """The stored outputs of the main computation an item reads."""

    root: Path
    protocol_root: Path
    specs: dict[str, DatasetSpec]
    metric_specs: dict[str, MetricSpec]
    cells: pd.DataFrame
    partition_manifest: pd.DataFrame
    mask_index: pd.DataFrame | None
    thresholds: dict[tuple[str, str, str], float]
    paths: Stage05Paths
    policies: dict[str, Any]
    extensions: dict[str, Any]
    draw_floor: int
    inputs: dict[str, Any]

    @property
    def budgets(self) -> list[float]:
        return [float(value) for value in self.policies.get("budgets", [])]

    @property
    def epsilon(self) -> float:
        return float(self.policies.get("epsilon", EPSILON_DEFAULT))

    @property
    def mask_repeats(self) -> int:
        return int(self.policies.get("mask_repeats", 20))


def _open_main_run(context: OptionContext) -> _MainRun:
    root = Path(context.main_root).resolve()
    protocol_root = Path(context.protocol_root).resolve()
    manifests = root / "setup" / "run" / "manifests"
    configs = protocol_root / "configs"
    paths = default_stage05_paths(root, protocol_root)
    inputs: dict[str, Any] = {}

    def read(name: str, path: Path, *, required: bool = True) -> pd.DataFrame | None:
        if not path.is_file():
            if required:
                raise ConfigError(f"Main run output missing: {path}")
            return None
        inputs[name] = {
            "path": path.relative_to(root).as_posix(),
            "sha256": sha256_file(path),
        }
        return pd.read_parquet(path)

    partition_manifest = read(
        "stage02_partition_manifest",
        manifests / "stage02_partition_manifest.parquet",
    )
    model_index = read(
        "stage03_model_run_index", manifests / "stage03_model_run_index.parquet"
    )
    mask_index = read(
        "stage04_mask_index",
        manifests / "stage04_mask_index.parquet",
        required=False,
    )
    threshold_frame = read(
        "stage05_deployment_thresholds",
        paths.deployment_threshold_path,
        required=False,
    )
    thresholds: dict[tuple[str, str, str], float] = {}
    if threshold_frame is not None:
        thresholds = {
            (str(row.task_id), str(row.split_id), str(row.model_id)): float(
                row.deployment_threshold
            )
            for row in threshold_frame.itertuples(index=False)
        }
    inputs["protocol_configs"] = {
        name: sha256_file(configs / name)
        for name in (
            "datasets.yaml",
            "extensions.yaml",
            "metrics.yaml",
            "models.yaml",
            "policies.yaml",
            "statistics.yaml",
        )
    }
    metric_registry = {
        spec.metric_id: spec for spec in load_metric_registry(protocol_root)
    }
    representative = load_yaml(configs / "metrics.yaml")["primary_monitoring_metrics"]
    statistics = load_yaml(configs / "statistics.yaml")
    return _MainRun(
        root=root,
        protocol_root=protocol_root,
        specs={
            spec.task_id: spec
            for spec in load_dataset_registry(protocol_root)
        },
        metric_specs={
            str(metric_id): metric_registry[str(metric_id)]
            for metric_id in representative
        },
        cells=model_index[
            model_index["terminal_status"] == STATUS_COMPLETE
        ].copy(),
        partition_manifest=partition_manifest,
        mask_index=mask_index,
        thresholds=thresholds,
        paths=paths,
        policies=load_yaml(configs / "policies.yaml"),
        extensions=load_yaml(configs / "extensions.yaml"),
        draw_floor=int(statistics["evaluability"]["mask_min_complete"]),
        inputs=inputs,
    )


def _mask_bundle(run: _MainRun, task_id: str) -> pd.DataFrame | None:
    path = run.paths.mask_bundle_root / f"{task_id}.parquet"
    if not path.is_file():
        return None
    return pd.read_parquet(path)


def _stored_masks(
    bundle: pd.DataFrame,
    split_id: str,
    policy_ids: tuple[str, ...],
    budgets: list[float] | tuple[float, ...],
) -> pd.DataFrame:
    """Physical masks of the primary generator for one task-split."""

    selected = bundle[
        bundle["split_id"].eq(split_id)
        & bundle["policy_score_generator"].eq(PRIMARY_GENERATOR)
        & bundle["policy_id"].isin(policy_ids)
        & bundle["budget"].isin([float(value) for value in budgets])
    ]
    return selected.sort_values(
        ["policy_id", "budget", "mask_repeat"], kind="mergesort"
    ).reset_index(drop=True)


def _operating_thresholds(
    run: _MainRun,
    task_id: str,
    split_id: str,
    model_ids: list[str],
    validation_row_ids: list[str],
    y_validation: np.ndarray,
) -> dict[str, float]:
    """Operating threshold of every model: the stored value of the main run.

    A cell without a stored value gets the threshold the main computation
    would select (same function, same validation predictions).
    """

    thresholds: dict[str, float] = {}
    for model_id in model_ids:
        stored = run.thresholds.get((task_id, split_id, model_id))
        if stored is None:
            score = _load_validation_predictions(
                run.paths, task_id, split_id, [model_id], validation_row_ids
            )[model_id]
            stored = _best_validation_threshold(y_validation, score)[
                "deployment_threshold"
            ]
        thresholds[model_id] = float(stored)
    return thresholds


def _split_cells(run: _MainRun, task_id: str) -> list[tuple[str, int, list[str]]]:
    """(split_id, split_index, complete model ids) of a task, by split id."""

    cells = run.cells[run.cells["task_id"] == task_id]
    out: list[tuple[str, int, list[str]]] = []
    for split_id, group in cells.groupby("split_id", sort=True):
        out.append(
            (
                str(split_id),
                int(group["split_index"].iloc[0]),
                sorted(group["model_id"].astype(str).tolist()),
            )
        )
    return out


# ---------------------------------------------------------------- measurement core
@dataclass
class _Evaluation:
    """Reference and observed metric values of one reference population.

    ``reference`` is models x metrics, ``observed`` draws x models x metrics;
    an undefined value is NaN and its reason sits at the same position.
    """

    model_ids: list[str]
    metric_ids: list[str]
    reference: np.ndarray
    reference_reason: np.ndarray
    observed: np.ndarray
    observed_reason: np.ndarray
    selected_n: np.ndarray
    positive_n: np.ndarray


def _store_metric_set(
    result: dict[str, dict[str, Any]],
    values: np.ndarray,
    reasons: np.ndarray,
) -> None:
    for position, item in enumerate(result.values()):
        if item["value"] is None:
            reasons[position] = item["undefined_reason"] or "metric_invalid_unknown"
        else:
            values[position] = float(item["value"])


def _evaluate(
    y_true: np.ndarray,
    scores: dict[str, np.ndarray],
    thresholds: dict[str, float],
    selections: list[np.ndarray | None],
    metric_specs: dict[str, MetricSpec],
    *,
    reference_gate: str | None = None,
    observed_gate: Callable[[int, int], str | None] | None = None,
) -> _Evaluation:
    """Metric values on a population and on its observed subsets.

    ``y_true`` and ``scores`` hold the rows of the reference population. A
    selection is a boolean vector over those rows; ``None`` stands for the
    full-budget alias, whose observed values are the reference values. A gate
    that returns a reason leaves the values undefined with that reason.
    """

    model_ids = list(scores)
    metric_ids = list(metric_specs)
    shape = (len(model_ids), len(metric_ids))
    draws = len(selections)
    reference = np.full(shape, np.nan, dtype=np.float64)
    reference_reason = np.full(shape, None, dtype=object)
    observed = np.full((draws, *shape), np.nan, dtype=np.float64)
    observed_reason = np.full((draws, *shape), None, dtype=object)
    selected_n = np.zeros(draws, dtype=np.int64)
    positive_n = np.zeros(draws, dtype=np.int64)
    y_true = y_true.astype(np.int8, copy=False)
    if reference_gate is None:
        for position, model_id in enumerate(model_ids):
            _store_metric_set(
                compute_metric_set(
                    y_true, scores[model_id], metric_specs, thresholds[model_id]
                ),
                reference[position],
                reference_reason[position],
            )
    else:
        reference_reason[:] = reference_gate
    for draw, selection in enumerate(selections):
        if selection is None:
            selected_n[draw] = len(y_true)
            positive_n[draw] = int(y_true.sum())
            observed[draw] = reference
            observed_reason[draw] = reference_reason
            continue
        y_observed = y_true[selection]
        selected_n[draw] = len(y_observed)
        positive_n[draw] = int(y_observed.sum())
        gate = reference_gate
        if gate is None and observed_gate is not None:
            gate = observed_gate(
                int(positive_n[draw]), int(selected_n[draw] - positive_n[draw])
            )
        if gate is not None:
            observed_reason[draw] = gate
            continue
        for position, model_id in enumerate(model_ids):
            _store_metric_set(
                compute_metric_set(
                    y_observed,
                    scores[model_id][selection],
                    metric_specs,
                    thresholds[model_id],
                ),
                observed[draw, position],
                observed_reason[draw, position],
            )
    return _Evaluation(
        model_ids=model_ids,
        metric_ids=metric_ids,
        reference=reference,
        reference_reason=reference_reason,
        observed=observed,
        observed_reason=observed_reason,
        selected_n=selected_n,
        positive_n=positive_n,
    )


def _long_frame(
    base: dict[str, Any],
    draws: pd.DataFrame,
    evaluation: _Evaluation,
) -> pd.DataFrame:
    """One row per draw, model and metric."""

    draw_count, model_count, metric_count = evaluation.observed.shape
    per_draw = model_count * metric_count
    columns: dict[str, Any] = {
        name: np.repeat(draws[name].to_numpy(), per_draw) for name in draws.columns
    }
    columns["observed_selected_n"] = np.repeat(evaluation.selected_n, per_draw)
    columns["observed_positive_n"] = np.repeat(evaluation.positive_n, per_draw)
    columns["observed_negative_n"] = np.repeat(
        evaluation.selected_n - evaluation.positive_n, per_draw
    )
    columns["model_id"] = np.tile(
        np.repeat(np.asarray(evaluation.model_ids, dtype=object), metric_count),
        draw_count,
    )
    columns["metric_id"] = np.tile(
        np.asarray(evaluation.metric_ids, dtype=object), draw_count * model_count
    )
    reference = np.tile(evaluation.reference.ravel(), draw_count)
    observed = evaluation.observed.ravel()
    valid = np.isfinite(reference) & np.isfinite(observed)
    distortion = np.where(valid, observed - reference, np.nan)
    reason = evaluation.observed_reason.ravel().copy()
    reference_reason = np.tile(evaluation.reference_reason.ravel(), draw_count)
    reason[~valid & pd.isna(reason)] = "reference_metric_undefined"
    reason[valid] = None
    columns["reference_value"] = reference
    columns["observed_value"] = observed
    columns["distortion"] = distortion
    columns["absolute_distortion"] = np.abs(distortion)
    columns["valid"] = valid
    columns["undefined_reason"] = reason
    columns["reference_undefined_reason"] = reference_reason
    frame = pd.DataFrame(columns)
    for position, (name, value) in enumerate(base.items()):
        frame.insert(position, name, value)
    return _as_text(frame, TEXT_COLUMNS)


def _valid_values(draws: pd.DataFrame, id_columns: list[str]) -> pd.DataFrame:
    """Identifier columns plus the four values, emptied where not valid."""

    work = draws[id_columns].copy()
    valid = draws["valid"].to_numpy(dtype=bool)
    for column in VALUE_COLUMNS:
        work[column] = np.where(valid, draws[column].to_numpy(dtype=np.float64), np.nan)
    return work


def _cells_frame(draws: pd.DataFrame, keys: list[str], draw_floor: int) -> pd.DataFrame:
    """Mean over the valid draws of every model, policy, budget and metric."""

    unit = [
        "family_id",
        "task_id",
        "split_id",
        "split_index",
        *keys,
        "model_id",
        "policy_id",
        "budget",
        "metric_id",
    ]
    work = _valid_values(draws, unit)
    work["reference_value"] = draws["reference_value"].to_numpy(dtype=np.float64)
    cells = (
        work.groupby(unit, sort=True, dropna=False)
        .agg(
            reference_value=("reference_value", "first"),
            observed_value=("observed_value", "mean"),
            distortion=("distortion", "mean"),
            absolute_distortion=("absolute_distortion", "mean"),
            valid_draws=("distortion", "count"),
            planned_draws=("distortion", "size"),
        )
        .reset_index()
    )
    cells["meets_draw_floor"] = cells["valid_draws"] >= int(draw_floor)
    return cells


def _aggregate_frame(
    draws: pd.DataFrame,
    keys: list[str],
    draw_floor: int,
) -> pd.DataFrame:
    """Means in the order model, draw, split, task, family.

    Models with a valid value get equal weight within a draw; draws, splits
    and tasks follow as unweighted means of the defined values. No draw floor
    is applied; ``meets_draw_floor`` reports it at the split level.
    """

    unit = [
        "family_id",
        "task_id",
        "split_id",
        "split_index",
        *keys,
        "policy_id",
        "budget",
        "metric_id",
    ]
    values = list(VALUE_COLUMNS)
    work = _valid_values(draws, [*unit, "mask_repeat"])
    grouped = work.groupby([*unit, "mask_repeat"], sort=True, dropna=False)
    per_draw = grouped[values].mean()
    per_draw["valid_models"] = grouped["distortion"].count()
    per_draw = per_draw.reset_index()

    def level_frame(frame: pd.DataFrame, by: list[str], counts: dict[str, Any]) -> pd.DataFrame:
        return (
            frame.groupby(by, sort=True, dropna=False)
            .agg(**{name: (name, "mean") for name in values}, **counts)
            .reset_index()
        )

    split = level_frame(
        per_draw,
        unit,
        {
            "evaluable_draws": ("distortion", "count"),
            "planned_draws": ("distortion", "size"),
            "valid_models": ("valid_models", "max"),
        },
    )
    split["meets_draw_floor"] = split["evaluable_draws"] >= int(draw_floor)
    task_unit = [name for name in unit if name not in {"split_id", "split_index"}]
    task = level_frame(
        split,
        task_unit,
        {
            "evaluable_splits": ("distortion", "count"),
            "splits": ("distortion", "size"),
            "evaluable_draws": ("evaluable_draws", "sum"),
            "planned_draws": ("planned_draws", "sum"),
            "valid_models": ("valid_models", "max"),
        },
    )
    family_unit = [name for name in task_unit if name != "task_id"]
    family = level_frame(
        task,
        family_unit,
        {
            "evaluable_tasks": ("distortion", "count"),
            "tasks": ("distortion", "size"),
            "evaluable_splits": ("evaluable_splits", "sum"),
            "splits": ("splits", "sum"),
            "evaluable_draws": ("evaluable_draws", "sum"),
            "planned_draws": ("planned_draws", "sum"),
            "valid_models": ("valid_models", "max"),
        },
    )
    split.insert(0, "level", "split")
    task.insert(0, "level", "task")
    family.insert(0, "level", "family")
    ordered = [
        "level",
        *unit,
        *values,
        "valid_models",
        "evaluable_draws",
        "planned_draws",
        "meets_draw_floor",
        "evaluable_splits",
        "splits",
        "evaluable_tasks",
        "tasks",
    ]
    combined = pd.concat([split, task, family], ignore_index=True)
    combined = combined.reindex(columns=ordered)
    for column in ("split_index", "evaluable_splits", "splits", "evaluable_tasks", "tasks"):
        combined[column] = combined[column].astype("Int64")
    combined["meets_draw_floor"] = combined["meets_draw_floor"].astype("boolean")
    return _as_text(combined, TEXT_COLUMNS)


def _summary_means(
    evaluation: _Evaluation,
    cell_labels: np.ndarray,
    include: np.ndarray,
) -> dict[str, dict[str, float | None]]:
    """Per metric: model mean of the reference and the mean distortion.

    Order: models within a draw, draws within a cell (a policy or a policy and
    budget), then the cells. Only the draws marked in ``include`` count.
    """

    reference = evaluation.reference[None, :, :]
    valid = np.isfinite(evaluation.observed) & np.isfinite(reference)
    observed = np.where(valid, evaluation.observed, np.nan)
    distortion = observed - reference
    per_draw = {
        "observed": _nanmean(observed, axis=1),
        "distortion": _nanmean(distortion, axis=1),
        "absolute_distortion": _nanmean(np.abs(distortion), axis=1),
    }
    labels = sorted(set(cell_labels[include].tolist()))
    out: dict[str, dict[str, float | None]] = {}
    reference_mean = _nanmean(evaluation.reference, axis=0)
    for position, metric_id in enumerate(evaluation.metric_ids):
        item: dict[str, float | None] = {
            "reference": _optional(reference_mean[position])
        }
        for name, values in per_draw.items():
            cells = np.array(
                [
                    _nanmean(values[include & (cell_labels == label), position], axis=0)
                    for label in labels
                ],
                dtype=np.float64,
            )
            item[name] = _optional(_nanmean(cells, axis=0)) if len(cells) else None
        out[metric_id] = item
    return out


# ---------------------------------------------------------------- calibration
def _calibrate(
    method: str,
    validation_score: np.ndarray,
    y_validation: np.ndarray,
    evaluation_score: np.ndarray,
) -> tuple[np.ndarray | None, str | None]:
    """Evaluation scores under a calibration map fitted on validation only."""

    if method == "raw":
        return evaluation_score, None
    if len(np.unique(y_validation)) < 2:
        return None, "one_class_validation_labels"
    try:
        if method == "platt":
            from sklearn.linear_model import LogisticRegression

            platt = LogisticRegression(solver="lbfgs")
            platt.fit(validation_score.reshape(-1, 1), y_validation)
            return platt.predict_proba(evaluation_score.reshape(-1, 1))[:, 1], None
        if method == "isotonic":
            from sklearn.isotonic import IsotonicRegression

            isotonic = IsotonicRegression(out_of_bounds="clip")
            isotonic.fit(validation_score, y_validation)
            return np.clip(isotonic.predict(evaluation_score), 0.0, 1.0), None
    except Exception as exc:  # a failed fit is a result, not a crash
        return None, f"fit_failed:{type(exc).__name__}"
    raise ConfigError(f"unsupported calibration method: {method}")


def _topk_rank_overlap(
    raw_score: np.ndarray,
    calibrated_score: np.ndarray,
    budgets: tuple[float, ...],
) -> list[tuple[float, int, int, int, float | None]]:
    """Overlap of the top-k rows of two rankings, no policy involved.

    k = max(1, round(budget x rows)); rows are ranked by descending score and
    equal scores keep the evaluation row order.
    """

    rows = len(raw_score)
    raw_rank = np.argsort(-raw_score, kind="mergesort")
    rank = np.argsort(-calibrated_score, kind="mergesort")
    member = np.zeros(rows, dtype=bool)
    out: list[tuple[float, int, int, int, float | None]] = []
    for budget in budgets:
        k = min(rows, max(1, int(round(float(budget) * rows))))
        member[:] = False
        member[raw_rank[:k]] = True
        intersection = int(np.count_nonzero(member[rank[:k]]))
        union = 2 * k - intersection
        out.append(
            (
                float(budget),
                k,
                intersection,
                union,
                intersection / union if union else None,
            )
        )
    return out


def _policy_redraw(
    task_id: str,
    split_id: str,
    policy_score: np.ndarray,
    masks: pd.DataFrame,
    epsilon: float,
) -> pd.DataFrame:
    """Redraw every stored mask from another policy score, same seed.

    The propensity, the seed and the draw come from the functions the mask
    stage uses; with the raw policy score the redrawn mask is the stored one.
    """

    records: list[dict[str, Any]] = []
    for (policy_id, budget), group in masks.groupby(
        ["policy_id", "budget"], sort=True
    ):
        propensity = policy_propensity(
            str(policy_id), policy_score, float(budget), epsilon
        )
        for row in group.itertuples(index=False):
            if int(row.row_count) != len(policy_score):
                raise ConfigError(
                    f"Stored mask length differs from the evaluation rows: {row.mask_id}"
                )
            seed = _mask_seed(
                task_id,
                split_id,
                str(policy_id),
                float(budget),
                int(row.mask_repeat),
                PRIMARY_GENERATOR,
            )
            redrawn = _draw_mask(propensity, seed)
            stored = _unpack_mask(row.mask_bits_little, int(row.row_count))
            intersection = int(np.count_nonzero(stored & redrawn))
            union = int(np.count_nonzero(stored | redrawn))
            records.append(
                {
                    "policy_id": str(policy_id),
                    "budget": float(budget),
                    "mask_repeat": int(row.mask_repeat),
                    "mask_id": str(row.mask_id),
                    "mask_seed": int(seed),
                    "seed_equals_stored_seed": int(seed) == int(row.mask_seed),
                    "stored_selected_n": int(np.count_nonzero(stored)),
                    "redrawn_selected_n": int(np.count_nonzero(redrawn)),
                    "intersection_n": intersection,
                    "union_n": union,
                    "selection_jaccard": intersection / union if union else np.nan,
                }
            )
    return pd.DataFrame(records)


def _redraw_cells(draws: pd.DataFrame) -> pd.DataFrame:
    unit = [
        "family_id",
        "task_id",
        "split_id",
        "split_index",
        "calibration_method",
        "policy_id",
        "budget",
    ]
    return (
        draws.groupby(unit, sort=True, dropna=False)
        .agg(
            selection_jaccard=("selection_jaccard", "mean"),
            selection_jaccard_min=("selection_jaccard", "min"),
            selection_jaccard_max=("selection_jaccard", "max"),
            defined_draws=("selection_jaccard", "count"),
            planned_draws=("selection_jaccard", "size"),
            stored_selected_n_mean=("stored_selected_n", "mean"),
            redrawn_selected_n_mean=("redrawn_selected_n", "mean"),
        )
        .reset_index()
    )


def _calibration_aggregate(summary: pd.DataFrame) -> pd.DataFrame:
    values = [
        "ece10",
        "brier",
        "selection_jaccard_policy_redraw",
        "selection_jaccard_topk_rank",
    ]
    task = (
        summary.groupby(
            ["family_id", "task_id", "model_id", "calibration_method"],
            sort=True,
            dropna=False,
        )
        .agg(
            **{name: (name, "mean") for name in values},
            evaluable_splits=("ece10", "count"),
            splits=("ece10", "size"),
        )
        .reset_index()
    )
    family = (
        task.groupby(
            ["family_id", "model_id", "calibration_method"], sort=True, dropna=False
        )
        .agg(
            **{name: (name, "mean") for name in values},
            evaluable_tasks=("ece10", "count"),
            tasks=("ece10", "size"),
            evaluable_splits=("evaluable_splits", "sum"),
            splits=("splits", "sum"),
        )
        .reset_index()
    )
    task.insert(0, "level", "task")
    family.insert(0, "level", "family")
    combined = pd.concat([task, family], ignore_index=True).reindex(
        columns=[
            "level",
            "family_id",
            "task_id",
            "model_id",
            "calibration_method",
            *values,
            "evaluable_splits",
            "splits",
            "evaluable_tasks",
            "tasks",
        ]
    )
    for column in ("evaluable_tasks", "tasks"):
        combined[column] = combined[column].astype("Int64")
    return _as_text(combined, ("level", "task_id"))


CALIBRATION_DEFINITION = {
    "summary": (
        "One row per complete model cell (task, split, model) and method (raw, "
        "platt, isotonic), in the order of the status rows of the main run."
    ),
    "calibrators": (
        "Fitted on the validation partition only, applied to the evaluation "
        "scores of the same model. platt: logistic regression "
        "(scikit-learn LogisticRegression, solver lbfgs, default L2 penalty "
        "C=1) with the raw score as the single input. isotonic: scikit-learn "
        "IsotonicRegression with out_of_bounds='clip', output clipped to "
        "[0, 1]. A validation partition with one class gives not_evaluable "
        "(one_class_validation_labels)."
    ),
    "labels": (
        "Positive class as resolved by the stages of the main computation "
        "(registry rule with the three partitions of the split as reference). "
        "status_row_raw_values_equal tells whether the raw ece10 and brier of "
        "the cell equal the calibration status row of the main run (absolute "
        "difference at most 1e-12); it is empty when the main run holds no "
        "such row. A main run made by an earlier build has other raw "
        "values for A04-T1, whose status rows were scored against inverted "
        "labels."
    ),
    "ece10": (
        "Expected calibration error with ten equal-width bins, the function "
        "of the metric stage (bin = min(9, floor(10 x score)), empty bins "
        "ignored, weights = bin share of the evaluation rows)."
    ),
    "brier": "Mean squared difference between score and label on the evaluation rows.",
    "selection_jaccard_policy_redraw": (
        "Default selection overlap. For every stored primary mask of the "
        "task-split with a score-dependent policy (P2, P3, P4, P5) and a "
        "budget below 100% (1, 2, 5, 10, 20, 30, 50%; 20 draws each): the "
        "policy propensity is recomputed from the calibrated C1 evaluation "
        "score with the functions of the mask stage, the mask is redrawn with "
        "the seed of the stored mask, and the value is |stored AND redrawn| / "
        "|stored OR redrawn| (undefined when both are empty). The summary "
        "value is the mean over the 28 policy-budget cells of the mean over "
        "the defined draws. It depends on the calibration of the policy "
        "score model C1 only, so the nine model rows of a task-split carry "
        "the same value. P1 and the 100% budget are left out because their "
        "masks do not depend on the score; raw redraws the stored mask and "
        "gives 1."
    ),
    "selection_jaccard_topk_rank": (
        "Comparison value, no policy involved. For the model's own score: "
        "overlap |A AND B| / |A OR B| of the top-k evaluation rows of the raw "
        "ranking (A) and of the calibrated ranking (B), k = max(1, "
        "round(budget x rows)), budgets 5, 10, 20, 50%; ranking by descending "
        "score, equal scores in evaluation row order. The summary value is "
        "the mean over the four budgets."
    ),
    "seed_rule": (
        "No new seed: the redraw uses the registered seed of the stored mask "
        "(task, split, policy, budget, repeat, generator C1)."
    ),
    "aggregation": (
        "calibration_aggregate: unweighted mean over splits within a task, "
        "then over tasks within a family, per model and method."
    ),
}


STATUS_ROW_TOLERANCE = 1e-12


def _stored_raw_calibration(
    run: _MainRun,
) -> dict[tuple[str, str, str], tuple[float, float]] | None:
    """Raw ece10 and brier of the calibration status rows of the main run.

    None when the main run holds no such table (a track that ends before
    pipeline stage 11).
    """

    path = default_stage08_paths(run.root, run.protocol_root).calibration_path
    if not path.is_file():
        return None
    frame = pd.read_parquet(
        path,
        columns=["task_id", "split_id", "model_id", "calibration_method", "ece10", "brier"],
    )
    frame = frame[frame["calibration_method"].astype(str) == "raw"]
    return {
        (str(row.task_id), str(row.split_id), str(row.model_id)): (
            float(row.ece10) if row.ece10 is not None else float("nan"),
            float(row.brier) if row.brier is not None else float("nan"),
        )
        for row in frame.itertuples(index=False)
    }


def _equal_within_tolerance(left: float | None, right: float) -> bool:
    if left is None or not np.isfinite(left):
        return not np.isfinite(right)
    return bool(np.isfinite(right) and abs(float(left) - float(right)) <= STATUS_ROW_TOLERANCE)


def _run_calibration(
    context: OptionContext,
    *,
    tasks: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    run = _open_main_run(context)
    item_root = Path(context.item_root)
    cells = run.cells.sort_values(["task_id", "split_id", "model_id"], kind="mergesort")
    if tasks is not None:
        cells = cells[cells["task_id"].isin(tasks)]
    task_ids = sorted(cells["task_id"].astype(str).unique())
    non_full = [value for value in run.budgets if value < 1.0]
    progress = _Progress(context, len(task_ids), "task")
    summary_rows: list[dict[str, Any]] = []
    topk_rows: list[dict[str, Any]] = []
    redraw_frames: list[pd.DataFrame] = []
    not_available: list[dict[str, str]] = []
    stored_raw = _stored_raw_calibration(run)
    if stored_raw is None:
        not_available.append(
            {
                "part": "comparison with the calibration status rows",
                "reason": "the main run holds no calibration status rows (pipeline stage 11)",
            }
        )
    status_differences: dict[str, int] = {}
    seed_differences = 0
    raw_redraws = 0
    raw_redraws_identical = 0

    for task_id in task_ids:
        spec = run.specs[task_id]
        bundle = _mask_bundle(run, task_id)
        if bundle is None:
            not_available.append(
                {
                    "part": f"selection_jaccard_policy_redraw:{task_id}",
                    "reason": "the main run holds no mask bundle for the task",
                }
            )
        for split_id, split_index, model_ids in _split_cells(run, task_id):
            validation_ids, y_validation, evaluation_ids, y_evaluation = _load_targets(
                run.paths, spec, task_id, split_id
            )
            evaluation_scores = _load_predictions(
                run.paths, task_id, split_id, model_ids, evaluation_ids
            )
            calibrated: dict[str, dict[str, tuple[np.ndarray | None, str | None]]] = {}
            for model_id in model_ids:
                try:
                    validation_score = _load_validation_predictions(
                        run.paths, task_id, split_id, [model_id], validation_ids
                    )[model_id]
                except FileNotFoundError:
                    validation_score = None
                calibrated[model_id] = {}
                for method in CALIBRATION_METHODS:
                    if method != "raw" and validation_score is None:
                        calibrated[model_id][method] = (
                            None,
                            "validation_predictions_missing",
                        )
                    else:
                        calibrated[model_id][method] = _calibrate(
                            method,
                            validation_score,
                            y_validation,
                            evaluation_scores[model_id],
                        )

            # Default overlap: one value per task-split and method, from C1.
            redraw_value: dict[str, tuple[float | None, int]] = {}
            masks = (
                _stored_masks(bundle, split_id, SCORE_DEPENDENT_POLICY_IDS, non_full)
                if bundle is not None
                else None
            )
            for method in CALIBRATION_METHODS:
                policy_score = calibrated.get(PRIMARY_GENERATOR, {}).get(
                    method, (None, None)
                )[0]
                if masks is None:
                    redraw_value[method] = (None, 0)
                    continue
                if masks.empty or policy_score is None:
                    redraw_value[method] = (None, 0)
                    not_available.append(
                        {
                            "part": (
                                f"selection_jaccard_policy_redraw:{split_id}:{method}"
                            ),
                            "reason": (
                                "no stored score-dependent mask"
                                if masks.empty
                                else "no calibrated C1 policy score"
                            ),
                        }
                    )
                    continue
                draws = _policy_redraw(
                    task_id, split_id, policy_score, masks, run.epsilon
                )
                seed_differences += int((~draws["seed_equals_stored_seed"]).sum())
                if method == "raw":
                    raw_redraws += len(draws)
                    raw_redraws_identical += int(
                        (
                            (draws["intersection_n"] == draws["union_n"])
                            & (draws["stored_selected_n"] == draws["redrawn_selected_n"])
                        ).sum()
                    )
                cell_means = draws.groupby(["policy_id", "budget"], sort=True)[
                    "selection_jaccard"
                ].mean()
                redraw_value[method] = (
                    _optional(cell_means.mean()) if cell_means.notna().any() else None,
                    int(draws["selection_jaccard"].notna().sum()),
                )
                draws = draws.drop(columns=["seed_equals_stored_seed"])
                draws.insert(0, "calibration_method", method)
                draws.insert(0, "split_index", split_index)
                draws.insert(0, "split_id", split_id)
                draws.insert(0, "task_id", task_id)
                draws.insert(0, "family_id", spec.family_id)
                redraw_frames.append(draws)

            # Raw values of every cell against the status row of the main run.
            raw_equal: dict[str, bool | None] = {}
            for model_id in model_ids:
                stored = (
                    stored_raw.get((task_id, split_id, model_id))
                    if stored_raw is not None
                    else None
                )
                if stored is None:
                    raw_equal[model_id] = None
                    continue
                raw_score = evaluation_scores[model_id]
                raw_equal[model_id] = _equal_within_tolerance(
                    _ece10(y_evaluation, raw_score) if len(y_evaluation) else None,
                    stored[0],
                ) and _equal_within_tolerance(_brier(y_evaluation, raw_score), stored[1])
                if not raw_equal[model_id]:
                    status_differences[task_id] = status_differences.get(task_id, 0) + 1

            for model_id in model_ids:
                raw_score = evaluation_scores[model_id]
                for method in CALIBRATION_METHODS:
                    score, reason = calibrated[model_id][method]
                    topk_mean: float | None = None
                    if score is not None:
                        overlaps = _topk_rank_overlap(raw_score, score, TOPK_RANK_BUDGETS)
                        for budget, k, intersection, union, value in overlaps:
                            topk_rows.append(
                                {
                                    "family_id": spec.family_id,
                                    "task_id": task_id,
                                    "split_id": split_id,
                                    "split_index": split_index,
                                    "model_id": model_id,
                                    "calibration_method": method,
                                    "budget": budget,
                                    "selected_n": k,
                                    "intersection_n": intersection,
                                    "union_n": union,
                                    "selection_jaccard": value,
                                }
                            )
                        defined = [item[4] for item in overlaps if item[4] is not None]
                        topk_mean = float(np.mean(defined)) if defined else None
                    summary_rows.append(
                        {
                            "family_id": spec.family_id,
                            "task_id": task_id,
                            "split_id": split_id,
                            "split_index": split_index,
                            "model_id": model_id,
                            "calibration_method": method,
                            "fit_partition": "validation",
                            "validation_fit_labels_used": method != "raw",
                            "evaluation_fit_labels_used": False,
                            "ece10": (
                                _ece10(y_evaluation, score)
                                if score is not None and len(y_evaluation)
                                else None
                            ),
                            "brier": (
                                _brier(y_evaluation, score) if score is not None else None
                            ),
                            "selection_jaccard_policy_redraw": redraw_value[method][0],
                            "selection_jaccard_policy_redraw_draws": redraw_value[
                                method
                            ][1],
                            "selection_jaccard_topk_rank": topk_mean,
                            "status": (
                                STATUS_COMPLETE
                                if score is not None
                                else STATUS_NOT_EVALUABLE
                            ),
                            "undefined_reason": reason,
                            "evaluation_rows": int(len(y_evaluation)),
                            "validation_rows": int(len(y_validation)),
                            "status_row_raw_values_equal": raw_equal[model_id],
                        }
                    )
        progress.done(task_id)

    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        for column in (
            "ece10",
            "brier",
            "selection_jaccard_policy_redraw",
            "selection_jaccard_topk_rank",
        ):
            summary[column] = summary[column].astype("float64")
        summary["status_row_raw_values_equal"] = summary[
            "status_row_raw_values_equal"
        ].astype("boolean")
        summary = _as_text(summary, ("undefined_reason",))
    redraw_draws = (
        pd.concat(redraw_frames, ignore_index=True) if redraw_frames else pd.DataFrame()
    )
    tables = {
        "calibration_summary": _write_table(item_root, "calibration_summary", summary)
    }
    if not summary.empty:
        tables["calibration_topk_rank"] = _write_table(
            item_root, "calibration_topk_rank", pd.DataFrame(topk_rows)
        )
        tables["calibration_aggregate"] = _write_table(
            item_root, "calibration_aggregate", _calibration_aggregate(summary)
        )
    if not redraw_draws.empty:
        tables["calibration_policy_redraw_draws"] = _write_table(
            item_root, "calibration_policy_redraw_draws", redraw_draws
        )
        tables["calibration_policy_redraw_cells"] = _write_table(
            item_root, "calibration_policy_redraw_cells", _redraw_cells(redraw_draws)
        )
    notes = [
        f"raw redraw reproduced the stored mask in {raw_redraws_identical} of "
        f"{raw_redraws} draws",
        f"draws whose registered seed differs from the stored seed: {seed_differences}",
    ]
    if status_differences:
        notes.append(
            "raw ece10 or brier differ from the calibration status rows of the "
            "main run in "
            + ", ".join(
                f"{task_id} ({count} cells)"
                for task_id, count in sorted(status_differences.items())
            )
            + "; an earlier build scored the status rows of A04-T1 against "
            "inverted labels"
        )
    return {
        "status": "PASS",
        "rows": int(sum(table["rows"] for table in tables.values())),
        "tables": tables,
        "definition": CALIBRATION_DEFINITION,
        "inputs": run.inputs,
        "scope": {
            "tasks": task_ids,
            "task_splits": int(cells[["task_id", "split_id"]].drop_duplicates().shape[0]),
            "model_cells": int(len(cells)),
            "models": sorted(cells["model_id"].astype(str).unique().tolist()),
            "methods": list(CALIBRATION_METHODS),
            "policy_redraw_policies": list(SCORE_DEPENDENT_POLICY_IDS),
            "policy_redraw_budgets": non_full,
            "topk_rank_budgets": list(TOPK_RANK_BUDGETS),
        },
        "not_available": not_available,
        "notes": notes,
        "module_version": MODULE_VERSION,
    }


def run_calibration(context: OptionContext) -> dict[str, Any]:
    """Platt and isotonic calibration of every complete model cell."""

    return _run_calibration(context)


# ---------------------------------------------------------------- fairness
def _subgroup_labels(
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    group: str,
) -> tuple[np.ndarray, str, str | None]:
    """Subgroup of every evaluation row, as the status rows define it.

    A ``*_quartile`` group cuts the source column at the train quartiles; any
    other group uses the values of the column; a missing value is its own
    subgroup.
    """

    source = _resolve_column(train, group.replace("_quartile", ""))
    if group.endswith("_quartile"):
        edges = _quartile_edges(train[source])
        labels = _assign_quartile(evaluation[source], edges)
        return (
            labels.astype(str).to_numpy(dtype=object),
            "train",
            json.dumps([float(value) for value in edges]),
        )
    labels = (
        evaluation[source]
        .astype("object")
        .where(evaluation[source].notna(), "missing")
        .astype(str)
    )
    return labels.to_numpy(dtype=object), "registered_categorical", None


def _group_range_frame(
    base: dict[str, Any],
    draws: pd.DataFrame,
    evaluations: list[_Evaluation],
) -> pd.DataFrame:
    """Range (max - min) across the subgroups of one registered group.

    Per draw, model and metric, over the subgroups whose reference and
    observed values are both defined; undefined with fewer than two of them.
    """

    reference = np.stack([item.reference for item in evaluations])[:, None, :, :]
    observed = np.stack([item.observed for item in evaluations])
    reference = np.broadcast_to(reference, observed.shape)
    valid = np.isfinite(reference) & np.isfinite(observed)
    groups_valid = valid.sum(axis=0)
    defined = groups_valid >= 2

    def spread(values: np.ndarray) -> np.ndarray:
        high = np.where(valid, values, -np.inf).max(axis=0)
        low = np.where(valid, values, np.inf).min(axis=0)
        with np.errstate(invalid="ignore"):
            return np.where(defined, high - low, np.nan)

    with np.errstate(invalid="ignore"):
        distortion = observed - reference
    reference_range = spread(reference)
    observed_range = spread(observed)
    draw_count, model_count, metric_count = observed.shape[1:]
    per_draw = model_count * metric_count
    columns: dict[str, Any] = {
        name: np.repeat(draws[name].to_numpy(), per_draw) for name in draws.columns
    }
    columns["model_id"] = np.tile(
        np.repeat(np.asarray(evaluations[0].model_ids, dtype=object), metric_count),
        draw_count,
    )
    columns["metric_id"] = np.tile(
        np.asarray(evaluations[0].metric_ids, dtype=object), draw_count * model_count
    )
    columns["subgroups"] = len(evaluations)
    columns["subgroups_valid"] = groups_valid.ravel()
    columns["reference_range"] = reference_range.ravel()
    columns["observed_range"] = observed_range.ravel()
    columns["range_distortion"] = (observed_range - reference_range).ravel()
    columns["distortion_range"] = spread(distortion).ravel()
    columns["valid"] = defined.ravel()
    columns["undefined_reason"] = np.where(
        defined.ravel(), None, "fewer_than_two_valid_subgroups"
    )
    frame = pd.DataFrame(columns)
    for position, (name, value) in enumerate(base.items()):
        frame.insert(position, name, value)
    return _as_text(frame, TEXT_COLUMNS)


def _group_range_cells(draws: pd.DataFrame) -> pd.DataFrame:
    unit = [
        "family_id",
        "task_id",
        "split_id",
        "split_index",
        "registered_group",
        "model_id",
        "policy_id",
        "budget",
        "metric_id",
    ]
    return (
        draws.groupby(unit, sort=True, dropna=False)
        .agg(
            reference_range=("reference_range", "mean"),
            observed_range=("observed_range", "mean"),
            range_distortion=("range_distortion", "mean"),
            distortion_range=("distortion_range", "mean"),
            subgroups=("subgroups", "max"),
            valid_draws=("range_distortion", "count"),
            planned_draws=("range_distortion", "size"),
        )
        .reset_index()
    )


FAIRNESS_DEFINITION = {
    "summary": (
        "One row per task, split, registered group, subgroup value that "
        "occurs in the evaluation partition, and registered budget; the "
        "subgroups in the order of the status rows of the main run."
    ),
    "subgroups": (
        "As registered: A01-T1 age quartile; A03-T1 age quartile, sex; A06-T1 "
        "AGE quartile, SEX, MARRIAGE. Quartile edges come from the train "
        "partition; a missing value is its own subgroup."
    ),
    "measurement": (
        "For every subgroup, model, policy P1-P5, registered budget (1, 2, 5, "
        "10, 20, 30, 50 and 100%) and draw (20): the stored primary mask of "
        "the main run (policy score C1) is restricted to the subgroup rows. "
        "At 100% the main computation stores no physical mask (full-budget "
        "alias): every evaluation row is observed, the rows carry the mask "
        "identifier of the logical cell and the distortion is 0 by "
        "construction. reference = metric on all subgroup "
        "rows of the evaluation partition; observed = metric on the subgroup "
        "rows inside the mask; distortion = observed - reference. Metrics: "
        "AUPRC, recall and 10:1 cost utility at the operating threshold of "
        "the model (the stored validation-selected threshold of the main "
        "run), Brier score."
    ),
    "support": (
        "A reference value needs at least 30 subgroup rows and 5 rows of each "
        "class in the subgroup; an observed value needs in addition at least "
        "3 observed rows of each class in that mask. Values that fail a "
        "condition are not computed and carry the reason "
        "(subgroup_size_below_minimum, reference_class_support_below_minimum, "
        "observed_class_support_below_minimum). The thresholds are read from "
        "the registered support block."
    ),
    "group_range": (
        "Per registered group, draw, model and metric, over the subgroups with "
        "a valid value in that draw (at least two): reference_range and "
        "observed_range = max - min of the reference and of the observed "
        "values, range_distortion = observed_range - reference_range, "
        "distortion_range = max - min of the distortions."
    ),
    "summary_values": (
        "reference_<metric>: mean over the models of the subgroup reference. "
        "observed_, distortion_ and absolute_distortion_<metric>: mean over "
        "the models within a draw, over the valid draws within a policy, then "
        "over the five policies, for the budget of the row. evaluable_draws "
        "counts the masks of that budget that meet the observed support "
        "condition."
    ),
    "aggregation": (
        "fairness_cells: mean over the valid draws per model. "
        "fairness_aggregate: models within a draw, then draws, splits, tasks "
        "and families as unweighted means of the defined values; the floor of "
        "16 valid draws is reported (meets_draw_floor), not applied."
    ),
    "seed_rule": "No new seed: the masks are the stored masks of the main run.",
}


def _fairness_draws(
    bundle: pd.DataFrame | None,
    task_id: str,
    split_id: str,
    budgets: list[float],
    row_count: int,
    mask_repeats: int,
) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """Masks of one task-split, in policy, budget, repeat order.

    Budgets below 100%: the stored primary masks. 100%: the full-budget alias
    of the main computation, which stores no physical mask for it; every
    evaluation row is observed and the identifier is that of the logical cell.
    """

    records: list[tuple[str, str, float, int, np.ndarray]] = []
    if bundle is not None:
        stored = _stored_masks(
            bundle,
            split_id,
            FAIRNESS_POLICY_IDS,
            [value for value in budgets if float(value) < 1.0],
        )
        for row in stored.itertuples(index=False):
            records.append(
                (
                    str(row.mask_id),
                    str(row.policy_id),
                    float(row.budget),
                    int(row.mask_repeat),
                    _unpack_mask(row.mask_bits_little, int(row.row_count)),
                )
            )
        if any(float(value) == 1.0 for value in budgets):
            for policy_id in FAIRNESS_POLICY_IDS:
                for repeat in range(int(mask_repeats)):
                    records.append(
                        (
                            f"{task_id}|{split_id}|{PRIMARY_GENERATOR}|{policy_id}|"
                            f"{_normalise_budget(1.0)}|{repeat}",
                            policy_id,
                            1.0,
                            repeat,
                            np.ones(int(row_count), dtype=bool),
                        )
                    )
    records.sort(key=lambda record: (record[1], record[2], record[3]))
    draws = pd.DataFrame(
        {
            "mask_id": pd.Series([record[0] for record in records], dtype="object"),
            "policy_id": pd.Series([record[1] for record in records], dtype="object"),
            "budget": pd.Series([record[2] for record in records], dtype="float64"),
            "mask_repeat": pd.Series([record[3] for record in records], dtype="int64"),
        }
    )
    return draws, [record[4] for record in records]


def _run_fairness(
    context: OptionContext,
    *,
    tasks: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    run = _open_main_run(context)
    item_root = Path(context.item_root)
    support = run.extensions["fairness"]["support"]
    minimum_rows = int(support["evaluation_subgroup_n"])
    minimum_reference = int(support["reference_each_class"])
    minimum_observed = int(support["observed_each_class"])
    budgets = [float(value) for value in run.budgets]
    present = set(run.partition_manifest["task_id"].astype(str))
    task_ids = [
        task_id
        for task_id in FAIRNESS_GROUPS
        if task_id in present and (tasks is None or task_id in tasks)
    ]
    progress = _Progress(context, len(task_ids), "task")
    summary_rows: list[dict[str, Any]] = []
    draw_frames: list[pd.DataFrame] = []
    range_frames: list[pd.DataFrame] = []
    not_available: list[dict[str, str]] = []

    def observed_gate(positive: int, negative: int) -> str | None:
        if min(positive, negative) < minimum_observed:
            return "observed_class_support_below_minimum"
        return None

    for task_id in task_ids:
        spec = run.specs[task_id]
        bundle = _mask_bundle(run, task_id)
        if bundle is None:
            not_available.append(
                {
                    "part": f"observed values:{task_id}",
                    "reason": "the main run holds no mask bundle for the task",
                }
            )
        splits = (
            run.partition_manifest[run.partition_manifest["task_id"] == task_id][
                ["split_id", "split_index"]
            ]
            .drop_duplicates()
            .sort_values(["split_id"])
        )
        cells_by_split = {
            split_id: model_ids for split_id, _, model_ids in _split_cells(run, task_id)
        }
        for split in splits.itertuples(index=False):
            split_id = str(split.split_id)
            split_index = int(split.split_index)
            model_ids = cells_by_split.get(split_id, [])
            train = pd.read_parquet(_partition_path(run.paths, task_id, split_id, "train"))
            evaluation = pd.read_parquet(
                _partition_path(run.paths, task_id, split_id, "evaluation")
            )
            validation_ids, y_validation, evaluation_ids, y_evaluation = _load_targets(
                run.paths, spec, task_id, split_id
            )
            if evaluation["row_id"].astype(str).tolist() != evaluation_ids:
                raise ConfigError(f"Evaluation row order changed: {split_id}")
            scores = _load_predictions(
                run.paths, task_id, split_id, model_ids, evaluation_ids
            )
            thresholds = _operating_thresholds(
                run, task_id, split_id, model_ids, validation_ids, y_validation
            )
            draws, selections = _fairness_draws(
                bundle,
                task_id,
                split_id,
                budgets,
                len(evaluation_ids),
                run.mask_repeats,
            )
            policy_labels = draws["policy_id"].to_numpy(dtype=object)
            draw_budgets = draws["budget"].to_numpy(dtype=np.float64)
            for group in FAIRNESS_GROUPS[task_id]:
                labels, bin_fit_partition, bin_edges = _subgroup_labels(
                    train, evaluation, group
                )
                evaluations: list[_Evaluation] = []
                for value in sorted(set(labels.tolist())):
                    rows = labels == value
                    y_group = y_evaluation[rows]
                    total = int(len(y_group))
                    positive = int(y_group.sum())
                    negative = total - positive
                    if total < minimum_rows:
                        gate: str | None = "subgroup_size_below_minimum"
                    elif min(positive, negative) < minimum_reference:
                        gate = "reference_class_support_below_minimum"
                    else:
                        gate = None
                    result = _evaluate(
                        y_group,
                        {model_id: scores[model_id][rows] for model_id in model_ids},
                        thresholds,
                        [selection[rows] for selection in selections],
                        run.metric_specs,
                        reference_gate=gate,
                        observed_gate=observed_gate,
                    )
                    evaluations.append(result)
                    base = {
                        "family_id": spec.family_id,
                        "task_id": task_id,
                        "split_id": split_id,
                        "split_index": split_index,
                        "registered_group": group,
                        "subgroup_value": str(value),
                    }
                    frame = _long_frame(base, draws, result)
                    frame.insert(len(base), "evaluation_subgroup_n", total)
                    draw_frames.append(frame)
                    for budget in budgets:
                        include = draw_budgets == budget
                        planned = int(include.sum())
                        evaluable = (
                            int(
                                np.isfinite(result.observed[include])
                                .any(axis=(1, 2))
                                .sum()
                            )
                            if model_ids and planned
                            else 0
                        )
                        means = _summary_means(result, policy_labels, include)
                        if gate is not None:
                            status, reason = STATUS_NOT_EVALUABLE, "support_gate_failed"
                        elif evaluable == 0:
                            status, reason = (
                                STATUS_NOT_EVALUABLE,
                                "no_draw_meets_observed_support",
                            )
                        else:
                            status, reason = STATUS_COMPLETE, None
                        row: dict[str, Any] = {
                            **base,
                            "budget": budget,
                            "bin_fit_partition": bin_fit_partition,
                            "bin_edges_json": bin_edges,
                            "evaluation_subgroup_n": total,
                            "reference_positive_n": positive,
                            "reference_negative_n": negative,
                            "reference_support_pass": gate is None,
                            "reference_support_reason": gate,
                            "policies": ",".join(FAIRNESS_POLICY_IDS),
                            "models": len(model_ids),
                            "planned_draws": planned,
                            "evaluable_draws": evaluable,
                            "observed_subgroup_n_mean": (
                                float(result.selected_n[include].mean())
                                if planned
                                else None
                            ),
                        }
                        for metric_id, item in means.items():
                            row[f"reference_{metric_id}"] = item["reference"]
                            row[f"observed_{metric_id}"] = item["observed"]
                            row[f"distortion_{metric_id}"] = item["distortion"]
                            row[f"absolute_distortion_{metric_id}"] = item[
                                "absolute_distortion"
                            ]
                        row["status"] = status
                        row["undefined_reason"] = reason
                        summary_rows.append(row)
                if evaluations and len(draws) and model_ids:
                    range_frames.append(
                        _group_range_frame(
                            {
                                "family_id": spec.family_id,
                                "task_id": task_id,
                                "split_id": split_id,
                                "split_index": split_index,
                                "registered_group": group,
                            },
                            draws,
                            evaluations,
                        )
                    )
        progress.done(task_id)

    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        value_columns = [
            f"{prefix}_{metric_id}"
            for metric_id in run.metric_specs
            for prefix in ("reference", "observed", "distortion", "absolute_distortion")
        ]
        for column in [*value_columns, "observed_subgroup_n_mean"]:
            summary[column] = summary[column].astype("float64")
        summary = _as_text(
            summary, ("bin_edges_json", "reference_support_reason", "undefined_reason")
        )
    tables = {"fairness_summary": _write_table(item_root, "fairness_summary", summary)}
    keys = ["registered_group", "subgroup_value"]
    draws_all = (
        pd.concat(draw_frames, ignore_index=True) if draw_frames else pd.DataFrame()
    )
    if not draws_all.empty:
        tables["fairness_draws"] = _write_table(item_root, "fairness_draws", draws_all)
        tables["fairness_cells"] = _write_table(
            item_root, "fairness_cells", _cells_frame(draws_all, keys, run.draw_floor)
        )
        tables["fairness_aggregate"] = _write_table(
            item_root,
            "fairness_aggregate",
            _aggregate_frame(draws_all, keys, run.draw_floor),
        )
    if range_frames:
        ranges = pd.concat(range_frames, ignore_index=True)
        tables["fairness_group_range_draws"] = _write_table(
            item_root, "fairness_group_range_draws", ranges
        )
        tables["fairness_group_range"] = _write_table(
            item_root, "fairness_group_range", _group_range_cells(ranges)
        )
    return {
        "status": "PASS",
        "rows": int(sum(table["rows"] for table in tables.values())),
        "tables": tables,
        "definition": FAIRNESS_DEFINITION,
        "inputs": run.inputs,
        "scope": {
            "tasks": task_ids,
            "task_splits": (
                int(summary[["task_id", "split_id"]].drop_duplicates().shape[0])
                if not summary.empty
                else 0
            ),
            "registered_groups": {
                task_id: list(FAIRNESS_GROUPS[task_id]) for task_id in task_ids
            },
            "models": sorted(run.cells["model_id"].astype(str).unique().tolist()),
            "policies": list(FAIRNESS_POLICY_IDS),
            "budgets": budgets,
            "metrics": list(run.metric_specs),
            "support": {
                "evaluation_subgroup_n": minimum_rows,
                "reference_each_class": minimum_reference,
                "observed_each_class": minimum_observed,
            },
        },
        "not_available": not_available,
        "notes": [],
        "module_version": MODULE_VERSION,
    }


def run_fairness(context: OptionContext) -> dict[str, Any]:
    """Subgroup measurement on the three tasks with demographic attributes."""

    return _run_fairness(context)


# ---------------------------------------------------------------- dedup
def _duplicate_keep_mask(
    frame: pd.DataFrame,
    feature_columns: list[str],
    target: str,
) -> tuple[np.ndarray, dict[str, int]]:
    """Rows kept by the duplicate rule of the status rows, and its counts.

    Rows with the same model inputs and the same target value are duplicates;
    the smallest row id of each such set stays. Rows with equal inputs and
    different target values are never merged. Hashing goes through the
    function of the counting code, in row chunks to bound memory.
    """

    if len(frame) == 0:
        return np.zeros(0, dtype=bool), {
            "input_rows": 0,
            "dedup_rows": 0,
            "removed_exact_xy_duplicates": 0,
            "conflicting_x_groups_preserved": 0,
        }
    hashes = pd.concat(
        [
            _row_hash_frame(
                frame.iloc[start : start + HASH_CHUNK_ROWS], feature_columns, target
            )
            for start in range(0, len(frame), HASH_CHUNK_ROWS)
        ],
        ignore_index=True,
    )
    representatives = hashes.groupby("xy_hash", sort=True)["row_id"].min()
    keep = hashes["row_id"].isin(representatives).to_numpy(dtype=bool)
    if int(keep.sum()) != len(representatives):
        raise ConfigError("Row ids are not unique within the partition")
    labels_per_x = (
        hashes.assign(y=frame[target].to_numpy()).groupby("x_hash")["y"].nunique()
    )
    return keep, {
        "input_rows": int(len(frame)),
        "dedup_rows": int(len(representatives)),
        "removed_exact_xy_duplicates": int(len(frame) - len(representatives)),
        "conflicting_x_groups_preserved": int((labels_per_x > 1).sum()),
    }


DEDUP_STEPS = (1, 2)


@dataclass
class _DedupSplit:
    """The three partitions of one task-split under the duplicate rule."""

    spec: DatasetSpec
    split_id: str
    split_index: int
    row_ids: dict[str, list[str]]
    labels: dict[str, np.ndarray]
    keep: dict[str, np.ndarray]
    counts: dict[str, dict[str, Any]]
    files: dict[str, Path]
    labels_stable: bool

    @property
    def base(self) -> dict[str, Any]:
        return {
            "family_id": self.spec.family_id,
            "task_id": self.spec.task_id,
            "split_id": self.split_id,
            "split_index": self.split_index,
        }

    def kept_labels(self, partition: str) -> np.ndarray:
        return self.labels[partition][self.keep[partition]]

    def kept_row_ids(self, partition: str) -> list[str]:
        return [
            row_id
            for row_id, kept in zip(self.row_ids[partition], self.keep[partition])
            if kept
        ]


def _deduplicate_split(
    run: _MainRun,
    spec: DatasetSpec,
    split_id: str,
    split_index: int,
    copy_root: Path | None,
) -> _DedupSplit:
    """Apply the duplicate rule to the three partitions of a task-split.

    Every partition is read once. With ``copy_root`` the deduplicated
    partitions are written there for the fitting functions; a partition
    without duplicates is read from the main run instead.
    """

    task_id = spec.task_id
    partitions = ("train", "validation", "evaluation")
    targets = {
        partition: pd.read_parquet(
            _partition_path(run.paths, task_id, split_id, partition),
            columns=[spec.target],
        )[spec.target]
        for partition in partitions
    }
    reference_y = pd.concat([targets[name] for name in partitions], ignore_index=True)
    split = _DedupSplit(
        spec=spec,
        split_id=split_id,
        split_index=split_index,
        row_ids={},
        labels={},
        keep={},
        counts={},
        files={},
        labels_stable=True,
    )
    for partition in partitions:
        source = _partition_path(run.paths, task_id, split_id, partition)
        frame = pd.read_parquet(source)
        keep, counts = _duplicate_keep_mask(
            frame, _feature_columns(frame, spec), spec.target
        )
        labels = _binary_target(frame[spec.target], spec, reference_y).to_numpy(
            dtype=np.int8
        )
        row_ids = frame["row_id"].astype(str)
        split.keep[partition] = keep
        split.labels[partition] = labels
        split.row_ids[partition] = row_ids.tolist()
        split.counts[partition] = {
            **counts,
            "positive_n": int(labels.sum()),
            "dedup_positive_n": int(labels[keep].sum()),
            "kept_row_id_sha256": _row_id_hash(row_ids[keep]),
        }
        if copy_root is not None:
            if keep.all():
                split.files[partition] = source
            else:
                split.files[partition] = copy_root / f"{partition}.parquet"
                atomic_write_parquet(split.files[partition], frame.loc[keep])
        del frame
    # The fitting functions resolve the positive class from the partition
    # files they are given; it must be the class the main run used.
    kept_targets = {name: targets[name][split.keep[name]] for name in partitions}
    kept_reference = pd.concat(
        [kept_targets[name] for name in partitions], ignore_index=True
    )
    split.labels_stable = all(
        np.array_equal(
            _binary_target(kept_targets[name], spec, kept_reference).to_numpy(
                dtype=np.int8
            ),
            split.kept_labels(name),
        )
        for name in partitions
    )
    return split


def _main_draws(run: _MainRun, task_id: str, split_id: str) -> pd.DataFrame | None:
    """Stored draw-level values of the main run (all evaluation rows)."""

    path = (
        derived_stage_root(run.root, 5)
        / "metric_long"
        / task_id
        / f"{_split_dir_name(split_id)}.parquet"
    )
    if not path.is_file():
        return None
    frame = pd.read_parquet(
        path,
        columns=[
            "task_id",
            "split_id",
            "split_index",
            "mask_scope",
            "policy_id",
            "budget",
            "mask_repeat",
            "model_id",
            "metric_id",
            "reference_metric_value",
            "observed_metric_value",
            "reference_metric_valid",
            "observed_metric_valid",
        ],
    )
    frame = frame[
        frame["mask_scope"].eq(PRIMARY_MASK_SCOPE)
        & frame["metric_id"].isin(list(run.metric_specs))
    ]
    reference = pd.to_numeric(frame["reference_metric_value"], errors="coerce")
    observed = pd.to_numeric(frame["observed_metric_value"], errors="coerce")
    valid = (
        frame["reference_metric_valid"].fillna(False).astype(bool)
        & frame["observed_metric_valid"].fillna(False).astype(bool)
        & reference.notna()
        & observed.notna()
    )
    distortion = (observed - reference).where(valid)
    return pd.DataFrame(
        {
            "family_id": run.specs[task_id].family_id,
            "task_id": frame["task_id"].astype(str).to_numpy(),
            "split_id": frame["split_id"].astype(str).to_numpy(),
            "split_index": frame["split_index"].to_numpy(),
            "step": STEP_ALL_ROWS,
            "model_id": frame["model_id"].astype(str).to_numpy(),
            "policy_id": frame["policy_id"].astype(str).to_numpy(),
            "budget": frame["budget"].to_numpy(dtype=np.float64),
            "mask_repeat": frame["mask_repeat"].to_numpy(),
            "metric_id": frame["metric_id"].astype(str).to_numpy(),
            "reference_value": reference.to_numpy(dtype=np.float64),
            "observed_value": observed.to_numpy(dtype=np.float64),
            "distortion": distortion.to_numpy(dtype=np.float64),
            "absolute_distortion": distortion.abs().to_numpy(dtype=np.float64),
            "valid": valid.to_numpy(dtype=bool),
        }
    )


def _frame_summary(
    draws: pd.DataFrame | None,
    metric_ids: list[str],
) -> dict[str, dict[str, float | None]]:
    """Summary values of the draws of one task-split and step.

    Reference: mean over the models. Absolute distortion: models within a
    draw, draws within a policy-budget cell, then the cells with a budget
    below 100%.
    """

    out: dict[str, dict[str, float | None]] = {
        metric_id: {"reference": None, "absolute_distortion": None}
        for metric_id in metric_ids
    }
    if draws is None or draws.empty:
        return out
    reference = (
        draws.groupby(["metric_id", "model_id"], sort=True)["reference_value"]
        .first()
        .groupby(level="metric_id")
        .mean()
    )
    partial = draws[draws["budget"] < 1.0]
    cells = (
        partial["absolute_distortion"]
        .where(partial["valid"])
        .groupby(
            [
                partial["metric_id"],
                partial["policy_id"],
                partial["budget"],
                partial["mask_repeat"],
            ],
            sort=True,
        )
        .mean()
        .groupby(level=["metric_id", "policy_id", "budget"])
        .mean()
        .groupby(level="metric_id")
        .mean()
    )
    for metric_id in metric_ids:
        if metric_id in reference.index and pd.notna(reference[metric_id]):
            out[metric_id]["reference"] = float(reference[metric_id])
        if metric_id in cells.index and pd.notna(cells[metric_id]):
            out[metric_id]["absolute_distortion"] = float(cells[metric_id])
    return out


def _evaluate_stored_predictions(
    run: _MainRun,
    split: _DedupSplit,
    bundle: pd.DataFrame,
    model_ids: list[str],
) -> pd.DataFrame:
    """Step 1: stored predictions and masks on the remaining evaluation rows."""

    task_id = split.spec.task_id
    kept = split.keep["evaluation"]
    scores = _load_predictions(
        run.paths, task_id, split.split_id, model_ids, split.row_ids["evaluation"]
    )
    thresholds = _operating_thresholds(
        run,
        task_id,
        split.split_id,
        model_ids,
        split.row_ids["validation"],
        split.labels["validation"],
    )
    index_rows = run.mask_index[
        run.mask_index["task_id"].eq(task_id)
        & run.mask_index["split_id"].eq(split.split_id)
        & run.mask_index["mask_scope"].eq(PRIMARY_MASK_SCOPE)
    ].sort_values(["policy_id", "budget", "mask_repeat"], kind="mergesort")
    bits = bundle[bundle["split_id"].eq(split.split_id)].set_index("mask_id")[
        "mask_bits_little"
    ]
    selections: list[np.ndarray | None] = [
        None
        if bool(row.is_logical_alias)
        else _unpack_mask(bits[str(row.mask_id)], int(row.row_count))[kept]
        for row in index_rows.itertuples(index=False)
    ]
    result = _evaluate(
        split.kept_labels("evaluation"),
        {model_id: scores[model_id][kept] for model_id in model_ids},
        thresholds,
        selections,
        run.metric_specs,
    )
    return _long_frame(
        {**split.base, "step": STEP_STORED},
        index_rows[["mask_id", "policy_id", "budget", "mask_repeat"]],
        result,
    )


@dataclass(frozen=True)
class _RefitSetup:
    """What the refit of step 2 needs besides the partitions."""

    item_root: Path
    root: Path
    stage03_paths: Stage03Paths
    models: dict[str, ModelSpec]
    raw_models: dict[str, dict[str, Any]]
    cuda: dict[str, Any]
    checkpoint_root: Path | None


@contextmanager
def _checkpoint_environment(checkpoint_root: Path | None) -> Iterator[None]:
    """Point the checkpoint lookup of the prediction stage at a folder."""

    if checkpoint_root is None:
        yield
        return
    name = "SLMR_CHECKPOINT_ROOT"
    previous = os.environ.get(name)
    os.environ[name] = str(checkpoint_root)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


def _refit_unavailable_reason(
    setup: _RefitSetup,
    model: ModelSpec,
    planned_lane: str,
) -> tuple[str | None, Path | None, str | None]:
    """Why a model cannot be fitted here, by the rules of the prediction stage.

    Returns (reason, checkpoint path, device); the reason is ``None`` when the
    model can be fitted. A foundation model keeps its planned device lane; a
    lane this machine does not have falls to the first CUDA device.
    """

    installed = _installed_version(model.package)
    if installed != model.requested_version:
        return (
            f"package_version_mismatch:{model.package} installed={installed} "
            f"requested={model.requested_version}",
            None,
            None,
        )
    if model.model_id not in FOUNDATION_MODEL_IDS:
        return None, None, "cpu"
    with _checkpoint_environment(setup.checkpoint_root):
        checkpoint = _checkpoint_probe(setup.stage03_paths, model)
        if checkpoint["checkpoint_status_detail"]:
            return str(checkpoint["checkpoint_status_detail"]), None, None
        devices = list(setup.cuda["cuda_devices"])
        lane = planned_lane
        if lane.startswith("cuda") and lane not in devices and devices:
            lane = devices[0]
        device, detail, _ = _actual_device(
            setup.stage03_paths, model, lane, setup.cuda
        )
    if detail or device is None:
        return str(detail or "device_unavailable"), None, None
    return None, Path(checkpoint["checkpoint_path"]), str(device)


def _refit_plan(
    run: _MainRun,
    setup: _RefitSetup,
    spec: DatasetSpec,
    split_id: str,
    cells: dict[str, dict[str, Any]],
    partition_sha256: dict[str, str],
) -> dict[str, dict[str, Any]]:
    """Per model: output files, whether they can be reused, or why not fitted."""

    plans: dict[str, dict[str, Any]] = {}
    split_dir = _split_dir_name(split_id)
    for model_id, cell in cells.items():
        model = setup.models[model_id]
        prediction = (
            setup.root / "predictions" / spec.task_id / split_dir / f"{model_id}.parquet"
        )
        plan: dict[str, Any] = {
            "prediction": prediction,
            "validation": setup.root
            / "validation_predictions"
            / spec.task_id
            / split_dir
            / f"{model_id}.parquet",
            "record": prediction.with_suffix(".refit.json"),
            # What a stored refit prediction depends on.
            "identity": sha256_json(
                {
                    "module_version": MODULE_VERSION,
                    "task_id": spec.task_id,
                    "split_id": split_id,
                    "target": spec.target,
                    "excluded_columns": list(spec.exclude_columns),
                    "main_partition_sha256": partition_sha256,
                    "model": setup.raw_models[model_id],
                    "model_seed": _model_seed(spec.task_id, split_id, model_id),
                    "installed_version": _installed_version(model.package),
                }
            ),
            "reusable": False,
            "reason": None,
            "checkpoint_path": None,
            "device": None,
        }
        files = (plan["prediction"], plan["validation"], plan["record"])
        if all(path.is_file() for path in files):
            try:
                record = json.loads(plan["record"].read_text(encoding="utf-8"))
            except (OSError, ValueError):
                record = {}
            plan["reusable"] = bool(
                record.get("identity_sha256") == plan["identity"]
                and record.get("prediction_sha256") == sha256_file(plan["prediction"])
                and record.get("validation_prediction_sha256")
                == sha256_file(plan["validation"])
            )
        if not plan["reusable"]:
            plan["reason"], plan["checkpoint_path"], plan["device"] = (
                _refit_unavailable_reason(
                    setup, model, str(cell.get("planned_device_lane", "cpu"))
                )
            )
        plans[model_id] = plan
    return plans


def _fit_refit_cell(
    setup: _RefitSetup,
    plan: dict[str, Any],
    model: ModelSpec,
    split: _DedupSplit,
    cell: dict[str, Any],
) -> None:
    """Fit one model on the deduplicated train partition and store its scores.

    The fitting and prediction functions are the ones the prediction stage
    calls; the files go to the item folder.
    """

    started = time.monotonic()
    if model.model_id in FOUNDATION_MODEL_IDS:
        predictions, validation_predictions = _fit_predict_foundation(
            model,
            split.spec,
            split.files,
            cell,
            plan["checkpoint_path"],
            str(plan["device"]),
            setup.stage03_paths.resource_config_path,
            setup.stage03_paths.log_path,
        )
    else:
        predictions, validation_predictions = _fit_predict_classical(
            model,
            split.spec,
            split.files,
            cell,
            setup.stage03_paths.resource_config_path,
        )
    for frame, partition in (
        (predictions, "evaluation"),
        (validation_predictions, "validation"),
    ):
        expected = split.kept_row_ids(partition)
        check = validate_prediction_frame(
            frame, expected_rows=len(expected), expected_row_ids=expected
        )
        if check["row_id_mismatch"]:
            raise ConfigError(f"Prediction validation failed ({partition}): {check}")
    atomic_write_parquet(plan["prediction"], predictions[list(PREDICTION_COLUMNS)])
    atomic_write_parquet(
        plan["validation"], validation_predictions[list(PREDICTION_COLUMNS)]
    )
    atomic_write_json(
        plan["record"],
        {
            "identity_sha256": plan["identity"],
            "prediction_sha256": sha256_file(plan["prediction"]),
            "validation_prediction_sha256": sha256_file(plan["validation"]),
            "fit_seconds": round(time.monotonic() - started, 3),
            "generated_at_utc": _utc_now(),
        },
    )


def _measure_refit(
    run: _MainRun,
    split: _DedupSplit,
    plans: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, float]]:
    """Step 2 measurement: thresholds, policy, masks and metric values.

    ``plans`` holds the models with refitted predictions; C1 must be among
    them because its evaluation score is the policy score.
    """

    task_id = split.spec.task_id
    evaluation_ids = split.kept_row_ids("evaluation")
    validation_ids = split.kept_row_ids("validation")
    y_evaluation = split.kept_labels("evaluation")
    y_validation = split.kept_labels("validation")
    scores: dict[str, np.ndarray] = {}
    thresholds: dict[str, float] = {}
    for model_id, plan in plans.items():
        prediction = pd.read_parquet(plan["prediction"], columns=["row_id", "y_score"])
        validation = pd.read_parquet(plan["validation"], columns=["row_id", "y_score"])
        if (
            prediction["row_id"].astype(str).tolist() != evaluation_ids
            or validation["row_id"].astype(str).tolist() != validation_ids
        ):
            raise ConfigError(
                "Stored refit predictions do not match the deduplicated rows of "
                f"{split.split_id} {model_id}; remove the step2 folder of the item"
            )
        scores[model_id] = np.clip(
            prediction["y_score"].astype(float).to_numpy(), 0.0, 1.0
        )
        thresholds[model_id] = float(
            _best_validation_threshold(
                y_validation,
                np.clip(validation["y_score"].astype(float).to_numpy(), 0.0, 1.0),
            )["deployment_threshold"]
        )
    policy_score = scores[PRIMARY_GENERATOR]
    rows = len(policy_score)
    selections: list[np.ndarray | None] = []
    mask_records: list[dict[str, Any]] = []
    for policy_id in PRIMARY_POLICY_IDS:
        for budget in run.budgets:
            full = float(budget) == 1.0
            propensity = (
                np.ones(rows, dtype=np.float32)
                if full
                else policy_propensity(policy_id, policy_score, budget, run.epsilon)
            )
            for repeat in range(run.mask_repeats):
                seed, seed_text = _item_mask_seed(
                    DEDUP_ITEM, task_id, split.split_id, policy_id, budget, repeat
                )
                selected = (
                    np.ones(rows, dtype=bool) if full else _draw_mask(propensity, seed)
                )
                selections.append(None if full else selected)
                selected_n = int(selected.sum())
                positive = int(y_evaluation[selected].sum())
                mask_records.append(
                    {
                        **split.base,
                        "mask_id": (
                            f"{task_id}|{split.split_id}|{PRIMARY_GENERATOR}|{policy_id}|"
                            f"{_normalise_budget(budget)}|{repeat}|{DEDUP_ITEM}"
                        ),
                        "policy_id": policy_id,
                        "budget": float(budget),
                        "mask_repeat": repeat,
                        "mask_seed": int(seed),
                        "mask_seed_text": seed_text,
                        "is_logical_alias": full,
                        "row_count": rows,
                        "expected_budget": float(propensity.mean()),
                        "realized_budget": float(selected_n / rows),
                        "selected_n": selected_n,
                        "observed_positive_n": positive,
                        "observed_negative_n": selected_n - positive,
                        "mask_sha256": _hash_bytes(_pack_mask(selected)),
                    }
                )
    result = _evaluate(y_evaluation, scores, thresholds, selections, run.metric_specs)
    draws = _long_frame(
        {**split.base, "step": STEP_REFIT},
        pd.DataFrame(mask_records)[["mask_id", "policy_id", "budget", "mask_repeat"]],
        result,
    )
    return draws, mask_records, thresholds


DEDUP_DEFINITION = {
    "summary": (
        "One row per task, split and partition (train, validation, "
        "evaluation), in the order of the status rows of the main run. The "
        "duplicate counts are computed by the rule of those rows; the result "
        "columns sit on the evaluation row."
    ),
    "duplicate_rule": (
        "Within one partition, rows with identical model inputs X and "
        "identical target value are duplicates; the row with the smallest row "
        "id stays. Rows with identical X and different target values are "
        "never merged. X is the set of model input columns (all columns "
        "except row id, partition, target and the excluded columns). Rows "
        "are compared through the 64-bit row hash of the counting code. "
        "Duplicates across partitions are not removed."
    ),
    "step1_stored_predictions": (
        "The stored predictions and the stored operating thresholds of the "
        "main run are evaluated on the evaluation rows that remain. Every "
        "stored primary mask (P1-P5, budgets 1-100%, 20 draws, policy score "
        "C1) is restricted to those rows. reference = metric on the remaining "
        "rows, observed = metric on the remaining rows inside the mask, "
        "distortion = observed - reference; at 100% the observed value is the "
        "reference."
    ),
    "step2_refit": (
        "Duplicates are removed from the train, validation and evaluation "
        "partition; every model is fitted again on the deduplicated train "
        "partition with the fitting functions and the model seed of the main "
        "computation, and predicts the deduplicated validation and evaluation "
        "partitions. The operating threshold is selected again on the "
        "deduplicated validation partition (10:1 utility, same grid rule). "
        "The policy propensities are computed from the refitted C1 evaluation "
        "score on the deduplicated evaluation rows (P1-P5, budgets 1-100%, 20 "
        "draws; 100% is the full mask) and new masks are drawn. Reference, "
        "observed value and distortion as in step 1."
    ),
    "repeated_analysis": (
        "The repetition covers the measurement of the four representative "
        "metrics (AUPRC, recall and 10:1 cost utility at the operating "
        "threshold, Brier score) with reference value, observed value, "
        "distortion and validity. Model selection, threshold regret, "
        "stability, corrections and inference are not repeated."
    ),
    "seed_rule": (
        "Step 1 uses the stored masks. Step 2 masks: unsigned 32-bit "
        "big-endian value of the first four SHA-256 bytes of "
        f"'{SEED_PREFIX}|task|split|policy|budget|repeat|dedup' (budget with "
        "12 significant digits), i.e. the seed rule of the main masks "
        "(docs/REPRODUCIBILITY.md), with the same run identifier and the "
        "item name appended. Model seeds are the registered seeds of the "
        "main run."
    ),
    "summary_values": (
        "reference_<metric>_<step>: mean over the models. "
        "absolute_distortion_<metric>_<step>: models within a draw, draws "
        "within a policy-budget cell, then the 35 cells with a budget below "
        "100%. Steps: all_rows (stored values of the main run), step1, step2."
    ),
    "aggregation": (
        "dedup_cells: mean over the valid draws per model. dedup_aggregate: "
        "models within a draw, then draws, splits, tasks and families as "
        "unweighted means of the defined values; the floor of 16 valid draws "
        "is reported (meets_draw_floor), not applied."
    ),
    "foundation_models": (
        "F1 and F2 go through the fitting function, checkpoint check and "
        "device rule of the prediction stage. A model whose package, "
        "checkpoint or device is missing is listed under not_available and "
        "the step 2 values cover the remaining models."
    ),
    "refit_reuse": (
        "Both steps always run. Refitted predictions stay in the item folder "
        "and a later call takes them from there."
    ),
}

DEDUP_RULE = "one_deterministic_representative_per_exact_X_y_never_collapse_conflicting_X"


def _run_dedup(
    context: OptionContext,
    *,
    tasks: tuple[str, ...] | None = None,
    steps: tuple[int, ...] | None = None,
    model_ids: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    run = _open_main_run(context)
    item_root = Path(context.item_root)
    steps = DEDUP_STEPS if steps is None else tuple(steps)
    refit_requested = 2 in steps
    manifest = run.partition_manifest[
        run.partition_manifest["task_id"].isin(DEDUP_TASKS)
    ].sort_values(["task_id", "split_id", "partition"], kind="mergesort")
    if tasks is not None:
        manifest = manifest[manifest["task_id"].isin(tasks)]
    split_keys = [
        (str(row.task_id), str(row.split_id), int(row.split_index))
        for row in manifest[["task_id", "split_id", "split_index"]]
        .drop_duplicates()
        .itertuples(index=False)
    ]
    setup = _RefitSetup(
        item_root=item_root,
        root=item_root / "step2",
        stage03_paths=replace(
            default_stage03_paths(run.root, run.protocol_root),
            log_path=item_root / "step2" / "logs" / "foundation_fit.log",
        ),
        models={
            model.model_id: model for model in load_model_registry(run.protocol_root)
        },
        raw_models=_raw_model_configs(run.protocol_root),
        cuda=_cuda_inventory() if refit_requested else {"cuda_devices": []},
        checkpoint_root=(
            Path(context.checkpoint_root)
            if context.checkpoint_root is not None
            else None
        ),
    )
    progress = _Progress(context, len(split_keys), "task-split")
    metric_ids = list(run.metric_specs)
    not_available: list[dict[str, str]] = []
    summary_rows: list[dict[str, Any]] = []
    draw_frames: list[pd.DataFrame] = []
    main_frames: list[pd.DataFrame] = []
    refit_rows: list[dict[str, Any]] = []
    refit_mask_rows: list[dict[str, Any]] = []
    fitted_cells = 0
    reused_cells = 0
    bundle_task: str | None = None
    bundle: pd.DataFrame | None = None
    for step, name in ((1, "step1"), (2, "step2")):
        if step not in steps:
            not_available.append(
                {"part": name, "reason": f"step {step} was not requested"}
            )

    for task_id, split_id, split_index in split_keys:
        spec = run.specs[task_id]
        label = f"{task_id} {split_id}"
        cells = {
            str(row["model_id"]): row
            for row in run.cells[
                run.cells["task_id"].eq(task_id) & run.cells["split_id"].eq(split_id)
            ].to_dict("records")
        }
        stored_model_ids = sorted(cells)
        plans: dict[str, dict[str, Any]] = {}
        if refit_requested:
            split_manifest = manifest[
                manifest["task_id"].eq(task_id) & manifest["split_id"].eq(split_id)
            ]
            plans = _refit_plan(
                run,
                setup,
                spec,
                split_id,
                {
                    model_id: cells[model_id]
                    for model_id in setup.models
                    if model_id in cells
                    and (model_ids is None or model_id in model_ids)
                },
                {
                    str(row.partition): str(row.sha256)
                    for row in split_manifest.itertuples(index=False)
                },
            )
        # Deduplicated partition files are written only when a model is fitted.
        copy_root = setup.root / "partitions" / task_id / _split_dir_name(split_id)
        fits_pending = any(
            not plan["reusable"] and plan["reason"] is None for plan in plans.values()
        )
        split = _deduplicate_split(
            run, spec, split_id, split_index, copy_root if fits_pending else None
        )

        main_draws = _main_draws(run, task_id, split_id)
        if main_draws is None:
            not_available.append(
                {
                    "part": f"all_rows comparison:{split_id}",
                    "reason": "the main run holds no metric table for the task-split",
                }
            )
        else:
            main_frames.append(main_draws)

        step1_draws: pd.DataFrame | None = None
        if 1 in steps and stored_model_ids:
            if bundle_task != task_id:
                bundle_task, bundle = task_id, _mask_bundle(run, task_id)
            if bundle is None or run.mask_index is None:
                not_available.append(
                    {
                        "part": f"step1:{split_id}",
                        "reason": "the main run holds no masks for the task-split",
                    }
                )
            else:
                step1_draws = _evaluate_stored_predictions(
                    run, split, bundle, stored_model_ids
                )
                draw_frames.append(step1_draws)

        step2_draws: pd.DataFrame | None = None
        refitted: dict[str, dict[str, Any]] = {}
        if refit_requested and not split.labels_stable:
            not_available.append(
                {
                    "part": f"step2:{split_id}",
                    "reason": (
                        "the positive class resolves differently on the "
                        "deduplicated partitions"
                    ),
                }
            )
        elif refit_requested:
            records: dict[str, dict[str, Any]] = {}
            for position, (model_id, plan) in enumerate(plans.items(), start=1):
                reason = plan["reason"]
                if plan["reusable"]:
                    reused_cells += 1
                elif reason is None:
                    started = time.monotonic()
                    try:
                        _fit_refit_cell(
                            setup, plan, setup.models[model_id], split, cells[model_id]
                        )
                        fitted_cells += 1
                        progress.note(
                            f"{label} | refit {position}/{len(plans)} {model_id} | "
                            f"{time.monotonic() - started:.1f}s"
                        )
                    except Exception as exc:  # one cell must not stop the item
                        reason = f"fit_failed:{type(exc).__name__}:{exc}"
                if reason is None:
                    refitted[model_id] = plan
                else:
                    not_available.append(
                        {"part": f"step2:{split_id}:{model_id}", "reason": reason}
                    )
                records[model_id] = {
                    **split.base,
                    "model_id": model_id,
                    "status": STATUS_COMPLETE if reason is None else STATUS_NOT_EVALUABLE,
                    "status_detail": reason,
                    "model_seed": _model_seed(task_id, split_id, model_id),
                    "train_rows": int(split.keep["train"].sum()),
                    "validation_rows": int(split.keep["validation"].sum()),
                    "evaluation_rows": int(split.keep["evaluation"].sum()),
                    "prediction_path": plan["prediction"]
                    .relative_to(item_root)
                    .as_posix(),
                    "validation_prediction_path": plan["validation"]
                    .relative_to(item_root)
                    .as_posix(),
                    "prediction_sha256": (
                        sha256_file(plan["prediction"]) if reason is None else None
                    ),
                    "validation_prediction_sha256": (
                        sha256_file(plan["validation"]) if reason is None else None
                    ),
                    "deployment_threshold": None,
                    "main_deployment_threshold": run.thresholds.get(
                        (task_id, split_id, model_id)
                    ),
                }
            if PRIMARY_GENERATOR in refitted:
                step2_draws, mask_records, thresholds = _measure_refit(
                    run, split, refitted
                )
                draw_frames.append(step2_draws)
                refit_mask_rows.extend(mask_records)
                for model_id, threshold in thresholds.items():
                    records[model_id]["deployment_threshold"] = threshold
            else:
                not_available.append(
                    {
                        "part": f"step2 measurement:{split_id}",
                        "reason": "no refitted C1 prediction, so no policy score",
                    }
                )
            refit_rows.extend(records.values())
        if copy_root.is_dir():
            shutil.rmtree(copy_root)

        # One summary row per partition; the results sit on the evaluation row.
        summaries = {
            "all_rows": _frame_summary(main_draws, metric_ids),
            "step1": _frame_summary(step1_draws, metric_ids),
            "step2": _frame_summary(step2_draws, metric_ids),
        }
        for partition in ("evaluation", "train", "validation"):
            row: dict[str, Any] = {
                **split.base,
                "partition": partition,
                "rule": DEDUP_RULE,
                "representative_rule": "lexicographic_min_row_id",
                **split.counts[partition],
                "step1_models": len(stored_model_ids) if step1_draws is not None else 0,
                "step2_models": len(refitted) if step2_draws is not None else 0,
            }
            for metric_id in metric_ids:
                for step_name, values in summaries.items():
                    for name in ("reference", "absolute_distortion"):
                        row[f"{name}_{metric_id}_{step_name}"] = (
                            values[metric_id][name] if partition == "evaluation" else None
                        )
            row["status"] = STATUS_COMPLETE
            row["undefined_reason"] = None
            summary_rows.append(row)
        progress.done(label)
    shutil.rmtree(setup.root / "partitions", ignore_errors=True)

    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        for column in summary.columns:
            if column.startswith(("reference_", "absolute_distortion_")):
                summary[column] = summary[column].astype("float64")
        summary = _as_text(summary, ("undefined_reason",))
    tables = {"dedup_summary": _write_table(item_root, "dedup_summary", summary)}
    if draw_frames:
        tables["dedup_draws"] = _write_table(
            item_root, "dedup_draws", pd.concat(draw_frames, ignore_index=True)
        )
    if main_frames or draw_frames:
        columns = [
            "family_id",
            "task_id",
            "split_id",
            "split_index",
            "step",
            "model_id",
            "policy_id",
            "budget",
            "mask_repeat",
            "metric_id",
            *VALUE_COLUMNS,
            "valid",
        ]
        measured = pd.concat(
            [frame[columns] for frame in (*main_frames, *draw_frames)],
            ignore_index=True,
        )
        tables["dedup_cells"] = _write_table(
            item_root, "dedup_cells", _cells_frame(measured, ["step"], run.draw_floor)
        )
        tables["dedup_aggregate"] = _write_table(
            item_root,
            "dedup_aggregate",
            _aggregate_frame(measured, ["step"], run.draw_floor),
        )
    if refit_rows:
        refit = pd.DataFrame(refit_rows)
        for column in ("deployment_threshold", "main_deployment_threshold"):
            refit[column] = refit[column].astype("float64")
        tables["dedup_refit_cells"] = _write_table(
            item_root,
            "dedup_refit_cells",
            _as_text(
                refit,
                ("status_detail", "prediction_sha256", "validation_prediction_sha256"),
            ),
        )
    if refit_mask_rows:
        tables["dedup_refit_masks"] = _write_table(
            item_root, "dedup_refit_masks", pd.DataFrame(refit_mask_rows)
        )
    notes = []
    if refit_requested:
        notes.append(
            f"step 2 model cells fitted in this call: {fitted_cells}; taken from "
            f"an earlier call: {reused_cells}"
        )
    return {
        "status": "PASS",
        "rows": int(sum(table["rows"] for table in tables.values())),
        "tables": tables,
        "definition": DEDUP_DEFINITION,
        "inputs": run.inputs,
        "scope": {
            "tasks": sorted({task_id for task_id, _, _ in split_keys}),
            "task_splits": len(split_keys),
            "steps": list(steps),
            "models_step1": sorted(run.cells["model_id"].astype(str).unique().tolist()),
            "models_step2_requested": (
                [
                    model_id
                    for model_id in setup.models
                    if model_ids is None or model_id in model_ids
                ]
                if refit_requested
                else []
            ),
            "policies": list(PRIMARY_POLICY_IDS),
            "budgets": run.budgets,
            "mask_repeats": run.mask_repeats,
            "metrics": metric_ids,
        },
        "not_available": not_available,
        "notes": notes,
        "module_version": MODULE_VERSION,
    }


def run_dedup(context: OptionContext) -> dict[str, Any]:
    """Duplicate sensitivity: stored predictions (step 1) and refit (step 2)."""

    return _run_dedup(context)
