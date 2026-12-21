"""Supplementary option: the four analyses that draw new masks.

Pipeline stage 11 (``stage08.py``) registers one configuration row per model,
budget, variant and repeat for ``concentration``, ``deterministic_stress``,
``oracle_mnar`` and ``self_triggered``, but it draws no mask and computes no
metric. The items of this module draw those masks from the stored predictions
of a finished main computation and evaluate the four headline metrics on
them. They write one result row per registered configuration row, so the two
tables join one-to-one, and leave the registered rows untouched.

The frozen protocol holds only the names and the grids of these analyses. The
computation rules are defined in this module, not in the protocol; each item
states its rule in the ``definition`` entry of its summary.

Common rules of the four items:

* masks are drawn on the evaluation partition from the stored predictions; no
  model is fitted;
* the policy score is the C1 score, except in ``self_triggered`` where each
  model's own score is used, and in ``oracle_mnar`` where no score is used;
* a stochastic mask is ``R_i = 1[u_i < e_i]`` with the generator of the main
  computation; its 32-bit seed follows the seed rule of the main masks
  (docs/REPRODUCIBILITY.md), applied to a string with the same run identifier
  that ends with the item name and the parameter that identifies the mask;
* empty and single-class masks are kept and never redrawn;
* each model is evaluated with ``stage05.compute_metric_set`` on the selected
  rows at its own deployment threshold, exactly like the main metric stage;
* distortion is the observed value minus the full-evaluation reference value
  and is defined only when both values are defined.

Every task-split is written to its own parquet file with a completion record,
so an interrupted item continues where it stopped.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator
import json
import math
import sys
import time

import numpy as np
import pandas as pd

from .config import ConfigError, load_yaml
from .hashing import sha256_file, sha256_json, stable_uint32
from .seeds import DERIVED_SEED_RUN_ID
from .io import atomic_write_json, atomic_write_parquet
from .options import SUPPLEMENTARY, OptionContext
from .registries import DatasetSpec, MetricSpec, load_dataset_registry, load_metric_registry
from .stage02 import RUN_ID
from .stage04 import (
    EPSILON_DEFAULT,
    PRIMARY_GENERATOR,
    _draw_mask,
    _hash_bytes,
    _normalise_budget,
    _pack_mask,
    _propensity_bytes,
    _row_id_hash,
    _split_dir_name,
    policy_propensity,
    policy_propensity_custom,
    utc_now,
)
from .stage05 import (
    PRIMARY_MASK_SCOPE,
    Stage05Paths,
    _load_predictions,
    _load_targets,
    _prediction_path,
    compute_metric_set,
    default_stage05_paths,
)
from .stage08 import STATUS_COMPLETE, default_stage08_paths
from .stage09 import (
    _dataset_maps,
    _family_aggregation_config,
    _primary_metrics,
    _task_role_group,
)


DEFINITION_VERSION = "supplementary-masks-v1"
TASK_SPLIT_RECORD_VERSION = "supplementary-masks-task-split-v1"

CONCENTRATION = "concentration"
DETERMINISTIC_STRESS = "deterministic_stress"
ORACLE_MNAR = "oracle_mnar"
SELF_TRIGGERED = "self_triggered"

# Run identifier inside the seed string of the masks this module draws (see
# seeds.DERIVED_SEED_RUN_ID and docs/REPRODUCIBILITY.md). The masks of the
# main computation take their seeds from
# reference/frozen_seed_registry.parquet; the rule without the appended item
# name returns those registered seeds.
SEED_RUN_ID = DERIVED_SEED_RUN_ID

POLICY_SCORE_MODEL = PRIMARY_GENERATOR
THRESHOLD_SOURCE = "validation_selected_cost_utility_10"
BISECTION_STEPS = 80
MODEL_MEAN = "model_mean"

RISK_POLICY = "P2"
UNCERTAINTY_POLICY = "P3"
HYBRID_RISK_POLICY = "P4"
MAIN_ALPHA = 1.0
MAIN_HYBRID_LAMBDA = 0.5
SELF_TRIGGERED_POLICIES = {"risk": RISK_POLICY, "uncertainty": UNCERTAINTY_POLICY}
DETERMINISTIC_POLICIES = ("top_risk", "top_uncertainty", "threshold_triggered")

_DTYPES = {
    "str": "str",
    "int": "int64",
    "Int": "Int64",
    "float": "float64",
    "bool": "bool",
}


# ---------------------------------------------------------------- seed rule
def mask_seed_string(
    task_id: str,
    split_id: str,
    policy_token: str,
    budget: float,
    mask_repeat: int,
    *suffix: str,
) -> str:
    """Seed string of a mask drawn by this module.

    The fields are those of the seed rule of the main masks (run identifier,
    task, split, policy, budget, repeat; docs/REPRODUCIBILITY.md), with the
    same run identifier. The items append their name and the parameter that
    identifies the mask.
    """

    return "|".join(
        [
            SEED_RUN_ID,
            str(task_id),
            str(split_id),
            str(policy_token),
            _normalise_budget(budget),
            str(int(mask_repeat)),
            *(str(part) for part in suffix),
        ]
    )


def mask_seed_from_rule(
    task_id: str,
    split_id: str,
    policy_token: str,
    budget: float,
    mask_repeat: int,
    *suffix: str,
) -> int:
    """Unsigned 32-bit big-endian value of the first four SHA-256 bytes."""

    return stable_uint32(
        mask_seed_string(
            task_id, split_id, policy_token, budget, mask_repeat, *suffix
        )
    )


def _parameter_token(name: str, value: float) -> str:
    return f"{name}={_normalise_budget(value)}"


# ---------------------------------------------------------------- selections
def registered_selected_count(budget: float, row_count: int) -> int:
    """Selected-row count the registered configuration rows carry."""

    return int(round(float(budget) * int(row_count)))


def row_id_rank(row_ids: Iterable[str]) -> np.ndarray:
    """Rank of every row in ascending row-id order (text comparison)."""

    values = np.asarray([str(value) for value in row_ids], dtype=np.str_)
    order = np.argsort(values, kind="stable")
    rank = np.empty(len(values), dtype=np.int64)
    rank[order] = np.arange(len(values), dtype=np.int64)
    return rank


def descending_order(key: np.ndarray, rank: np.ndarray) -> np.ndarray:
    """Row positions by descending key; equal keys by ascending row id."""

    values = np.asarray(key, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ConfigError("Deterministic selection keys contain non-finite values")
    return np.lexsort((rank, -values))


def first_rows(
    order: np.ndarray,
    count: int,
    eligible: np.ndarray | None = None,
) -> np.ndarray:
    """Mask of the first ``count`` rows of ``order`` among the eligible rows."""

    candidates = order if eligible is None else order[eligible[order]]
    selected = np.zeros(len(order), dtype=bool)
    selected[candidates[: max(int(count), 0)]] = True
    return selected


def oracle_mnar_propensities(
    positive_n: int,
    negative_n: int,
    budget: float,
    odds_ratio: float,
    epsilon: float = EPSILON_DEFAULT,
) -> tuple[float, float]:
    """Observation probabilities ``(e1, e0)`` of positive and negative rows.

    ``e1`` and ``e0`` satisfy ``odds(e1) / odds(e0) = odds_ratio`` and
    ``(positive_n * e1 + negative_n * e0) / N = budget``. The solver is a
    monotone bisection on ``e0`` over ``[0, 1]`` with the step count of the
    policy solver and, like it, returns the upper end of the final bracket;
    both probabilities are clipped to ``[epsilon, 1]``.
    """

    positives = int(positive_n)
    negatives = int(negative_n)
    total = positives + negatives
    target = float(budget)
    ratio = float(odds_ratio)
    if total <= 0:
        raise ConfigError("Cannot solve propensity for an empty evaluation partition")
    if not (0.0 < target <= 1.0):
        raise ConfigError(f"Budget must be in (0, 1], got {budget}")
    if not math.isfinite(ratio) or ratio <= 0.0:
        raise ConfigError(f"Odds ratio must be positive, got {odds_ratio}")

    def pair(negative_probability: float) -> tuple[float, float]:
        positive_probability = (ratio * negative_probability) / (
            1.0 - negative_probability + ratio * negative_probability
        )
        return (
            min(max(positive_probability, float(epsilon)), 1.0),
            min(max(negative_probability, float(epsilon)), 1.0),
        )

    def mean(probabilities: tuple[float, float]) -> float:
        return (
            positives * probabilities[0] + negatives * probabilities[1]
        ) / float(total)

    lo = 0.0
    hi = 1.0
    for _ in range(BISECTION_STEPS):
        mid = (lo + hi) / 2.0
        if mean(pair(mid)) < target:
            lo = mid
        else:
            hi = mid
    return pair(hi)


# ---------------------------------------------------------------- item registry
@dataclass(frozen=True)
class _SplitData:
    """Stored inputs of one task-split."""

    task_id: str
    split_id: str
    split_index: int
    row_ids: list[str]
    y_true: np.ndarray
    model_ids: tuple[str, ...]
    scores: dict[str, np.ndarray]
    thresholds: dict[str, float]
    main_propensity_sha256: dict[tuple[str, str], str]

    @property
    def row_count(self) -> int:
        return int(len(self.y_true))


@dataclass(frozen=True)
class _Mask:
    """One drawn mask, its registered keys and the models evaluated on it."""

    order: int
    columns: dict[str, Any]
    selected: np.ndarray
    models: tuple[str, ...]


@dataclass(frozen=True)
class _ItemSpec:
    item: str
    registry_key: str
    registered_table: str
    registered_count_column: str
    substages: tuple[str, ...]
    parameter_columns: tuple[str, ...]
    extra_columns: tuple[tuple[str, str], ...]
    flags: tuple[tuple[str, bool], ...]
    masks: Callable[[_SplitData, dict[str, Any], float, dict[str, Any]], Iterator[_Mask]]
    masks_per_model: Callable[[dict[str, Any]], int]


def _float_list(values: Any, name: str) -> list[float]:
    if not isinstance(values, list) or not values:
        raise ConfigError(f"extensions.yaml: {name} must be a non-empty list")
    return [float(value) for value in values]


def _item_grid(item: str, extensions: dict[str, Any]) -> dict[str, Any]:
    """Registered grid of an item, read from ``extensions.yaml``."""

    entry = extensions.get(_ITEMS[item].registry_key)
    if not isinstance(entry, dict):
        raise ConfigError(
            f"extensions.yaml has no entry {_ITEMS[item].registry_key!r}"
        )
    budgets = _float_list(entry.get("budgets"), f"{item} budgets")
    if any(not 0.0 < budget < 1.0 for budget in budgets):
        raise ConfigError(f"{item}: budgets must lie strictly between 0 and 1")
    if item == CONCENTRATION:
        return {
            "budgets": budgets,
            "alpha": _float_list(entry.get("alpha"), "concentration alpha"),
            "hybrid_lambda": _float_list(
                entry.get("hybrid_lambda"), "concentration hybrid_lambda"
            ),
            "masks": int(entry["masks"]),
        }
    if item == DETERMINISTIC_STRESS:
        policies = [str(value) for value in entry.get("policies", [])]
        unknown = [name for name in policies if name not in DETERMINISTIC_POLICIES]
        if unknown or not policies:
            raise ConfigError(
                f"deterministic_stress: unsupported policies {unknown or policies}"
            )
        if int(entry.get("masks", 1)) != 1:
            raise ConfigError(
                "deterministic_stress: a deterministic selection has one mask"
            )
        return {"budgets": budgets, "policies": policies, "masks": 1}
    if item == ORACLE_MNAR:
        return {
            "budgets": budgets,
            "odds_ratios": _float_list(
                entry.get("odds_ratios"), "oracle_mnar odds_ratios"
            ),
            "masks": int(entry["masks"]),
        }
    if item == SELF_TRIGGERED:
        policies = [str(value) for value in entry.get("policies", [])]
        unknown = [name for name in policies if name not in SELF_TRIGGERED_POLICIES]
        if unknown or not policies:
            raise ConfigError(
                f"self_triggered: unsupported policies {unknown or policies}"
            )
        return {
            "budgets": budgets,
            "policies": policies,
            "masks": int(entry["mask_repeats"]),
        }
    raise ConfigError(f"Unknown supplementary mask item: {item}")


# ---------------------------------------------------------------- masks per item
def _main_identity(
    data: _SplitData,
    policy_id: str,
    budget: float,
    propensity: np.ndarray,
    checks: dict[str, Any],
) -> None:
    """Compare a propensity with the hash the main computation stored."""

    expected = data.main_propensity_sha256.get(
        (policy_id, _normalise_budget(budget))
    )
    if expected is None:
        return
    checks["main_propensity_checked"] = checks.get("main_propensity_checked", 0) + 1
    checks["main_propensity_equal"] = checks.get("main_propensity_equal", 0) + int(
        _hash_bytes(_propensity_bytes(propensity)) == expected
    )


def _note_maximum(checks: dict[str, Any], name: str, value: float) -> None:
    checks[name] = max(float(checks.get(name, 0.0)), float(value))


def _note_expected_budget(
    propensity: np.ndarray,
    budget: float,
    checks: dict[str, Any],
) -> float:
    """Mean propensity; its distance from the budget is kept as a check."""

    expected = float(propensity.mean(dtype=np.float64))
    _note_maximum(
        checks, "max_abs_expected_budget_error", abs(expected - float(budget))
    )
    return expected


def _concentration_masks(
    data: _SplitData,
    grid: dict[str, Any],
    epsilon: float,
    checks: dict[str, Any],
) -> Iterator[_Mask]:
    policy_scores = data.scores[POLICY_SCORE_MODEL]
    variants: list[tuple[str, str, float | None, float | None]] = [
        ("concentration_alpha", RISK_POLICY, alpha, None)
        for alpha in grid["alpha"]
    ] + [
        ("concentration_hybrid", HYBRID_RISK_POLICY, None, hybrid_lambda)
        for hybrid_lambda in grid["hybrid_lambda"]
    ]
    repeats = int(grid["masks"])
    for budget_index, budget in enumerate(grid["budgets"]):
        # With the parameters of the main computation the same call returns
        # the propensity the main computation stored for P2 and P4.
        for policy_id in (RISK_POLICY, HYBRID_RISK_POLICY):
            _main_identity(
                data,
                policy_id,
                budget,
                policy_propensity_custom(
                    policy_id,
                    policy_scores,
                    budget,
                    epsilon=epsilon,
                    alpha=MAIN_ALPHA,
                    hybrid_lambda=MAIN_HYBRID_LAMBDA,
                ),
                checks,
            )
        for variant_index, (substage, base_policy, alpha, hybrid_lambda) in enumerate(variants):
            propensity = policy_propensity_custom(
                base_policy,
                policy_scores,
                budget,
                epsilon=epsilon,
                alpha=MAIN_ALPHA if alpha is None else alpha,
                hybrid_lambda=(
                    MAIN_HYBRID_LAMBDA if hybrid_lambda is None else hybrid_lambda
                ),
            )
            expected_budget = _note_expected_budget(propensity, budget, checks)
            token = (
                _parameter_token("alpha", alpha)
                if alpha is not None
                else _parameter_token("lambda", hybrid_lambda)
            )
            for repeat in range(repeats):
                seed = mask_seed_from_rule(
                    data.task_id,
                    data.split_id,
                    base_policy,
                    budget,
                    repeat,
                    CONCENTRATION,
                    token,
                )
                yield _Mask(
                    order=(budget_index * len(variants) + variant_index) * repeats
                    + repeat,
                    columns={
                        "substage": substage,
                        "policy_id": substage,
                        "budget": float(budget),
                        "mask_repeat": repeat,
                        "alpha": alpha,
                        "hybrid_lambda": hybrid_lambda,
                        "base_policy_id": base_policy,
                        "policy_score_model": POLICY_SCORE_MODEL,
                        "mask_seed": seed,
                        "expected_budget": expected_budget,
                    },
                    selected=_draw_mask(propensity, seed),
                    models=data.model_ids,
                )


def _deterministic_masks(
    data: _SplitData,
    grid: dict[str, Any],
    epsilon: float,
    checks: dict[str, Any],
) -> Iterator[_Mask]:
    del epsilon
    policy_scores = data.scores[POLICY_SCORE_MODEL]
    uncertainty = 1.0 - np.abs(2.0 * policy_scores - 1.0)
    rank = row_id_rank(data.row_ids)
    risk_order = descending_order(policy_scores, rank)
    uncertainty_order = descending_order(uncertainty, rank)
    policy_threshold = float(data.thresholds[POLICY_SCORE_MODEL])
    flagged = policy_scores >= policy_threshold
    flagged_n = int(flagged.sum())
    policies = list(grid["policies"])
    checks.update(
        top_selections=0,
        top_selections_equal_registered=0,
        threshold_triggered_selections=0,
        threshold_triggered_below_registered=0,
    )
    for budget_index, budget in enumerate(grid["budgets"]):
        count = registered_selected_count(budget, data.row_count)
        for policy_index, policy_id in enumerate(policies):
            triggered = policy_id == "threshold_triggered"
            if policy_id == "top_risk":
                selected = first_rows(risk_order, count)
            elif policy_id == "top_uncertainty":
                selected = first_rows(uncertainty_order, count)
            else:
                selected = first_rows(risk_order, count, flagged)
            selected_n = int(selected.sum())
            if triggered:
                checks["threshold_triggered_selections"] += 1
                checks["threshold_triggered_below_registered"] += int(
                    selected_n < count
                )
            else:
                checks["top_selections"] += 1
                checks["top_selections_equal_registered"] += int(
                    selected_n == count
                )
            yield _Mask(
                order=budget_index * len(policies) + policy_index,
                columns={
                    "substage": DETERMINISTIC_STRESS,
                    "policy_id": policy_id,
                    "budget": float(budget),
                    "mask_repeat": 0,
                    "base_policy_id": None,
                    "policy_score_model": POLICY_SCORE_MODEL,
                    "mask_seed": None,
                    "expected_budget": float(selected_n / data.row_count),
                    "policy_threshold": policy_threshold if triggered else None,
                    "threshold_flagged_n": flagged_n if triggered else None,
                },
                selected=selected,
                models=data.model_ids,
            )


def _oracle_mnar_masks(
    data: _SplitData,
    grid: dict[str, Any],
    epsilon: float,
    checks: dict[str, Any],
) -> Iterator[_Mask]:
    positive = data.y_true == 1
    positive_n = int(positive.sum())
    negative_n = int(data.row_count - positive_n)
    odds_ratios = list(grid["odds_ratios"])
    repeats = int(grid["masks"])
    for budget_index, budget in enumerate(grid["budgets"]):
        for ratio_index, odds_ratio in enumerate(odds_ratios):
            positive_probability, negative_probability = oracle_mnar_propensities(
                positive_n, negative_n, budget, odds_ratio, epsilon
            )
            propensity = np.where(
                positive, positive_probability, negative_probability
            ).astype(np.float32)
            expected_budget = _note_expected_budget(propensity, budget, checks)
            # Odds ratio of the two stored 32-bit probabilities.
            stored_positive = float(np.float32(positive_probability))
            stored_negative = float(np.float32(negative_probability))
            _note_maximum(
                checks,
                "max_relative_odds_ratio_error",
                abs(
                    (stored_positive / (1.0 - stored_positive))
                    / (stored_negative / (1.0 - stored_negative))
                    / float(odds_ratio)
                    - 1.0
                ),
            )
            token = _parameter_token("odds_ratio", odds_ratio)
            for repeat in range(repeats):
                seed = mask_seed_from_rule(
                    data.task_id,
                    data.split_id,
                    ORACLE_MNAR,
                    budget,
                    repeat,
                    ORACLE_MNAR,
                    token,
                )
                yield _Mask(
                    order=(budget_index * len(odds_ratios) + ratio_index) * repeats
                    + repeat,
                    columns={
                        "substage": ORACLE_MNAR,
                        "policy_id": ORACLE_MNAR,
                        "budget": float(budget),
                        "mask_repeat": repeat,
                        "odds_ratio": float(odds_ratio),
                        "base_policy_id": None,
                        "policy_score_model": None,
                        "mask_seed": seed,
                        "expected_budget": expected_budget,
                        "propensity_positive": stored_positive,
                        "propensity_negative": stored_negative,
                    },
                    selected=_draw_mask(propensity, seed),
                    models=data.model_ids,
                )


def _self_triggered_masks(
    data: _SplitData,
    grid: dict[str, Any],
    epsilon: float,
    checks: dict[str, Any],
) -> Iterator[_Mask]:
    policies = list(grid["policies"])
    budgets = list(grid["budgets"])
    repeats = int(grid["masks"])
    for model_id in data.model_ids:
        for policy_index, policy_name in enumerate(policies):
            base_policy = SELF_TRIGGERED_POLICIES[policy_name]
            for budget_index, budget in enumerate(budgets):
                propensity = policy_propensity(
                    base_policy, data.scores[model_id], budget, epsilon
                )
                expected_budget = _note_expected_budget(propensity, budget, checks)
                if model_id == POLICY_SCORE_MODEL:
                    # The C1 self-triggered propensity is the main P2/P3 one.
                    _main_identity(data, base_policy, budget, propensity, checks)
                for repeat in range(repeats):
                    seed = mask_seed_from_rule(
                        data.task_id,
                        data.split_id,
                        base_policy,
                        budget,
                        repeat,
                        SELF_TRIGGERED,
                        f"model={model_id}",
                    )
                    yield _Mask(
                        order=(policy_index * len(budgets) + budget_index) * repeats
                        + repeat,
                        columns={
                            "substage": SELF_TRIGGERED,
                            "policy_id": f"self_{policy_name}",
                            "budget": float(budget),
                            "mask_repeat": repeat,
                            "base_policy_id": base_policy,
                            "policy_score_model": model_id,
                            "mask_seed": seed,
                            "expected_budget": expected_budget,
                        },
                        selected=_draw_mask(propensity, seed),
                        models=(model_id,),
                    )


_ITEMS: dict[str, _ItemSpec] = {
    CONCENTRATION: _ItemSpec(
        item=CONCENTRATION,
        registry_key="concentration_sensitivity",
        registered_table="generator_concentration_path",
        registered_count_column="selected_n_mean",
        substages=("concentration_alpha", "concentration_hybrid"),
        parameter_columns=("alpha", "hybrid_lambda"),
        extra_columns=(),
        flags=(
            ("deployable", True),
            ("oracle", False),
            ("mnar", False),
            ("correction_eligible", True),
        ),
        masks=_concentration_masks,
        masks_per_model=lambda grid: len(grid["budgets"])
        * (len(grid["alpha"]) + len(grid["hybrid_lambda"]))
        * int(grid["masks"]),
    ),
    DETERMINISTIC_STRESS: _ItemSpec(
        item=DETERMINISTIC_STRESS,
        registry_key="deterministic_stress",
        registered_table="stress_policies_path",
        registered_count_column="selected_n",
        substages=(DETERMINISTIC_STRESS,),
        parameter_columns=(),
        extra_columns=(("policy_threshold", "float"), ("threshold_flagged_n", "Int")),
        flags=(
            ("deployable", True),
            ("oracle", False),
            ("mnar", False),
            ("correction_eligible", False),
        ),
        masks=_deterministic_masks,
        masks_per_model=lambda grid: len(grid["budgets"]) * len(grid["policies"]),
    ),
    ORACLE_MNAR: _ItemSpec(
        item=ORACLE_MNAR,
        registry_key="oracle_mnar",
        registered_table="stress_policies_path",
        registered_count_column="selected_n",
        substages=(ORACLE_MNAR,),
        parameter_columns=("odds_ratio",),
        extra_columns=(("propensity_positive", "float"), ("propensity_negative", "float")),
        flags=(
            ("deployable", False),
            ("oracle", True),
            ("mnar", True),
            ("correction_eligible", False),
        ),
        masks=_oracle_mnar_masks,
        masks_per_model=lambda grid: len(grid["budgets"])
        * len(grid["odds_ratios"])
        * int(grid["masks"]),
    ),
    SELF_TRIGGERED: _ItemSpec(
        item=SELF_TRIGGERED,
        registry_key="self_triggered",
        registered_table="stress_policies_path",
        registered_count_column="selected_n",
        substages=(SELF_TRIGGERED,),
        parameter_columns=(),
        extra_columns=(),
        flags=(
            ("deployable", True),
            ("oracle", False),
            ("mnar", False),
            ("correction_eligible", True),
        ),
        masks=_self_triggered_masks,
        masks_per_model=lambda grid: len(grid["policies"])
        * len(grid["budgets"])
        * int(grid["masks"]),
    ),
}


# ---------------------------------------------------------------- result rows
def _join_keys(spec: _ItemSpec) -> list[str]:
    """Columns that identify one registered configuration row."""

    return [
        "substage",
        "task_id",
        "split_id",
        "split_index",
        "model_id",
        "policy_id",
        "budget",
        "mask_repeat",
        *spec.parameter_columns,
    ]


def _configuration_columns(spec: _ItemSpec) -> list[str]:
    """Columns that identify one configuration below the task-split level."""

    return ["substage", "policy_id", *spec.parameter_columns, "budget"]


def _cell_schema(spec: _ItemSpec, metric_ids: tuple[str, ...]) -> dict[str, str]:
    schema: dict[str, str] = {
        "run_id": "str",
        "option": "str",
        "item": "str",
        "substage": "str",
        "task_id": "str",
        "split_id": "str",
        "split_index": "int",
        "model_id": "str",
        "policy_id": "str",
        "budget": "float",
        "mask_repeat": "int",
    }
    schema.update({column: "float" for column in spec.parameter_columns})
    schema.update(
        {
            "base_policy_id": "str",
            "policy_score_model": "str",
            "deployable": "bool",
            "oracle": "bool",
            "mnar": "bool",
            "correction_eligible": "bool",
            "mask_seed": "Int",
            "row_count": "int",
            "registered_selected_n": "int",
            "selected_n": "int",
            "observed_positive_n": "int",
            "observed_negative_n": "int",
            "expected_budget": "float",
            "realized_budget": "float",
            "mask_sha256": "str",
        }
    )
    schema.update(dict(spec.extra_columns))
    schema.update(
        {
            "reference_positive_n": "int",
            "reference_negative_n": "int",
            "deployment_threshold": "float",
            "deployment_threshold_source": "str",
        }
    )
    for metric_id in metric_ids:
        schema.update(
            {
                f"{metric_id}_reference": "float",
                f"{metric_id}_observed": "float",
                f"{metric_id}_distortion": "float",
                f"{metric_id}_reference_valid": "bool",
                f"{metric_id}_observed_valid": "bool",
                f"{metric_id}_undefined_reason": "str",
                f"{metric_id}_reference_undefined_reason": "str",
            }
        )
    schema.update({"status": "str", "undefined_reason": "str"})
    return schema


def _metric_columns(
    metric_ids: tuple[str, ...],
    reference: dict[str, dict[str, Any]],
    observed: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    columns: dict[str, Any] = {}
    for metric_id in metric_ids:
        reference_value = reference[metric_id]["value"]
        observed_value = observed[metric_id]["value"]
        columns[f"{metric_id}_reference"] = reference_value
        columns[f"{metric_id}_observed"] = observed_value
        columns[f"{metric_id}_distortion"] = (
            None
            if reference_value is None or observed_value is None
            else float(observed_value - reference_value)
        )
        columns[f"{metric_id}_reference_valid"] = bool(reference[metric_id]["valid"])
        columns[f"{metric_id}_observed_valid"] = bool(observed[metric_id]["valid"])
        columns[f"{metric_id}_undefined_reason"] = observed[metric_id][
            "undefined_reason"
        ]
        columns[f"{metric_id}_reference_undefined_reason"] = reference[metric_id][
            "undefined_reason"
        ]
    return columns


def _task_split_frame(
    spec: _ItemSpec,
    data: _SplitData,
    grid: dict[str, Any],
    epsilon: float,
    metric_specs: dict[str, MetricSpec],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Draw every mask of one task-split and evaluate the models on it."""

    metric_ids = tuple(metric_specs)
    schema = _cell_schema(spec, metric_ids)
    checks: dict[str, Any] = {
        "masks": 0,
        "empty_masks": 0,
        "single_class_masks": 0,
    }
    reference = {
        model_id: compute_metric_set(
            data.y_true,
            data.scores[model_id],
            metric_specs,
            data.thresholds[model_id],
        )
        for model_id in data.model_ids
    }
    reference_positive_n = int(data.y_true.sum())
    model_order = {model_id: index for index, model_id in enumerate(data.model_ids)}
    fixed = {
        "run_id": RUN_ID,
        "option": SUPPLEMENTARY,
        "item": spec.item,
        "task_id": data.task_id,
        "split_id": data.split_id,
        "split_index": data.split_index,
        "row_count": data.row_count,
        "reference_positive_n": reference_positive_n,
        "reference_negative_n": data.row_count - reference_positive_n,
        "deployment_threshold_source": THRESHOLD_SOURCE,
        "status": STATUS_COMPLETE,
        "undefined_reason": None,
        **dict(spec.flags),
    }
    rows: list[dict[str, Any]] = []
    positions: list[tuple[int, int]] = []
    for mask in spec.masks(data, grid, epsilon, checks):
        selected = mask.selected
        selected_n = int(selected.sum())
        y_observed = data.y_true[selected]
        observed_positive_n = int(y_observed.sum())
        observed_negative_n = selected_n - observed_positive_n
        checks["masks"] += 1
        checks["empty_masks"] += int(selected_n == 0)
        checks["single_class_masks"] += int(
            selected_n > 0 and (observed_positive_n == 0 or observed_negative_n == 0)
        )
        mask_columns = {
            **fixed,
            **mask.columns,
            "registered_selected_n": registered_selected_count(
                mask.columns["budget"], data.row_count
            ),
            "selected_n": selected_n,
            "observed_positive_n": observed_positive_n,
            "observed_negative_n": observed_negative_n,
            "realized_budget": float(selected_n / data.row_count),
            "mask_sha256": _hash_bytes(_pack_mask(selected)),
        }
        for model_id in mask.models:
            observed = compute_metric_set(
                y_observed,
                data.scores[model_id][selected],
                metric_specs,
                data.thresholds[model_id],
            )
            rows.append(
                {
                    **mask_columns,
                    "model_id": model_id,
                    "deployment_threshold": data.thresholds[model_id],
                    **_metric_columns(metric_ids, reference[model_id], observed),
                }
            )
            positions.append((model_order[model_id], mask.order))
    # Rows follow the order in which stage 11 enumerates the registered rows
    # of a task-split: model first, then the item's configuration loops.
    order = sorted(range(len(rows)), key=positions.__getitem__)
    frame = pd.DataFrame([rows[index] for index in order], columns=list(schema))
    for column, kind in schema.items():
        frame[column] = frame[column].astype(_DTYPES[kind])
    return frame, checks


# ---------------------------------------------------------------- inputs
@dataclass(frozen=True)
class _MainRun:
    """Manifests of the main computation the four items read."""

    paths: Stage05Paths
    task_splits: pd.DataFrame
    model_ids: tuple[str, ...]
    prediction_sha256: dict[tuple[str, str, str], str]
    thresholds: dict[tuple[str, str, str], float]
    main_propensity_sha256: dict[tuple[str, str], dict[tuple[str, str], str]]
    dataset_specs: dict[str, DatasetSpec]


def _require_file(path: Path, purpose: str) -> Path:
    if not path.is_file():
        raise ConfigError(f"Main run output missing ({purpose}): {path.name}")
    return path


def _load_main_run(context: OptionContext) -> _MainRun:
    paths = default_stage05_paths(context.main_root, context.protocol_root)
    model_index = pd.read_parquet(
        _require_file(paths.stage03_manifest_path, "model predictions"),
        columns=["task_id", "split_id", "model_id", "terminal_status", "prediction_sha256"],
    )
    complete = model_index[model_index["terminal_status"] == STATUS_COMPLETE]
    model_ids = tuple(sorted(model_index["model_id"].drop_duplicates().astype(str)))
    if POLICY_SCORE_MODEL not in model_ids:
        raise ConfigError(
            f"The main run holds no {POLICY_SCORE_MODEL} predictions; they are "
            "the policy score"
        )
    prediction_sha256 = {
        (str(row.task_id), str(row.split_id), str(row.model_id)): str(
            row.prediction_sha256
        )
        for row in complete.itertuples(index=False)
    }
    mask_index = pd.read_parquet(
        _require_file(paths.stage04_mask_index_path, "mask index"),
        columns=[
            "task_id",
            "split_id",
            "split_index",
            "row_count",
            "row_id_sha256",
            "mask_scope",
            "policy_score_generator",
            "policy_id",
            "budget",
            "is_logical_alias",
            "propensity_sha256",
        ],
    )
    task_splits = (
        mask_index[["task_id", "split_id", "split_index", "row_count", "row_id_sha256"]]
        .drop_duplicates()
        .sort_values(["task_id", "split_index", "split_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    if task_splits.duplicated(["task_id", "split_id"]).any():
        raise ConfigError("The mask index describes a task-split more than once")
    stored = mask_index[
        (mask_index["mask_scope"] == PRIMARY_MASK_SCOPE)
        & (mask_index["policy_score_generator"] == POLICY_SCORE_MODEL)
        & (~mask_index["is_logical_alias"])
    ].drop_duplicates(["task_id", "split_id", "policy_id", "budget"])
    main_propensity_sha256: dict[tuple[str, str], dict[tuple[str, str], str]] = {}
    for row in stored.itertuples(index=False):
        main_propensity_sha256.setdefault(
            (str(row.task_id), str(row.split_id)), {}
        )[(str(row.policy_id), _normalise_budget(row.budget))] = str(
            row.propensity_sha256
        )
    threshold_frame = pd.read_parquet(
        _require_file(paths.deployment_threshold_path, "deployment thresholds"),
        columns=["task_id", "split_id", "model_id", "deployment_threshold"],
    )
    thresholds = {
        (str(row.task_id), str(row.split_id), str(row.model_id)): float(
            row.deployment_threshold
        )
        for row in threshold_frame.itertuples(index=False)
    }
    dataset_specs = {
        spec.task_id: spec
        for spec in load_dataset_registry(context.protocol_root)
    }
    return _MainRun(
        paths=paths,
        task_splits=task_splits,
        model_ids=model_ids,
        prediction_sha256=prediction_sha256,
        thresholds=thresholds,
        main_propensity_sha256=main_propensity_sha256,
        dataset_specs=dataset_specs,
    )


def _task_split_inputs(
    main: _MainRun,
    task_id: str,
    split_id: str,
) -> tuple[dict[str, str], dict[str, float]]:
    """Prediction hashes and deployment thresholds of one task-split."""

    missing = [
        model_id
        for model_id in main.model_ids
        if (task_id, split_id, model_id) not in main.prediction_sha256
        or (task_id, split_id, model_id) not in main.thresholds
    ]
    if missing:
        raise ConfigError(
            f"{task_id} {split_id}: no complete prediction or deployment "
            f"threshold for {', '.join(missing)}"
        )
    return (
        {
            model_id: main.prediction_sha256[(task_id, split_id, model_id)]
            for model_id in main.model_ids
        },
        {
            model_id: main.thresholds[(task_id, split_id, model_id)]
            for model_id in main.model_ids
        },
    )


def _load_split_data(main: _MainRun, task_split: Any) -> _SplitData:
    task_id = str(task_split.task_id)
    split_id = str(task_split.split_id)
    if task_id not in main.dataset_specs:
        raise ConfigError(f"Missing dataset spec for task: {task_id}")
    prediction_hashes, thresholds = _task_split_inputs(main, task_id, split_id)
    _, _, row_ids, y_true = _load_targets(
        main.paths, main.dataset_specs[task_id], task_id, split_id
    )
    if (
        len(row_ids) != int(task_split.row_count)
        or _row_id_hash(pd.Series(row_ids)) != str(task_split.row_id_sha256)
    ):
        raise ConfigError(
            f"{task_id} {split_id}: the evaluation rows differ from the rows "
            "the main masks were drawn on"
        )
    for model_id, expected in prediction_hashes.items():
        path = _prediction_path(main.paths, task_id, split_id, model_id)
        if not path.is_file() or sha256_file(path) != expected:
            raise ConfigError(
                f"{task_id} {split_id} {model_id}: the stored prediction does "
                "not match the hash in the model run index"
            )
    scores = _load_predictions(
        main.paths, task_id, split_id, list(main.model_ids), row_ids
    )
    return _SplitData(
        task_id=task_id,
        split_id=split_id,
        split_index=int(task_split.split_index),
        row_ids=row_ids,
        y_true=y_true,
        model_ids=main.model_ids,
        scores=scores,
        thresholds=thresholds,
        main_propensity_sha256=main.main_propensity_sha256.get(
            (task_id, split_id), {}
        ),
    )


# ---------------------------------------------------------------- summaries
def _split_summary(
    frame: pd.DataFrame,
    configuration: list[str],
    metric_ids: tuple[str, ...],
) -> pd.DataFrame:
    """Mean distortion over the draws of one task-split.

    ``model_mean`` rows follow the RQ1 order: the model values of a draw are
    averaged first, then the draws. The other rows keep one model.
    """

    parts: list[pd.DataFrame] = []
    for metric_id in metric_ids:
        part = frame[[*configuration, "model_id", "mask_repeat"]].copy()
        part["metric_id"] = metric_id
        part["distortion"] = frame[f"{metric_id}_distortion"].to_numpy(
            dtype=np.float64
        )
        parts.append(part)
    long = pd.concat(parts, ignore_index=True)
    long["absolute_distortion"] = long["distortion"].abs()
    group = [*configuration, "metric_id"]
    aggregation = {
        "mean_distortion": ("distortion", "mean"),
        "mean_absolute_distortion": ("absolute_distortion", "mean"),
        "evaluable_masks": ("distortion", "count"),
        "masks": ("distortion", "size"),
    }
    per_model = (
        long.groupby([*group, "model_id"], dropna=False, sort=False)
        .agg(**aggregation)
        .reset_index()
        .rename(columns={"model_id": "model_scope"})
    )
    draws = (
        long.groupby([*group, "mask_repeat"], dropna=False, sort=False)
        .agg(
            distortion=("distortion", "mean"),
            absolute_distortion=("absolute_distortion", "mean"),
        )
        .reset_index()
    )
    model_mean = (
        draws.groupby(group, dropna=False, sort=False).agg(**aggregation).reset_index()
    )
    model_mean["model_scope"] = MODEL_MEAN
    return pd.concat([model_mean, per_model], ignore_index=True)


def _family_summary(
    split_summary: pd.DataFrame,
    configuration: list[str],
) -> pd.DataFrame:
    """Split means to task means to family means, unweighted at each step."""

    cell = [*configuration, "model_scope", "metric_id"]
    task = (
        split_summary.groupby(
            ["family_id", "task_role_group", "task_id", *cell],
            dropna=False,
            sort=False,
        )
        .agg(
            task_distortion=("mean_distortion", "mean"),
            task_absolute_distortion=("mean_absolute_distortion", "mean"),
            splits=("mean_distortion", "size"),
            evaluable_splits=("mean_distortion", "count"),
            masks=("masks", "sum"),
            evaluable_masks=("evaluable_masks", "sum"),
        )
        .reset_index()
    )
    family = (
        task.groupby(["family_id", "task_role_group", *cell], dropna=False, sort=False)
        .agg(
            mean_distortion=("task_distortion", "mean"),
            mean_absolute_distortion=("task_absolute_distortion", "mean"),
            tasks=("task_distortion", "size"),
            evaluable_tasks=("task_distortion", "count"),
            splits=("splits", "sum"),
            evaluable_splits=("evaluable_splits", "sum"),
            masks=("masks", "sum"),
            evaluable_masks=("evaluable_masks", "sum"),
        )
        .reset_index()
    )
    family["aggregation_order"] = np.where(
        family["model_scope"] == MODEL_MEAN,
        "model>mask>split>task>family",
        "mask>split>task>family",
    )
    return family.sort_values(
        ["family_id", "task_role_group", *cell], kind="mergesort"
    ).reset_index(drop=True)


# ---------------------------------------------------------------- registered rows
def _normalised_keys(frame: pd.DataFrame, spec: _ItemSpec) -> pd.DataFrame:
    keys = frame[_join_keys(spec)].copy()
    keys["mask_repeat"] = keys["mask_repeat"].astype("int64")
    keys["split_index"] = keys["split_index"].astype("int64")
    for column in ("substage", "task_id", "split_id", "model_id", "policy_id"):
        keys[column] = keys[column].astype("str")
    for column in spec.parameter_columns:
        # A parameter that does not apply to a row is missing on both sides.
        keys[column] = keys[column].astype("float64").fillna(-1.0)
    return keys


def _registered_join(
    context: OptionContext,
    spec: _ItemSpec,
    result_keys: pd.DataFrame,
    covered: set[tuple[str, str]],
) -> dict[str, Any] | None:
    """Join the result rows with the configuration rows stage 11 registered."""

    path = getattr(
        default_stage08_paths(context.main_root, context.protocol_root),
        spec.registered_table,
    )
    if not path.is_file():
        return None
    registered = pd.read_parquet(
        path, columns=[*_join_keys(spec), spec.registered_count_column]
    )
    registered = registered[registered["substage"].isin(spec.substages)]
    in_scope = [
        (str(task_id), str(split_id)) in covered
        for task_id, split_id in zip(registered["task_id"], registered["split_id"])
    ]
    registered = registered[in_scope]
    left = _normalised_keys(registered, spec)
    left["registered_count"] = registered[spec.registered_count_column].to_numpy(
        dtype=np.float64
    )
    right = _normalised_keys(result_keys, spec)
    right["result_count"] = result_keys["registered_selected_n"].to_numpy(
        dtype=np.float64
    )
    keys = _join_keys(spec)
    merged = left.merge(right, on=keys, how="outer", indicator=True)
    matched = merged["_merge"] == "both"
    summary = {
        "registered_table": _relative(Path(context.main_root), path),
        "registered_table_sha256": sha256_file(path),
        "join_keys": keys,
        "registered_rows": int(len(left)),
        "result_rows": int(len(right)),
        "matched_rows": int(matched.sum()),
        "registered_only_rows": int((merged["_merge"] == "left_only").sum()),
        "result_only_rows": int((merged["_merge"] == "right_only").sum()),
        "duplicate_registered_keys": int(left.duplicated(keys).sum()),
        "duplicate_result_keys": int(right.duplicated(keys).sum()),
        "registered_count_equal_rows": int(
            (merged.loc[matched, "registered_count"]
             == merged.loc[matched, "result_count"]).sum()
        ),
    }
    summary["one_to_one"] = bool(
        summary["matched_rows"] == summary["registered_rows"] == summary["result_rows"]
        and summary["duplicate_registered_keys"] == 0
        and summary["duplicate_result_keys"] == 0
    )
    return summary


# ---------------------------------------------------------------- definitions
_COMMON_CHOICES = (
    "Seed: a string with the fields of the seed rule of the main masks (run "
    "identifier, task, split, policy, budget with 12 significant digits, "
    "repeat; docs/REPRODUCIBILITY.md), with the same run identifier, is "
    "extended by the item name and one token that identifies the mask, so "
    "that every registered mask has its own seed; the seed is the unsigned "
    "32-bit big-endian value of the first four SHA-256 bytes, as in that "
    "rule. The masks of the main computation keep their registered "
    "seeds.",
    "Result layout: one row per registered configuration row with the four "
    "headline metrics side by side; distortion is observed minus reference "
    "(not direction-adjusted) and is missing when either value is undefined.",
    "Operating threshold: the deployment threshold the main computation "
    "stored for the task-split-model (validation-selected, 10:1 utility), "
    "used for recall and cost utility on the reference and on every mask.",
    "Empty and single-class masks are kept; undefined metrics carry the "
    "reason code of the main metric function.",
    "Summary: mean signed and mean absolute distortion, aggregated over "
    "draws, splits, tasks and families with equal weights at each step and "
    "the main computation's separation of primary and sensitivity tasks; no "
    "evaluability floor, no population step, no interval and no test.",
    "No correction estimator is computed for any of the four items; the "
    "correction_eligible flag repeats the registered value.",
)

_ITEM_STATEMENTS: dict[str, dict[str, Any]] = {
    CONCENTRATION: {
        "statement": (
            "Concentration of the risk policies. The exponent alpha of P2 and "
            "the random share lambda of P4 are varied; everything else is "
            "the main computation's P2 and P4."
        ),
        "propensity": (
            "alpha rows: P2 with s_i = (epsilon + p_i)^alpha, e_i = "
            "clip(c * s_i, epsilon, 1), c by the main bisection so that the "
            "mean of e equals the budget. lambda rows: P4 with e_i = lambda * "
            "b + (1 - lambda) * q_i, q the P2 propensity with alpha = 1. p is "
            "the C1 evaluation score clipped to [0, 1]. Computed by "
            "stage04.policy_propensity_custom."
        ),
        "masks": (
            "Bernoulli draws R_i = 1[u_i < e_i] (stage04._draw_mask); the "
            "nine models share each mask."
        ),
        "seed_string": (
            f"{SEED_RUN_ID}|<task>|<split>|P2|<budget>|<repeat>|concentration|"
            f"alpha=<alpha> and {SEED_RUN_ID}|<task>|<split>|P4|<budget>|"
            "<repeat>|concentration|lambda=<lambda>"
        ),
        "implementation_choices": (
            "alpha is applied to P2 only and lambda to P4 only (risk "
            "policies); the uncertainty policies P3 and P5 are not varied.",
            "The policy score is C1 for all nine models. The registered rows "
            "carry policy_score_generator = model_id, which cannot hold "
            "together with the registered rule that the nine models share "
            "each mask; the result rows name the score in policy_score_model.",
            "The registered columns selected_n_mean and realized_budget_mean "
            "are nominal values (round(budget * rows) and the budget); the "
            "result rows carry the realized counts of each mask.",
        ),
    },
    DETERMINISTIC_STRESS: {
        "statement": (
            "Three deterministic selections with k = round(budget * rows), "
            "the selected count of the registered rows. No propensity lies "
            "strictly between 0 and 1, so no correction applies."
        ),
        "propensity": (
            "top_risk: the k rows with the highest C1 score. "
            "top_uncertainty: the k rows with the highest 1 - |2p - 1| of "
            "the C1 score. threshold_triggered: the rows with C1 score >= "
            "the C1 deployment threshold, by descending C1 score, at most k "
            "rows. Equal values are ordered by ascending row id (text "
            "comparison)."
        ),
        "masks": "One mask per policy and budget, shared by the nine models.",
        "seed_string": "none (no random draw)",
        "implementation_choices": (
            "k uses Python's round on budget * rows (halves go to the even "
            "integer), the expression that produced the registered counts.",
            "top_uncertainty ranks by the uncertainty of the C1 score.",
            "threshold_triggered uses the deployment threshold of C1 "
            "(validation-selected, 10:1 utility) and the rule score >= "
            "threshold of the main metric function. When fewer than k rows "
            "are flagged, only the flagged rows are selected and the count "
            "stays below the registered count; with no flagged row the mask "
            "is empty and the metrics are undefined. When more than k rows "
            "are flagged the selection equals top_risk.",
            "k = 0 gives an empty mask.",
        ),
    },
    ORACLE_MNAR: {
        "statement": (
            "Outcome-dependent observation. The observation probability "
            "depends only on the true evaluation label. Non-deployable "
            "evidence; no correction applies."
        ),
        "propensity": (
            "Positive rows get e1 and negative rows e0 with "
            "[e1 / (1 - e1)] / [e0 / (1 - e0)] = odds ratio and "
            "(n1 * e1 + n0 * e0) / N = budget, n1 and n0 the class counts of "
            "the evaluation partition. Solved by 80 bisection steps on e0 "
            "over [0, 1] with e1 = OR * e0 / (1 - e0 + OR * e0), both "
            "clipped to [epsilon, 1]; the upper end of the last bracket is "
            "used, as in the policy solver."
        ),
        "masks": (
            "Bernoulli draws R_i = 1[u_i < e_i] (stage04._draw_mask) from "
            "the propensity stored as 32-bit floats; the nine models share "
            "each mask."
        ),
        "seed_string": (
            f"{SEED_RUN_ID}|<task>|<split>|oracle_mnar|<budget>|<repeat>|"
            "oracle_mnar|odds_ratio=<odds ratio>"
        ),
        "implementation_choices": (
            "The odds ratio is the observation odds of positive rows over "
            "the observation odds of negative rows; a value above 1 "
            "over-represents positives.",
            "No model score enters the propensity.",
            "The mean constraint uses the realized class counts of the "
            "evaluation partition. When one class is absent every row gets "
            "the budget.",
            "On the registered grid the clip to [epsilon, 1] is never "
            "active, so the odds ratio holds exactly.",
        ),
    },
    SELF_TRIGGERED: {
        "statement": (
            "Model-specific observation. The formulas of P2 (risk) and P3 "
            "(uncertainty) take each model's own evaluation score in place "
            "of the C1 score, and each model is evaluated on its own mask."
        ),
        "propensity": (
            "self_risk: P2 on the model's own score; self_uncertainty: P3 "
            "on the model's own score; alpha = 1, same epsilon and "
            "bisection (stage04.policy_propensity). For model C1 the "
            "propensity is the main computation's P2/P3 propensity."
        ),
        "masks": (
            "Bernoulli draws R_i = 1[u_i < e_i] (stage04._draw_mask); one "
            "mask per model, policy, budget and repeat."
        ),
        "seed_string": (
            f"{SEED_RUN_ID}|<task>|<split>|P2 or P3|<budget>|<repeat>|"
            "self_triggered|model=<model>"
        ),
        "implementation_choices": (
            "The model identifier is part of the seed string, so the masks "
            "of two models differ in the random numbers as well as in the "
            "propensities; the C1 masks differ from the main P2/P3 masks "
            "only by the seed.",
            "risk maps to P2 and uncertainty to P3; the hybrid policies are "
            "not used.",
            "In the model_mean rows of the summary the nine model-specific "
            "masks with the same repeat number are averaged first.",
        ),
    },
}


def _definition(
    item: str,
    grid: dict[str, Any],
    epsilon: float,
    metric_ids: tuple[str, ...],
) -> dict[str, Any]:
    statement = _ITEM_STATEMENTS[item]
    return {
        "definition_version": DEFINITION_VERSION,
        "fixed_after_submitted_run": True,
        "registered_before_run": "name and grid only (protocol/configs/extensions.yaml)",
        "statement": statement["statement"],
        "grid": grid,
        "epsilon": float(epsilon),
        "policy_score": (
            "none"
            if item == ORACLE_MNAR
            else "each model's own evaluation score"
            if item == SELF_TRIGGERED
            else f"{POLICY_SCORE_MODEL} evaluation score"
        ),
        "propensity": statement["propensity"],
        "masks": statement["masks"],
        "seed_rule": (
            "unsigned 32-bit big-endian value of the first four SHA-256 "
            "bytes of the seed string; budget and parameters with 12 "
            "significant digits"
        ),
        "seed_string": statement["seed_string"],
        "metrics": {
            "ids": list(metric_ids),
            "function": "stage05.compute_metric_set on the selected rows",
            "reference": "the same function on the full evaluation partition",
            "threshold": (
                "deployment threshold of the task-split-model stored by the "
                "main computation"
            ),
            "distortion": "observed - reference; missing when either is undefined",
        },
        "aggregation": (
            "split_summary: mean over the draws of a task-split; "
            "family_summary: unweighted mean over splits, then tasks, then "
            "per family and task role group. model_mean rows average the "
            "models within a draw first."
        ),
        "implementation_choices": [
            *statement["implementation_choices"],
            *_COMMON_CHOICES,
        ],
    }


# ---------------------------------------------------------------- driver
def _log(item: str, message: str) -> None:
    print(
        f"[slmr-bench] [{SUPPLEMENTARY}] [{item}] {message}",
        file=sys.stderr,
        flush=True,
    )


def _relative(root: Path, path: Path) -> str:
    root = Path(root).resolve()
    path = Path(path).resolve()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else path.name


def _cell_paths(item_root: Path, task_id: str, split_id: str) -> tuple[Path, Path]:
    base = item_root / "cells" / task_id / _split_dir_name(split_id)
    return base.with_name(base.name + ".parquet"), base.with_name(base.name + ".json")


def _reusable_record(
    cell_path: Path,
    record_path: Path,
    fingerprint: str,
) -> dict[str, Any] | None:
    """Completion record of a finished task-split, if it is still valid."""

    if not cell_path.is_file() or not record_path.is_file():
        return None
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (
        record.get("record_version") != TASK_SPLIT_RECORD_VERSION
        or record.get("fingerprint") != fingerprint
        or record.get("sha256") != sha256_file(cell_path)
    ):
        return None
    return record


def _merge_checks(records: list[dict[str, Any]]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for record in records:
        for name, value in record["checks"].items():
            if name.startswith("max_"):
                merged[name] = max(float(merged.get(name, 0.0)), float(value))
            else:
                merged[name] = int(merged.get(name, 0)) + int(value)
    return merged


def _input_record(root: Path, path: Path) -> dict[str, Any]:
    return {"path": _relative(root, path), "sha256": sha256_file(path)}


def _run_item(
    context: OptionContext,
    item: str,
    *,
    only: Iterable[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Compute one item on every task-split of the main run.

    ``only`` restricts the run to the given ``(task_id, split_id)`` pairs; it
    exists for development checks and tests.
    """

    spec = _ITEMS[item]
    main_root = Path(context.main_root)
    item_root = Path(context.item_root)
    protocol_root = Path(context.protocol_root)
    extensions_path = protocol_root / "configs" / "extensions.yaml"
    policies_path = protocol_root / "configs" / "policies.yaml"
    grid = _item_grid(item, load_yaml(extensions_path))
    epsilon = float(load_yaml(policies_path).get("epsilon", EPSILON_DEFAULT))
    metric_ids = tuple(_primary_metrics(protocol_root))
    registry = {
        metric.metric_id: metric for metric in load_metric_registry(protocol_root)
    }
    metric_specs = {metric_id: registry[metric_id] for metric_id in metric_ids}
    main = _load_main_run(context)
    task_to_family, task_to_role, _ = _dataset_maps(protocol_root)
    family_config = _family_aggregation_config(protocol_root)

    task_splits = main.task_splits
    restricted = only is not None
    if restricted:
        wanted = {(str(task_id), str(split_id)) for task_id, split_id in only}
        keep = [
            (str(row.task_id), str(row.split_id)) in wanted
            for row in task_splits.itertuples(index=False)
        ]
        task_splits = task_splits[keep].reset_index(drop=True)
    if task_splits.empty:
        raise ConfigError(f"{item}: the main run holds no task-split to compute")

    total = int(len(task_splits))
    dataset_totals = task_splits.groupby("task_id", sort=False).size().to_dict()
    dataset_done = {str(task_id): 0 for task_id in dataset_totals}
    completed_datasets = 0
    rows_per_task_split = len(main.model_ids) * spec.masks_per_model(grid)
    _log(
        item,
        f"[WORK PLAN] task_splits={total} | datasets={len(dataset_totals)} | "
        f"models={len(main.model_ids)} | rows_per_task_split={rows_per_task_split}",
    )

    records: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    summaries: list[pd.DataFrame] = []
    key_frames: list[pd.DataFrame] = []
    configuration = _configuration_columns(spec)
    summary_columns = [
        *configuration,
        "model_id",
        "mask_repeat",
        *(f"{metric_id}_distortion" for metric_id in metric_ids),
    ]
    reused = 0
    for number, task_split in enumerate(task_splits.itertuples(index=False), start=1):
        task_id = str(task_split.task_id)
        split_id = str(task_split.split_id)
        cell_path, record_path = _cell_paths(item_root, task_id, split_id)
        prediction_hashes, thresholds = _task_split_inputs(main, task_id, split_id)
        fingerprint = sha256_json(
            {
                "definition_version": DEFINITION_VERSION,
                "seed_run_id": SEED_RUN_ID,
                "item": item,
                "grid": grid,
                "epsilon": epsilon,
                "metrics": list(metric_ids),
                "models": list(main.model_ids),
                "task_id": task_id,
                "split_id": split_id,
                "row_count": int(task_split.row_count),
                "row_id_sha256": str(task_split.row_id_sha256),
                "prediction_sha256": prediction_hashes,
                "deployment_threshold": thresholds,
            }
        )
        record = _reusable_record(cell_path, record_path, fingerprint)
        if record is None:
            started = time.monotonic()
            frame, checks = _task_split_frame(
                spec, _load_split_data(main, task_split), grid, epsilon, metric_specs
            )
            if len(frame) != rows_per_task_split:
                raise ConfigError(
                    f"{item} {task_id} {split_id}: {len(frame)} rows, expected "
                    f"{rows_per_task_split}"
                )
            atomic_write_parquet(cell_path, frame)
            record = {
                "record_version": TASK_SPLIT_RECORD_VERSION,
                "item": item,
                "task_id": task_id,
                "split_id": split_id,
                "split_index": int(task_split.split_index),
                "fingerprint": fingerprint,
                "path": _relative(item_root, cell_path),
                "rows": int(len(frame)),
                "sha256": sha256_file(cell_path),
                "checks": checks,
                "seconds": round(time.monotonic() - started, 3),
                "finished_at_utc": utc_now(),
            }
            atomic_write_json(record_path, record)
            state = "COMPLETE"
            origin = f"seconds={record['seconds']:.1f}"
        else:
            reused += 1
            state = "REUSED"
            origin = "from an earlier call"
        records.append(record)
        manifest_rows.append(
            {
                "task_id": task_id,
                "split_id": split_id,
                "split_index": int(task_split.split_index),
                "path": record["path"],
                "rows": int(record["rows"]),
                "masks": int(record["checks"]["masks"]),
                "sha256": record["sha256"],
            }
        )
        stored = pd.read_parquet(
            cell_path,
            columns=list(
                dict.fromkeys(
                    [*_join_keys(spec), "registered_selected_n", *summary_columns]
                )
            ),
        )
        family_id = task_to_family[task_id]
        summary = _split_summary(stored, configuration, metric_ids)
        summary.insert(0, "split_index", int(task_split.split_index))
        summary.insert(0, "split_id", split_id)
        summary.insert(0, "task_id", task_id)
        summary.insert(
            0,
            "task_role_group",
            _task_role_group(task_id, family_id, task_to_role, family_config),
        )
        summary.insert(0, "family_id", family_id)
        summaries.append(summary)
        key_frames.append(stored[[*_join_keys(spec), "registered_selected_n"]])

        dataset_done[task_id] += 1
        if dataset_done[task_id] == int(dataset_totals[task_id]):
            completed_datasets += 1
        _log(
            item,
            f"[TASK-SPLIT {state}] {number}/{total} "
            f"({100.0 * number / total:.1f}%) | task={task_id} split={split_id} | "
            f"rows={record['rows']} | {origin} | "
            f"datasets={completed_datasets}/{len(dataset_totals)} | "
            f"remaining_task_splits={total - number} | "
            f"remaining_datasets={len(dataset_totals) - completed_datasets}",
        )

    manifest = pd.DataFrame(manifest_rows)
    split_summary = pd.concat(summaries, ignore_index=True)
    split_summary.insert(0, "item", item)
    family_summary = _family_summary(split_summary, configuration)
    family_summary.insert(0, "item", item)
    result_keys = pd.concat(key_frames, ignore_index=True)

    tables: dict[str, dict[str, Any]] = {
        "cells": {
            "path": "cells",
            "rows": int(manifest["rows"].sum()),
            "files": int(len(manifest)),
            "sha256": sha256_json(manifest_rows),
        }
    }
    for name, frame in (
        ("cell_manifest", manifest),
        ("split_summary", split_summary),
        ("family_summary", family_summary),
    ):
        path = item_root / f"{name}.parquet"
        atomic_write_parquet(path, frame)
        tables[name] = {
            "path": _relative(item_root, path),
            "rows": int(len(frame)),
            "sha256": sha256_file(path),
        }

    covered = {
        (str(row.task_id), str(row.split_id))
        for row in task_splits.itertuples(index=False)
    }
    join = _registered_join(context, spec, result_keys, covered)
    checks = _merge_checks(records)
    not_available: list[dict[str, str]] = []
    notes: list[str] = []
    if join is None:
        not_available.append(
            {
                "part": "join with the registered configuration rows",
                "reason": (
                    "the main run holds no sensitivity-analysis output "
                    "(pipeline stage 11)"
                ),
            }
        )
    identity_checked = int(checks.get("main_propensity_checked", 0))
    identity_equal = int(checks.get("main_propensity_equal", 0))
    if identity_equal != identity_checked:
        notes.append(
            f"{identity_checked - identity_equal} of {identity_checked} "
            "propensity vectors computed with the main parameters differ in "
            "their hash from the vectors the main computation stored "
            "(expected only when the option runs on another numerical "
            "platform than the main computation)."
        )
    if checks.get("threshold_triggered_below_registered"):
        notes.append(
            f"threshold_triggered: {checks['threshold_triggered_below_registered']} "
            f"of {checks['threshold_triggered_selections']} selections hold "
            "fewer rows than the registered count because fewer rows are "
            "flagged."
        )
    if reused:
        notes.append(
            f"{reused} of {total} task-splits were taken from an earlier call "
            "of this item (same inputs and definition)."
        )
    if restricted:
        notes.append("Restricted run: not every task-split of the main run.")

    inputs = {
        "stage03_model_run_index": _input_record(
            main_root, main.paths.stage03_manifest_path
        ),
        "stage04_mask_index": _input_record(
            main_root, main.paths.stage04_mask_index_path
        ),
        "deployment_thresholds": _input_record(
            main_root, main.paths.deployment_threshold_path
        ),
        "extensions_yaml": _input_record(context.package_root, extensions_path),
        "policies_yaml": _input_record(context.package_root, policies_path),
        "metrics_yaml": _input_record(
            context.package_root, protocol_root / "configs" / "metrics.yaml"
        ),
        "datasets_yaml": _input_record(
            context.package_root, protocol_root / "configs" / "datasets.yaml"
        ),
        "predictions": {
            "files": int(total * len(main.model_ids)),
            "verified_against": "stage03_model_run_index.prediction_sha256",
            "sha256": sha256_json(
                [
                    [*key, model_id, main.prediction_sha256[(*key, model_id)]]
                    for key in sorted(covered)
                    for model_id in main.model_ids
                ]
            ),
        },
    }
    if join is not None:
        inputs["registered_rows"] = {
            "path": join["registered_table"],
            "sha256": join["registered_table_sha256"],
        }

    result: dict[str, Any] = {
        "status": "PASS",
        "rows": int(manifest["rows"].sum()),
        "tables": tables,
        "definition": _definition(item, grid, epsilon, metric_ids),
        "inputs": inputs,
        "scope": {
            "task_splits": total,
            "tasks": int(len(dataset_totals)),
            "families": int(split_summary["family_id"].nunique()),
            "models": list(main.model_ids),
            "masks": int(checks["masks"]),
            "restricted": restricted,
        },
        "not_available": not_available,
        "notes": notes,
        "checks": checks,
        "registered_join": join,
        "task_splits_computed": total - reused,
        "task_splits_reused": reused,
        "compute_seconds": round(
            float(sum(float(record["seconds"]) for record in records)), 3
        ),
    }
    if join is not None and not join["one_to_one"]:
        result["status"] = "FAIL"
        result["error"] = (
            "the result rows and the registered configuration rows do not "
            f"join one-to-one: registered={join['registered_rows']}, "
            f"result={join['result_rows']}, matched={join['matched_rows']}"
        )
    return result


def run_concentration(context: OptionContext) -> dict[str, Any]:
    """P2 with alpha 0.5, 2, 4 and P4 with lambda 0.25, 0.75 on the C1 score."""

    return _run_item(context, CONCENTRATION)


def run_deterministic_stress(context: OptionContext) -> dict[str, Any]:
    """top_risk, top_uncertainty and threshold_triggered selections."""

    return _run_item(context, DETERMINISTIC_STRESS)


def run_oracle_mnar(context: OptionContext) -> dict[str, Any]:
    """Label-dependent observation at the registered odds ratios."""

    return _run_item(context, ORACLE_MNAR)


def run_self_triggered(context: OptionContext) -> dict[str, Any]:
    """P2 and P3 with each model's own score, one mask per model."""

    return _run_item(context, SELF_TRIGGERED)
