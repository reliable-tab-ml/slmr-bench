from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
import json
import math
import os
import sys

import numpy as np
import pandas as pd

from .config import ConfigError, load_yaml
from .hashing import sha256_file, sha256_json
from .io import atomic_write_json, atomic_write_parquet
from .registries import DatasetSpec, MetricSpec, load_dataset_registry, load_metric_registry
from .stage02 import RUN_ID
from .stage03 import _binary_target
from .stage04 import EXPECTED_C5_SENSITIVITY_MASKS, SENSITIVITY_GENERATOR
from .stage_layout import derived_stage_root


STAGE05_VERSION = "stage05-validation-selected-metrics-v3"
PRIMARY_MASK_SCOPE = "primary"
GENERATOR_SENSITIVITY_MASK_SCOPE = "policy_scorer_sensitivity"
GENERATOR_SENSITIVITY_DIRNAME = "generator_sensitivity"
SHARED_RANDOM_POLICY_ID = "P1"
SHARED_ROW_IDENTITY_TOLERANCE = 1.0e-12
REFERENCE_POLICY_ID = "P0"
REFERENCE_BUDGET = 1.0
REFERENCE_REPEAT = -1
DEPLOYMENT_THRESHOLD = 0.5
PRIMARY_DEPLOYMENT_COST_RATIO = 10
THRESHOLD_REGRET_COST_RATIOS = (1, 5, 10, 20)
PRIMARY_SELECTION_METRIC_ID = "auprc"
SENSITIVITY_SELECTION_METRIC_ID = "cost_utility_10"
THRESHOLD_GRID_RULE = "fixed_0_01_grid_plus_validation_score_quantiles"
UTILITY_COST_RATIOS = (1, 5, 10, 20)
TOP_K = 3
EXPECTED_MODEL_MASK_CELLS = 1_274_400
EXPECTED_METRICS_PER_CELL = 17


@dataclass(frozen=True)
class Stage05Paths:
    root: Path
    protocol_root: Path
    partition_root: Path
    prediction_root: Path
    validation_prediction_root: Path
    mask_bundle_root: Path
    propensity_bundle_root: Path
    stage03_manifest_path: Path
    stage04_mask_index_path: Path
    stage04_mask_bundle_manifest_path: Path
    stage04_propensity_bundle_manifest_path: Path
    derived_root: Path
    metric_long_root: Path
    decision_long_root: Path
    metric_manifest_path: Path
    decision_manifest_path: Path
    deployment_threshold_path: Path
    verification_path: Path
    log_path: Path


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def default_stage05_paths(root: str | Path, protocol_root: str | Path | None = None) -> Stage05Paths:
    base = Path(root).resolve()
    protocol = (
        Path(protocol_root).resolve()
        if protocol_root
        else base / "protocol"
    )
    derived = derived_stage_root(base, 5)
    return Stage05Paths(
        root=base,
        protocol_root=protocol,
        partition_root=derived_stage_root(base, 2) / "partitions",
        prediction_root=derived_stage_root(base, 3) / "predictions",
        validation_prediction_root=derived_stage_root(base, 3) / "validation_predictions",
        mask_bundle_root=derived_stage_root(base, 4) / "mask_bundles",
        propensity_bundle_root=derived_stage_root(base, 4) / "propensity_bundles",
        stage03_manifest_path=base / "setup" / "run" / "manifests" / "stage03_model_run_index.parquet",
        stage04_mask_index_path=base / "setup" / "run" / "manifests" / "stage04_mask_index.parquet",
        stage04_mask_bundle_manifest_path=base / "setup" / "run" / "manifests" / "stage04_mask_bundle_manifest.parquet",
        stage04_propensity_bundle_manifest_path=base / "setup" / "run" / "manifests" / "stage04_propensity_bundle_manifest.parquet",
        derived_root=derived,
        metric_long_root=derived / "metric_long",
        decision_long_root=derived / "decision_long",
        metric_manifest_path=base / "setup" / "run" / "manifests" / "stage05_metric_manifest.parquet",
        decision_manifest_path=base / "setup" / "run" / "manifests" / "stage05_decision_manifest.parquet",
        deployment_threshold_path=derived / "deployment_thresholds.parquet",
        verification_path=base / "setup" / "run" / "verification" / "stage05_core_metrics.json",
        log_path=base / "setup" / "run" / "logs" / "stage05_core_metrics.log",
    )


def generator_sensitivity_paths(paths: Stage05Paths) -> Stage05Paths:
    """Return the Stage 05 paths of the policy-score generator sensitivity run.

    The inputs are those of the primary run.  Metric and decision files go to a
    sub-folder of the Stage 05 derived directory and are listed in manifests of
    their own, so every primary file and manifest stays as it is.
    """

    derived = paths.derived_root / GENERATOR_SENSITIVITY_DIRNAME
    manifest_root = paths.metric_manifest_path.parent
    return replace(
        paths,
        metric_long_root=derived / "metric_long",
        decision_long_root=derived / "decision_long",
        metric_manifest_path=manifest_root / "stage05_generator_sensitivity_metric_manifest.parquet",
        decision_manifest_path=manifest_root / "stage05_generator_sensitivity_decision_manifest.parquet",
        log_path=paths.log_path.with_name("stage05_generator_sensitivity.log"),
    )


def _relative(root: Path, path: Path) -> str:
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def _split_dir_name(split_id: str) -> str:
    return str(split_id).replace("::", "__")


def _partition_path(paths: Stage05Paths, task_id: str, split_id: str, partition: str) -> Path:
    return paths.partition_root / task_id / _split_dir_name(split_id) / f"{partition}.parquet"


def _prediction_path(paths: Stage05Paths, task_id: str, split_id: str, model_id: str) -> Path:
    return paths.prediction_root / task_id / _split_dir_name(split_id) / f"{model_id}.parquet"


def _validation_prediction_path(paths: Stage05Paths, task_id: str, split_id: str, model_id: str) -> Path:
    return paths.validation_prediction_root / task_id / _split_dir_name(split_id) / f"{model_id}.parquet"


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, default=str) + "\n")


def _active_stage_prefix() -> str:
    index = os.environ.get("SLMR_ACTIVE_STAGE_INDEX", "08")
    total = os.environ.get("SLMR_ACTIVE_STAGE_TOTAL", "14")
    name = os.environ.get("SLMR_ACTIVE_STAGE_NAME", "metrics_and_decisions")
    try:
        index = f"{int(index):02d}"
        total = f"{int(total):02d}"
    except ValueError:
        pass
    return f"[{index}/{total} {name}]"


def _stage04_passed(paths: Stage05Paths) -> bool:
    for name in ("stage04_policy_masks.json",):
        verification_path = paths.root / "setup" / "run" / "verification" / name
        if not verification_path.is_file():
            continue
        data = json.loads(verification_path.read_text())
        status = data.get("stage04_status") or data.get("status")
        if status == "PASS" and not data.get("blockers", []):
            return True
    return False


def _as_float_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value):
        return None
    return value


def _unpack_mask(mask_bits: bytes | bytearray | memoryview, row_count: int) -> np.ndarray:
    payload = bytes(mask_bits)
    mask = np.unpackbits(np.frombuffer(payload, dtype=np.uint8), bitorder="little")[: int(row_count)]
    if len(mask) != int(row_count):
        raise ConfigError(f"Packed mask length mismatch: got {len(mask)} expected {row_count}")
    return mask.astype(bool, copy=False)


def _positive_negative(y_true: np.ndarray) -> tuple[int, int]:
    positives = int(np.sum(y_true == 1))
    return positives, int(len(y_true) - positives)


def _confusion(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    y = y_true.astype(bool)
    p = y_pred.astype(bool)
    tp = int(np.sum(y & p))
    fp = int(np.sum(~y & p))
    fn = int(np.sum(y & ~p))
    tn = int(np.sum(~y & ~p))
    return tp, fp, fn, tn


def _utility_value(tp: int, fp: int, fn: int, tn: int, n: int, cost_ratio: int) -> float:
    del tp, tn
    if n <= 0:
        return float("nan")
    return -float(cost_ratio * fn + fp) / float(n)


def _ece10(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(y_true) == 0:
        return float("nan")
    bins = np.minimum(9, np.floor(np.clip(y_score, 0.0, 1.0) * 10.0).astype(int))
    out = 0.0
    for idx in range(10):
        in_bin = bins == idx
        count = int(np.sum(in_bin))
        if count == 0:
            continue
        out += (count / len(y_true)) * abs(float(np.mean(y_score[in_bin])) - float(np.mean(y_true[in_bin])))
    return float(out)


def _threshold_grid(scores: np.ndarray) -> np.ndarray:
    if len(scores) == 0:
        return np.array([DEPLOYMENT_THRESHOLD], dtype=np.float64)
    fixed = np.linspace(0.0, 1.0, 101, dtype=np.float64)
    quantiles = np.quantile(scores, np.linspace(0.0, 1.0, 21))
    return np.unique(np.clip(np.concatenate([fixed, quantiles, [DEPLOYMENT_THRESHOLD]]), 0.0, 1.0))


def _best_utility(y_true: np.ndarray, y_score: np.ndarray, cost_ratio: int) -> tuple[float | None, float | None]:
    if len(y_true) == 0:
        return None, None
    y_true = y_true.astype(np.int8, copy=False)
    y_score = y_score.astype(np.float64, copy=False)
    positives = int(y_true.sum())
    order = np.argsort(-y_score, kind="mergesort")
    sorted_scores = y_score[order]
    sorted_y = y_true[order]
    distinct_ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1, len(sorted_scores)]
    tp = np.cumsum(sorted_y)[distinct_ends - 1].astype(np.float64)
    predicted_positive = distinct_ends.astype(np.float64)
    fp = predicted_positive - tp
    fn = float(positives) - tp
    values = -((float(cost_ratio) * fn) + fp) / float(len(y_true))
    no_pred_value = -float(cost_ratio * positives) / float(len(y_true))
    if len(values) == 0 or no_pred_value > float(np.max(values)):
        return no_pred_value, 1.0
    best_idx = int(np.argmax(values))
    return float(values[best_idx]), float(sorted_scores[distinct_ends[best_idx] - 1])


def _utility_curve(
    y_true: np.ndarray,
    y_score: np.ndarray,
    grid: np.ndarray,
    cost_ratio: int,
) -> np.ndarray:
    if len(y_true) == 0:
        return np.full(len(grid), np.nan, dtype=np.float64)
    values = []
    for threshold in grid:
        tp, fp, fn, tn = _confusion(y_true, y_score >= float(threshold))
        values.append(_utility_value(tp, fp, fn, tn, len(y_true), cost_ratio))
    return np.asarray(values, dtype=np.float64)


def _best_validation_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    cost_ratio: int = PRIMARY_DEPLOYMENT_COST_RATIO,
) -> dict[str, Any]:
    grid = _threshold_grid(np.clip(y_score.astype(np.float64, copy=False), 0.0, 1.0))
    if len(y_true) == 0:
        return {
            "deployment_threshold": DEPLOYMENT_THRESHOLD,
            "validation_utility": None,
            "threshold_grid_size": int(len(grid)),
            "undefined_reason": "empty_validation",
        }
    values = _utility_curve(y_true.astype(np.int8, copy=False), y_score, grid, cost_ratio)
    best_idx = int(np.nanargmax(values))
    return {
        "deployment_threshold": float(grid[best_idx]),
        "validation_utility": float(values[best_idx]),
        "threshold_grid_size": int(len(grid)),
        "undefined_reason": None,
    }


def _f1_at_threshold(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> float | None:
    if len(y_true) == 0:
        return None
    tp, fp, fn, _ = _confusion(y_true, y_score >= threshold)
    denom = 2 * tp + fp + fn
    if denom == 0:
        return None
    return float((2 * tp) / denom)


def f1_threshold_sensitivity(y_true: np.ndarray, y_score: np.ndarray, base_threshold: float = DEPLOYMENT_THRESHOLD) -> float | None:
    values = [
        _f1_at_threshold(y_true, y_score, threshold)
        for threshold in (max(0.0, base_threshold - 0.05), base_threshold, min(1.0, base_threshold + 0.05))
    ]
    valid = [value for value in values if value is not None]
    if not valid:
        return None
    return float(max(valid) - min(valid))


def metric_direction(metric: MetricSpec | str) -> str:
    direction = metric.direction if isinstance(metric, MetricSpec) else str(metric)
    if direction not in {"higher", "lower"}:
        raise ConfigError(f"Unsupported metric direction: {direction}")
    return direction


def direction_adjusted_distortion(observed: float | None, reference: float | None, direction: str) -> float | None:
    observed = _as_float_or_none(observed)
    reference = _as_float_or_none(reference)
    if observed is None or reference is None:
        return None
    if metric_direction(direction) == "higher":
        return float(reference - observed)
    return float(observed - reference)


def _metric_result(metric_id: str, y_true: np.ndarray, y_score: np.ndarray, threshold: float = DEPLOYMENT_THRESHOLD) -> tuple[float | None, str | None]:
    n = int(len(y_true))
    if n == 0:
        return None, "empty_support"
    y_true = y_true.astype(np.int8, copy=False)
    y_score = np.clip(y_score.astype(np.float64, copy=False), 0.0, 1.0)
    y_pred = y_score >= threshold
    positives, negatives = _positive_negative(y_true)
    tp, fp, fn, tn = _confusion(y_true, y_pred)

    if metric_id == "auprc":
        if positives == 0:
            return None, "no_positive_class"
        return _ranking_metric_values(y_true, y_score, positives, negatives)["auprc"], None
    if metric_id == "auroc":
        if positives == 0 or negatives == 0:
            return None, "single_class"
        return _ranking_metric_values(y_true, y_score, positives, negatives)["auroc"], None
    if metric_id == "recall":
        if positives == 0:
            return None, "no_positives"
        return float(tp / positives), None
    if metric_id == "precision":
        predicted_positive = tp + fp
        if predicted_positive == 0:
            return None, "no_predicted_positives"
        return float(tp / predicted_positive), None
    if metric_id == "specificity":
        if negatives == 0:
            return None, "no_negatives"
        return float(tn / negatives), None
    if metric_id == "f1":
        denom = 2 * tp + fp + fn
        if denom == 0:
            return None, "zero_denominator"
        return float((2 * tp) / denom), None
    if metric_id == "balanced_accuracy":
        if positives == 0 or negatives == 0:
            return None, "single_class"
        return float(0.5 * ((tp / positives) + (tn / negatives))), None
    if metric_id == "mcc":
        denom = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
        if denom == 0:
            return None, "zero_denominator"
        return float(((tp * tn) - (fp * fn)) / math.sqrt(denom)), None
    if metric_id == "brier":
        return float(np.mean((y_score - y_true) ** 2)), None
    if metric_id == "ece10":
        return _ece10(y_true, y_score), None
    if metric_id == "log_loss":
        clipped = np.clip(y_score, 1.0e-15, 0.999999999999999)
        return float(-np.mean(y_true * np.log(clipped) + (1 - y_true) * np.log1p(-clipped))), None
    if metric_id == "missed_detection_rate":
        if positives == 0:
            return None, "no_positives"
        return float(fn / positives), None
    if metric_id == "false_alarm_rate":
        if negatives == 0:
            return None, "no_negatives"
        return float(fp / negatives), None
    if metric_id.startswith("cost_utility_"):
        ratio = int(metric_id.rsplit("_", 1)[-1])
        return _utility_value(tp, fp, fn, tn, n, ratio), None
    raise ConfigError(f"Unsupported metric id: {metric_id}")


def _ranking_metric_values(y_true: np.ndarray, y_score: np.ndarray, positives: int, negatives: int) -> dict[str, float | None]:
    out: dict[str, float | None] = {"auprc": None, "auroc": None}
    if positives > 0:
        desc_order = np.argsort(-y_score, kind="mergesort")
        sorted_scores = y_score[desc_order]
        sorted_y = y_true[desc_order].astype(np.float64, copy=False)
        distinct_ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1, len(sorted_scores)]
        tp = np.cumsum(sorted_y)[distinct_ends - 1]
        precision = tp / distinct_ends
        recall = tp / float(positives)
        out["auprc"] = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
    if positives > 0 and negatives > 0:
        asc_order = np.argsort(y_score, kind="mergesort")
        sorted_scores = y_score[asc_order]
        sorted_y = y_true[asc_order].astype(np.float64, copy=False)
        starts = np.r_[0, np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1]
        ends = np.r_[starts[1:], len(sorted_scores)]
        pos_counts = np.add.reduceat(sorted_y, starts)
        average_ranks = (starts.astype(np.float64) + 1.0 + ends.astype(np.float64)) / 2.0
        rank_sum = float(np.sum(pos_counts * average_ranks))
        out["auroc"] = float((rank_sum - positives * (positives + 1) / 2.0) / float(positives * negatives))
    return out


def compute_metric_set(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_specs: dict[str, MetricSpec],
    threshold: float = DEPLOYMENT_THRESHOLD,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    n = int(len(y_true))
    if n == 0:
        for metric_id, spec in metric_specs.items():
            out[metric_id] = {"value": None, "valid": False, "undefined_reason": "empty_support", "direction": spec.direction}
        return out
    y_true = y_true.astype(np.int8, copy=False)
    y_score = np.clip(y_score.astype(np.float64, copy=False), 0.0, 1.0)
    y_pred = y_score >= threshold
    positives, negatives = _positive_negative(y_true)
    tp, fp, fn, tn = _confusion(y_true, y_pred)
    ranking = _ranking_metric_values(y_true, y_score, positives, negatives)
    denom_mcc = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    for metric_id, spec in metric_specs.items():
        value: float | None
        reason: str | None = None
        if metric_id == "auprc":
            value = ranking["auprc"]
            reason = None if value is not None else "no_positive_class"
        elif metric_id == "auroc":
            value = ranking["auroc"]
            reason = None if value is not None else "single_class"
        elif metric_id == "recall":
            value = float(tp / positives) if positives else None
            reason = None if positives else "no_positives"
        elif metric_id == "precision":
            predicted_positive = tp + fp
            value = float(tp / predicted_positive) if predicted_positive else None
            reason = None if predicted_positive else "no_predicted_positives"
        elif metric_id == "specificity":
            value = float(tn / negatives) if negatives else None
            reason = None if negatives else "no_negatives"
        elif metric_id == "f1":
            denom = 2 * tp + fp + fn
            value = float((2 * tp) / denom) if denom else None
            reason = None if denom else "zero_denominator"
        elif metric_id == "balanced_accuracy":
            value = float(0.5 * ((tp / positives) + (tn / negatives))) if positives and negatives else None
            reason = None if positives and negatives else "single_class"
        elif metric_id == "mcc":
            value = float(((tp * tn) - (fp * fn)) / math.sqrt(denom_mcc)) if denom_mcc else None
            reason = None if denom_mcc else "zero_denominator"
        elif metric_id == "brier":
            value = float(np.mean((y_score - y_true) ** 2))
        elif metric_id == "ece10":
            value = _ece10(y_true, y_score)
        elif metric_id == "log_loss":
            clipped = np.clip(y_score, 1.0e-15, 0.999999999999999)
            value = float(-np.mean(y_true * np.log(clipped) + (1 - y_true) * np.log1p(-clipped)))
        elif metric_id == "missed_detection_rate":
            value = float(fn / positives) if positives else None
            reason = None if positives else "no_positives"
        elif metric_id == "false_alarm_rate":
            value = float(fp / negatives) if negatives else None
            reason = None if negatives else "no_negatives"
        elif metric_id.startswith("cost_utility_"):
            ratio = int(metric_id.rsplit("_", 1)[-1])
            value = _utility_value(tp, fp, fn, tn, n, ratio)
        else:
            raise ConfigError(f"Unsupported metric id: {metric_id}")
        out[metric_id] = {
            "value": _as_float_or_none(value),
            "valid": reason is None,
            "undefined_reason": reason,
            "direction": spec.direction,
        }
    return out


def _metric_row(
    base: dict[str, Any],
    metric_id: str,
    spec: MetricSpec,
    reference: dict[str, Any],
    observed: dict[str, Any],
    random_abs_distortion: float | None,
    random_missing: bool,
) -> dict[str, Any]:
    signed = direction_adjusted_distortion(observed["value"], reference["value"], spec.direction)
    absolute = abs(signed) if signed is not None else None
    if absolute is None:
        excess = None
        excess_reason = "distortion_undefined"
    elif random_abs_distortion is None:
        excess = None
        excess_reason = "same_budget_random_comparator_missing" if random_missing else "random_distortion_undefined"
    else:
        excess = float(absolute - random_abs_distortion)
        excess_reason = None
    undefined_reason = observed["undefined_reason"]
    if undefined_reason is None and not observed["valid"]:
        undefined_reason = "metric_invalid_unknown"
    return {
        **base,
        "metric_id": metric_id,
        "metric_family": spec.family,
        "metric_direction": spec.direction,
        "reference_metric_value": reference["value"],
        "observed_metric_value": observed["value"],
        "reference_metric_valid": bool(reference["valid"]),
        "observed_metric_valid": bool(observed["valid"]),
        "undefined_reason": undefined_reason,
        "reference_undefined_reason": reference["undefined_reason"],
        "signed_distortion": signed,
        "absolute_distortion": absolute,
        "same_budget_random_absolute_distortion": random_abs_distortion,
        "same_budget_random_excess_distortion": excess,
        "same_budget_random_excess_undefined_reason": excess_reason,
    }


def _rank_key(value: float | None, direction: str) -> float:
    value = _as_float_or_none(value)
    if value is None:
        return -float("inf")
    return value if direction == "higher" else -value


def _metric_rank_key(result: dict[str, Any], direction: str) -> float:
    if not bool(result.get("valid", False)):
        return -float("inf")
    return _rank_key(result.get("value"), direction)


def _model_ranking_decision_rows(
    base: dict[str, Any],
    model_ids: list[str],
    reference_by_model: dict[str, dict[str, dict[str, Any]]],
    observed_by_model: dict[str, dict[str, dict[str, Any]]],
    selection_metric_id: str,
    metric_specs: dict[str, MetricSpec],
    selection_role: str,
) -> list[dict[str, Any]]:
    spec = metric_specs[selection_metric_id]
    direction = spec.direction
    ref_ranked = sorted(model_ids, key=lambda model_id: (-_metric_rank_key(reference_by_model[model_id][selection_metric_id], direction), model_id))
    obs_ranked = sorted(model_ids, key=lambda model_id: (-_metric_rank_key(observed_by_model[model_id][selection_metric_id], direction), model_id))
    ref_top = (
        ref_ranked[0]
        if ref_ranked
        and _metric_rank_key(
            reference_by_model[ref_ranked[0]][selection_metric_id], direction
        )
        != -float("inf")
        else None
    )
    obs_top = (
        obs_ranked[0]
        if obs_ranked
        and _metric_rank_key(
            observed_by_model[obs_ranked[0]][selection_metric_id], direction
        )
        != -float("inf")
        else None
    )
    pairwise_total = 0
    pairwise_flips = 0
    for left_idx, left in enumerate(model_ids):
        for right in model_ids[left_idx + 1 :]:
            ref_cmp = _metric_rank_key(reference_by_model[left][selection_metric_id], direction) - _metric_rank_key(
                reference_by_model[right][selection_metric_id], direction
            )
            obs_cmp = _metric_rank_key(observed_by_model[left][selection_metric_id], direction) - _metric_rank_key(
                observed_by_model[right][selection_metric_id], direction
            )
            if (
                ref_cmp == 0
                or obs_cmp == 0
                or not np.isfinite(ref_cmp)
                or not np.isfinite(obs_cmp)
            ):
                continue
            pairwise_total += 1
            pairwise_flips += int((ref_cmp > 0) != (obs_cmp > 0))
    regret = None
    if ref_top is not None and obs_top is not None:
        regret = direction_adjusted_distortion(
            reference_by_model[obs_top][selection_metric_id]["value"],
            reference_by_model[ref_top][selection_metric_id]["value"],
            direction,
        )
    return [
        {
            **base,
            "decision_type": "model_ranking",
            "selection_role": selection_role,
            "model_id": None,
            "selection_metric_id": selection_metric_id,
            "reference_top_model_id": ref_top,
            "observed_top_model_id": obs_top,
            "top1_flip": bool(ref_top != obs_top),
            "topk": TOP_K,
            "reference_top_in_observed_topk": bool(ref_top in set(obs_ranked[:TOP_K])) if ref_top is not None else None,
            "pairwise_flip_count": int(pairwise_flips),
            "pairwise_comparable_count": int(pairwise_total),
            "pairwise_flip_rate": float(pairwise_flips / pairwise_total) if pairwise_total else None,
            "model_selection_regret": regret,
            "classification_threshold_regret": None,
            "f1_threshold_sensitivity": None,
            "observed_action_oracle_label_used": False,
            "undefined_reason": None if ref_top is not None and obs_top is not None else "no_valid_model_ranking",
        }
    ]


def _threshold_decision_rows(
    base: dict[str, Any],
    model_id: str,
    y_true: np.ndarray,
    y_score: np.ndarray,
    selected: np.ndarray,
    validation_score: np.ndarray,
    deployment_threshold: float,
    threshold_info: dict[str, Any],
) -> list[dict[str, Any]]:
    y_obs = y_true[selected]
    score_obs = y_score[selected]
    grid = _threshold_grid(validation_score)
    sensitivity = f1_threshold_sensitivity(y_obs, score_obs, deployment_threshold)
    fixed_utility = _metric_result(
        "cost_utility_10",
        y_obs,
        score_obs,
        DEPLOYMENT_THRESHOLD,
    )[0]
    best_observed_utility, _ = _best_utility(
        y_obs,
        score_obs,
        PRIMARY_DEPLOYMENT_COST_RATIO,
    )
    fixed_threshold_gap = (
        None
        if fixed_utility is None or best_observed_utility is None
        else float(best_observed_utility - fixed_utility)
    )
    full_alias = bool(np.all(selected))
    rows: list[dict[str, Any]] = []
    for cost_ratio in THRESHOLD_REGRET_COST_RATIOS:
        full_curve = _utility_curve(y_true, y_score, grid, cost_ratio)
        oracle_idx = int(np.nanargmax(full_curve))
        oracle_threshold = float(grid[oracle_idx])
        oracle_utility = float(full_curve[oracle_idx])
        if len(y_obs):
            observed_curve = (
                full_curve
                if full_alias
                else _utility_curve(y_obs, score_obs, grid, cost_ratio)
            )
            selective_idx = oracle_idx if full_alias else int(np.nanargmax(observed_curve))
            selective_threshold = float(grid[selective_idx])
            selective_observed_utility = float(observed_curve[selective_idx])
            full_utility_at_selective = float(full_curve[selective_idx])
            regret = float(max(0.0, oracle_utility - full_utility_at_selective))
            reason = None
        else:
            selective_threshold = None
            selective_observed_utility = None
            full_utility_at_selective = None
            regret = None
            reason = "empty_support"
        rows.append(
            {
                **base,
                "decision_type": "classification_threshold",
                "selection_role": "primary" if cost_ratio == PRIMARY_DEPLOYMENT_COST_RATIO else "sensitivity",
                "model_id": model_id,
                # The submitted analysis reports the cost-10 utility scale for this
                # endpoint and identifies sensitivity ratios through cost_ratio.
                "selection_metric_id": "cost_utility_10",
                "cost_ratio": int(cost_ratio),
                "reference_top_model_id": None,
                "observed_top_model_id": None,
                "top1_flip": None,
                "topk": None,
                "reference_top_in_observed_topk": None,
                "pairwise_flip_count": None,
                "pairwise_comparable_count": None,
                "pairwise_flip_rate": None,
                "model_selection_regret": None,
                "classification_threshold_regret": regret,
                "fixed_threshold_optimization_gap_diagnostic": (
                    fixed_threshold_gap
                ),
                "f1_threshold_sensitivity": sensitivity,
                "threshold_grid_rule": THRESHOLD_GRID_RULE,
                "threshold_grid_size": int(len(grid)),
                "oracle_threshold": oracle_threshold,
                "selective_threshold": selective_threshold,
                "oracle_full_evaluation_utility": oracle_utility,
                "selective_observed_utility": selective_observed_utility,
                "full_evaluation_utility_at_selective_threshold": full_utility_at_selective,
                "deployment_threshold": float(deployment_threshold),
                "deployment_threshold_source": "validation_selected_cost_utility_10",
                "deployment_threshold_grid_rule": THRESHOLD_GRID_RULE,
                "deployment_threshold_grid_size": int(threshold_info["threshold_grid_size"]),
                "deployment_validation_utility_10": threshold_info["validation_utility"],
                "observed_action_oracle_label_used": False,
                "undefined_reason": reason,
            }
        )
    return rows


def _load_targets(
    paths: Stage05Paths,
    spec: DatasetSpec,
    task_id: str,
    split_id: str,
) -> tuple[list[str], np.ndarray, list[str], np.ndarray]:
    frames = {
        part: pd.read_parquet(_partition_path(paths, task_id, split_id, part), columns=["row_id", spec.target])
        for part in ("train", "validation", "evaluation")
    }
    reference_y = pd.concat([frames["train"][spec.target], frames["validation"][spec.target], frames["evaluation"][spec.target]], ignore_index=True)
    y_validation = _binary_target(frames["validation"][spec.target], spec, reference_y).to_numpy(dtype=np.int8)
    y_evaluation = _binary_target(frames["evaluation"][spec.target], spec, reference_y).to_numpy(dtype=np.int8)
    return (
        frames["validation"]["row_id"].astype(str).tolist(),
        y_validation,
        frames["evaluation"]["row_id"].astype(str).tolist(),
        y_evaluation,
    )


def _load_y_true(paths: Stage05Paths, spec: DatasetSpec, task_id: str, split_id: str) -> tuple[list[str], np.ndarray]:
    _, _, evaluation_row_ids, y_evaluation = _load_targets(paths, spec, task_id, split_id)
    return evaluation_row_ids, y_evaluation


def _load_predictions(paths: Stage05Paths, task_id: str, split_id: str, model_ids: list[str], row_ids: list[str]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for model_id in model_ids:
        frame = pd.read_parquet(_prediction_path(paths, task_id, split_id, model_id), columns=["row_id", "y_score"])
        if frame["row_id"].astype(str).tolist() != row_ids:
            raise ConfigError(f"Stage 05 row_id mismatch for {task_id} {split_id} {model_id}")
        out[model_id] = np.clip(frame["y_score"].astype(float).to_numpy(), 0.0, 1.0)
    return out


def _load_validation_predictions(
    paths: Stage05Paths,
    task_id: str,
    split_id: str,
    model_ids: list[str],
    row_ids: list[str],
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for model_id in model_ids:
        path = _validation_prediction_path(paths, task_id, split_id, model_id)
        frame = pd.read_parquet(path, columns=["row_id", "y_score"])
        if frame["row_id"].astype(str).tolist() != row_ids:
            raise ConfigError(
                f"Stage 05 validation row_id mismatch for {task_id} {split_id} {model_id}"
            )
        out[model_id] = np.clip(frame["y_score"].astype(float).to_numpy(), 0.0, 1.0)
    return out


def _metric_schema() -> dict[str, str]:
    return {
        "run_id": "string",
        "stage": "string",
        "cache_version": "string",
        "task_id": "string",
        "split_id": "string",
        "split_index": "int64",
        "model_id": "string",
        "mask_id": "string",
        "mask_scope": "string",
        "policy_id": "string",
        "budget": "float64",
        "mask_repeat": "int64",
        "policy_score_generator": "string",
        "metric_id": "string",
        "metric_family": "string",
        "metric_direction": "string",
        "reference_metric_value": "float64 nullable",
        "observed_metric_value": "float64 nullable",
        "signed_distortion": "float64 nullable; positive means observed is worse than reference after direction adjustment",
        "absolute_distortion": "float64 nullable",
        "same_budget_random_excess_distortion": "float64 nullable",
        "deployment_threshold": "float64",
        "deployment_threshold_source": "string",
        "undefined_reason": "string nullable",
        "observed_selected_n": "int64",
        "observed_positive_n": "int64",
        "observed_negative_n": "int64",
    }


def _decision_schema() -> dict[str, str]:
    return {
        "run_id": "string",
        "stage": "string",
        "cache_version": "string",
        "task_id": "string",
        "split_id": "string",
        "split_index": "int64",
        "decision_type": "string",
        "selection_role": "string",
        "model_id": "string nullable",
        "mask_id": "string",
        "policy_id": "string",
        "budget": "float64",
        "mask_repeat": "int64",
        "selection_metric_id": "string",
        "top1_flip": "bool nullable",
        "pairwise_flip_count": "int64 nullable",
        "model_selection_regret": "float64 nullable",
        "classification_threshold_regret": "float64 nullable",
        "fixed_threshold_optimization_gap_diagnostic": (
            "float64 nullable"
        ),
        "f1_threshold_sensitivity": "float64 nullable",
        "cost_ratio": "int64 nullable",
        "threshold_grid_rule": "string nullable",
        "threshold_grid_size": "int64 nullable",
        "oracle_threshold": "float64 nullable",
        "selective_threshold": "float64 nullable",
        "oracle_full_evaluation_utility": "float64 nullable",
        "selective_observed_utility": "float64 nullable",
        "full_evaluation_utility_at_selective_threshold": "float64 nullable",
        "deployment_threshold": "float64 nullable",
        "deployment_threshold_source": "string nullable",
        "observed_action_oracle_label_used": "bool",
        "undefined_reason": "string nullable",
    }


def _write_split_outputs(
    paths: Stage05Paths,
    task_id: str,
    split_id: str,
    split_index: int,
    mask_rows: pd.DataFrame,
    mask_bundle: pd.DataFrame,
    spec: DatasetSpec,
    model_ids: list[str],
    metric_specs: dict[str, MetricSpec],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, int]]:
    validation_row_ids, y_validation, row_ids, y_true = _load_targets(
        paths, spec, task_id, split_id
    )
    scores_by_model = _load_predictions(paths, task_id, split_id, model_ids, row_ids)
    validation_scores_by_model = _load_validation_predictions(
        paths, task_id, split_id, model_ids, validation_row_ids
    )
    threshold_info_by_model = {
        model_id: _best_validation_threshold(
            y_validation,
            validation_scores_by_model[model_id],
        )
        for model_id in model_ids
    }
    deployment_thresholds = {
        model_id: float(info["deployment_threshold"])
        for model_id, info in threshold_info_by_model.items()
    }
    threshold_rows = [
        {
            "run_id": RUN_ID,
            "stage": "05",
            "cache_version": STAGE05_VERSION,
            "task_id": task_id,
            "split_id": split_id,
            "split_index": int(split_index),
            "model_id": model_id,
            "cost_ratio": PRIMARY_DEPLOYMENT_COST_RATIO,
            "deployment_threshold": deployment_thresholds[model_id],
            "threshold_source": "validation_selected_cost_utility_10",
            "validation_utility_10": threshold_info_by_model[model_id][
                "validation_utility"
            ],
            "threshold_grid_size": int(
                threshold_info_by_model[model_id]["threshold_grid_size"]
            ),
            "threshold_grid_rule": THRESHOLD_GRID_RULE,
            "validation_rows": int(len(y_validation)),
            "validation_positive_n": int(y_validation.sum()),
            "validation_negative_n": int(
                len(y_validation) - int(y_validation.sum())
            ),
            "undefined_reason": threshold_info_by_model[model_id][
                "undefined_reason"
            ],
            "validation_prediction_path": _relative(
                paths.root,
                _validation_prediction_path(paths, task_id, split_id, model_id),
            ),
            "validation_prediction_sha256": sha256_file(
                _validation_prediction_path(paths, task_id, split_id, model_id)
            ),
            "generated_at_utc": utc_now(),
        }
        for model_id in model_ids
    ]
    mask_lookup = {str(row["mask_id"]): row["mask_bits_little"] for _, row in mask_bundle.iterrows()}
    full_mask = np.ones(len(y_true), dtype=bool)
    reference_by_model = {
        model_id: compute_metric_set(
            y_true,
            scores_by_model[model_id],
            metric_specs,
            deployment_thresholds[model_id],
        )
        for model_id in model_ids
    }
    random_abs: dict[tuple[str, float, int, str], float | None] = {}
    observed_cache: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    threshold_decision_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}
    selected_cache: dict[str, np.ndarray] = {}
    metric_rows: list[dict[str, Any]] = []
    decision_rows: list[dict[str, Any]] = []
    counts = {
        "model_mask_cells": 0,
        "metric_rows": 0,
        "decision_rows": 0,
        "undefined_reason_missing": 0,
        "invalid_to_zero_replacements": 0,
        "direction_mismatches": 0,
        "random_pairing_missing": 0,
        "observed_action_oracle_label_use": 0,
        "terminal_complete_cells": 0,
        "terminal_failed_cells": 0,
    }

    for _, mask_row in mask_rows.sort_values(["policy_id", "budget", "mask_repeat"], kind="mergesort").iterrows():
        mask_id = str(mask_row["mask_id"])
        if mask_id not in selected_cache:
            selected_cache[mask_id] = full_mask if bool(mask_row["is_logical_alias"]) else _unpack_mask(mask_lookup[mask_id], int(mask_row["row_count"]))
        selected = selected_cache[mask_id]
        selected_n = int(selected.sum())
        observed_positive_n = int(y_true[selected].sum()) if selected_n else 0
        observed_negative_n = int(selected_n - observed_positive_n)
        observed_by_model: dict[str, dict[str, dict[str, Any]]] = {}
        is_full_alias = bool(mask_row["is_logical_alias"])
        for model_id in model_ids:
            observed = (
                reference_by_model[model_id]
                if is_full_alias
                else compute_metric_set(
                    y_true[selected],
                    scores_by_model[model_id][selected],
                    metric_specs,
                    deployment_thresholds[model_id],
                )
            )
            observed_by_model[model_id] = observed
            observed_cache[(mask_id, model_id)] = observed
            if str(mask_row["policy_id"]) == "P1":
                for metric_id, spec in metric_specs.items():
                    signed = direction_adjusted_distortion(observed[metric_id]["value"], reference_by_model[model_id][metric_id]["value"], spec.direction)
                    random_abs[(model_id, float(mask_row["budget"]), int(mask_row["mask_repeat"]), metric_id)] = (
                        abs(signed) if signed is not None else None
                    )

        ranking_base = {
            "run_id": RUN_ID,
            "stage": "05",
            "cache_version": STAGE05_VERSION,
            "task_id": task_id,
            "split_id": split_id,
            "split_index": int(split_index),
            "mask_id": mask_id,
            "mask_scope": str(mask_row["mask_scope"]),
            "policy_id": str(mask_row["policy_id"]),
            "budget": float(mask_row["budget"]),
            "mask_repeat": int(mask_row["mask_repeat"]),
            "policy_score_generator": str(mask_row["policy_score_generator"]),
            "observed_selected_n": selected_n,
            "observed_positive_n": observed_positive_n,
            "observed_negative_n": observed_negative_n,
        }
        decision_rows.extend(
            _model_ranking_decision_rows(
                ranking_base,
                model_ids,
                reference_by_model,
                observed_by_model,
                PRIMARY_SELECTION_METRIC_ID,
                metric_specs,
                "primary",
            )
        )
        decision_rows.extend(
            _model_ranking_decision_rows(
                ranking_base,
                model_ids,
                reference_by_model,
                observed_by_model,
                SENSITIVITY_SELECTION_METRIC_ID,
                metric_specs,
                "sensitivity",
            )
        )

        for model_id in model_ids:
            base = {**ranking_base, "model_id": model_id}
            threshold_signature = "full_reference" if is_full_alias else mask_id
            threshold_key = (threshold_signature, model_id)
            if threshold_key not in threshold_decision_cache:
                threshold_decision_cache[threshold_key] = _threshold_decision_rows(
                    {},
                    model_id,
                    y_true,
                    scores_by_model[model_id],
                    selected,
                    validation_scores_by_model[model_id],
                    deployment_thresholds[model_id],
                    threshold_info_by_model[model_id],
                )
            decision_rows.extend(
                {
                    **ranking_base,
                    **threshold_row,
                }
                for threshold_row in threshold_decision_cache[threshold_key]
            )
            for metric_id, spec in metric_specs.items():
                random_key = (model_id, float(mask_row["budget"]), int(mask_row["mask_repeat"]), metric_id)
                missing = random_key not in random_abs
                if missing:
                    counts["random_pairing_missing"] += 1
                metric_row = _metric_row(
                    base,
                    metric_id,
                    spec,
                    reference_by_model[model_id][metric_id],
                    observed_by_model[model_id][metric_id],
                    random_abs.get(random_key),
                    missing,
                )
                metric_row["deployment_threshold"] = deployment_thresholds[
                    model_id
                ]
                metric_row[
                    "deployment_threshold_source"
                ] = "validation_selected_cost_utility_10"
                if (not metric_row["observed_metric_valid"]) and not metric_row["undefined_reason"]:
                    counts["undefined_reason_missing"] += 1
                if metric_row["observed_metric_value"] == 0.0 and metric_row["undefined_reason"]:
                    counts["invalid_to_zero_replacements"] += 1
                check_signed = direction_adjusted_distortion(
                    metric_row["observed_metric_value"], metric_row["reference_metric_value"], metric_row["metric_direction"]
                )
                if check_signed != metric_row["signed_distortion"]:
                    counts["direction_mismatches"] += 1
                metric_rows.append(metric_row)
            counts["model_mask_cells"] += 1
            counts["terminal_complete_cells"] += 1

    metric_frame = pd.DataFrame(metric_rows)
    decision_frame = pd.DataFrame(decision_rows)
    safe_split = _split_dir_name(split_id)
    metric_path = paths.metric_long_root / task_id / f"{safe_split}.parquet"
    decision_path = paths.decision_long_root / task_id / f"{safe_split}.parquet"
    atomic_write_parquet(metric_path, metric_frame)
    atomic_write_parquet(decision_path, decision_frame)
    counts["metric_rows"] = int(len(metric_frame))
    counts["decision_rows"] = int(len(decision_frame))
    counts["observed_action_oracle_label_use"] += int(decision_frame["observed_action_oracle_label_used"].fillna(False).sum())
    metric_manifest = {
        "task_id": task_id,
        "split_id": split_id,
        "split_index": int(split_index),
        "metric_path": _relative(paths.root, metric_path),
        "metric_rows": int(len(metric_frame)),
        "metric_sha256": sha256_file(metric_path),
    }
    decision_manifest = {
        "task_id": task_id,
        "split_id": split_id,
        "split_index": int(split_index),
        "decision_path": _relative(paths.root, decision_path),
        "decision_rows": int(len(decision_frame)),
        "decision_sha256": sha256_file(decision_path),
    }
    return metric_manifest, decision_manifest, threshold_rows, counts


def select_generator_sensitivity_masks(
    mask_index: pd.DataFrame,
    task_splits: Iterable[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """Select the masks of the policy-score generator sensitivity run.

    The selection holds every mask drawn with the second policy-score
    generator and, for each task-split, the primary random-policy masks of the
    same budgets.  The random policy uses no policy score, so its masks are
    shared by both generators and supply the same-budget random comparator.
    ``task_splits`` restricts the selection to the given (task, split) pairs.
    """

    scope = mask_index["mask_scope"].astype(str)
    sensitivity = mask_index[
        (scope == GENERATOR_SENSITIVITY_MASK_SCOPE)
        & (mask_index["policy_score_generator"].astype(str) == SENSITIVITY_GENERATOR)
    ]
    shared = mask_index[
        (scope == PRIMARY_MASK_SCOPE)
        & (mask_index["policy_id"].astype(str) == SHARED_RANDOM_POLICY_ID)
    ]
    budget_keys = ["task_id", "split_id", "budget"]
    shared = shared[
        pd.MultiIndex.from_frame(shared[budget_keys]).isin(
            pd.MultiIndex.from_frame(sensitivity[budget_keys].drop_duplicates())
        )
    ]
    selected = pd.concat([shared, sensitivity], ignore_index=True)
    if task_splits is not None:
        allowed = {(str(task_id), str(split_id)) for task_id, split_id in task_splits}
        keep = np.fromiter(
            (
                (str(task_id), str(split_id)) in allowed
                for task_id, split_id in zip(selected["task_id"], selected["split_id"])
            ),
            dtype=bool,
            count=len(selected),
        )
        selected = selected[keep]
    return selected.sort_values(
        ["task_id", "split_index", "policy_id", "budget", "mask_repeat", "mask_id"],
        kind="mergesort",
    ).reset_index(drop=True)


def _frame_differences(
    left: pd.DataFrame,
    right: pd.DataFrame,
    tolerance: float = SHARED_ROW_IDENTITY_TOLERANCE,
) -> dict[str, Any]:
    """Count cell differences between two frames that share the row order."""

    out: dict[str, Any] = {
        "left_rows": int(len(left)),
        "right_rows": int(len(right)),
        "columns_equal": list(left.columns) == list(right.columns),
        "null_mismatches": 0,
        "numeric_mismatches": 0,
        "categorical_mismatches": 0,
        "max_absolute_difference": 0.0,
    }
    if not out["columns_equal"] or len(left) != len(right):
        return out
    for column in left.columns:
        lhs = left[column].reset_index(drop=True)
        rhs = right[column].reset_index(drop=True)
        lhs_null = lhs.isna()
        rhs_null = rhs.isna()
        out["null_mismatches"] += int((lhs_null != rhs_null).sum())
        both = ~(lhs_null | rhs_null)
        if not bool(both.any()):
            continue
        if pd.api.types.is_numeric_dtype(lhs) and pd.api.types.is_numeric_dtype(rhs):
            delta = np.abs(
                lhs[both].to_numpy(dtype=np.float64)
                - rhs[both].to_numpy(dtype=np.float64)
            )
            out["numeric_mismatches"] += int(np.sum(delta > tolerance))
            out["max_absolute_difference"] = max(
                out["max_absolute_difference"], float(np.max(delta))
            )
        else:
            out["categorical_mismatches"] += int(
                (lhs[both].astype(str) != rhs[both].astype(str)).sum()
            )
    return out


def _shared_random_policy_identity(primary_path: Path, sensitivity_path: Path) -> dict[str, Any]:
    """Compare the shared random-policy rows of a primary and a sensitivity file.

    Both files were written by ``_write_split_outputs``; the random-policy
    masks are the same in both, so their rows must agree column by column.
    """

    row_filter = [("policy_id", "==", SHARED_RANDOM_POLICY_ID)]
    primary = pd.read_parquet(primary_path, filters=row_filter)
    sensitivity = pd.read_parquet(sensitivity_path, filters=row_filter)
    primary_masks = set(primary["mask_id"].astype(str))
    sensitivity_masks = set(sensitivity["mask_id"].astype(str))
    shared_masks = primary_masks & sensitivity_masks
    keys = [
        column
        for column in ("mask_id", "decision_type", "selection_role", "model_id", "metric_id", "cost_ratio")
        if column in primary.columns and column in sensitivity.columns
    ]
    ordered = [
        frame[frame["mask_id"].astype(str).isin(shared_masks)]
        .sort_values(keys, kind="mergesort", na_position="first")
        .reset_index(drop=True)
        for frame in (primary, sensitivity)
    ]
    out = _frame_differences(ordered[0], ordered[1])
    out["shared_masks"] = int(len(shared_masks))
    out["sensitivity_only_masks"] = int(len(sensitivity_masks - primary_masks))
    out["mismatches"] = int(
        int(not out["columns_equal"])
        + int(out["left_rows"] != out["right_rows"])
        + out["null_mismatches"]
        + out["numeric_mismatches"]
        + out["categorical_mismatches"]
    )
    return out


def _run_generator_sensitivity(
    paths: Stage05Paths,
    mask_index: pd.DataFrame,
    primary_masks: pd.DataFrame,
    primary_metric_manifest: list[dict[str, Any]],
    primary_decision_manifest: list[dict[str, Any]],
    primary_threshold_rows: list[dict[str, Any]],
    mask_bundle_by_task: dict[str, pd.DataFrame],
    specs: dict[str, DatasetSpec],
    model_ids: list[str],
    metric_specs: dict[str, MetricSpec],
    limited: bool,
) -> dict[str, Any]:
    """Compute metrics and decisions on the second generator's masks.

    The computation is the primary one, ``_write_split_outputs``, applied to
    the selection of ``select_generator_sensitivity_masks`` for the task-splits
    the primary run covered.  No primary output is rewritten.
    """

    sensitivity_paths = generator_sensitivity_paths(paths)
    sensitivity_paths.log_path.parent.mkdir(parents=True, exist_ok=True)
    sensitivity_paths.log_path.write_text("", encoding="utf-8")

    primary_task_splits = {
        (str(task_id), str(split_id))
        for task_id, split_id in zip(primary_masks["task_id"], primary_masks["split_id"])
    }
    selected = select_generator_sensitivity_masks(mask_index, primary_task_splits)
    sensitivity_mask_rows = int((selected["mask_scope"] == GENERATOR_SENSITIVITY_MASK_SCOPE).sum())
    shared_mask_rows = int(len(selected) - sensitivity_mask_rows)

    primary_paths = {
        "metric": {
            (str(row["task_id"]), str(row["split_id"])): str(row["metric_path"])
            for row in primary_metric_manifest
        },
        "decision": {
            (str(row["task_id"]), str(row["split_id"])): str(row["decision_path"])
            for row in primary_decision_manifest
        },
    }
    primary_thresholds = {
        (str(row["task_id"]), str(row["split_id"]), str(row["model_id"])): (
            row["deployment_threshold"],
            row["validation_utility_10"],
            row["threshold_grid_size"],
        )
        for row in primary_threshold_rows
    }

    metric_manifest_rows: list[dict[str, Any]] = []
    decision_manifest_rows: list[dict[str, Any]] = []
    aggregate = {
        "model_mask_cells": 0,
        "metric_rows": 0,
        "decision_rows": 0,
        "undefined_reason_missing": 0,
        "invalid_to_zero_replacements": 0,
        "direction_mismatches": 0,
        "random_pairing_missing": 0,
        "observed_action_oracle_label_use": 0,
        "terminal_complete_cells": 0,
        "terminal_failed_cells": 0,
    }
    identity = {
        table: {
            "files_compared": 0,
            "files_without_primary": 0,
            "rows_compared": 0,
            "shared_masks": 0,
            "sensitivity_only_masks": 0,
            "null_mismatches": 0,
            "numeric_mismatches": 0,
            "categorical_mismatches": 0,
            "mismatches": 0,
            "max_absolute_difference": 0.0,
        }
        for table in ("metric", "decision")
    }
    threshold_mismatches = 0
    threshold_rows_compared = 0
    task_diagnostics: list[dict[str, Any]] = []

    split_groups = selected.groupby(["task_id", "split_id", "split_index"], sort=False)
    total_task_splits = int(split_groups.ngroups)
    prefix = _active_stage_prefix()
    print(
        f"{prefix} [GENERATOR SENSITIVITY WORK PLAN] "
        f"task_splits={total_task_splits} | masks={len(selected)}",
        file=sys.stderr,
        flush=True,
    )
    for split_number, (
        (task_id, split_id, split_index),
        split_masks,
    ) in enumerate(split_groups, start=1):
        task_id = str(task_id)
        split_id = str(split_id)
        if task_id not in specs:
            raise ConfigError(f"Missing dataset spec for Stage 05 task: {task_id}")
        _append_jsonl(
            sensitivity_paths.log_path,
            {"event": "split_start", "generated_at_utc": utc_now(), "task_id": task_id, "split_id": split_id},
        )
        try:
            metric_manifest, decision_manifest, threshold_rows, counts = _write_split_outputs(
                sensitivity_paths,
                task_id,
                split_id,
                int(split_index),
                split_masks,
                mask_bundle_by_task[task_id],
                specs[task_id],
                model_ids,
                metric_specs,
            )
        except Exception as exc:
            raise ConfigError(
                f"Stage 05 generator sensitivity failed for {task_id} {split_id}: {exc}"
            ) from exc
        metric_manifest_rows.append(metric_manifest)
        decision_manifest_rows.append(decision_manifest)
        for key in aggregate:
            aggregate[key] += int(counts.get(key, 0))

        for row in threshold_rows:
            threshold_rows_compared += 1
            expected = primary_thresholds.get((task_id, split_id, str(row["model_id"])))
            actual = (
                row["deployment_threshold"],
                row["validation_utility_10"],
                row["threshold_grid_size"],
            )
            if expected != actual:
                threshold_mismatches += 1

        split_identity: dict[str, Any] = {}
        for table, manifest_row, path_key in (
            ("metric", metric_manifest, "metric_path"),
            ("decision", decision_manifest, "decision_path"),
        ):
            primary_path = primary_paths[table].get((task_id, split_id))
            if primary_path is None:
                identity[table]["files_without_primary"] += 1
                split_identity[table] = {"primary_file": None}
                continue
            differences = _shared_random_policy_identity(
                paths.root / primary_path,
                paths.root / str(manifest_row[path_key]),
            )
            identity[table]["files_compared"] += 1
            identity[table]["rows_compared"] += int(differences["right_rows"])
            for key in (
                "shared_masks",
                "sensitivity_only_masks",
                "null_mismatches",
                "numeric_mismatches",
                "categorical_mismatches",
                "mismatches",
            ):
                identity[table][key] += int(differences[key])
            identity[table]["max_absolute_difference"] = max(
                identity[table]["max_absolute_difference"],
                float(differences["max_absolute_difference"]),
            )
            split_identity[table] = {
                "rows_compared": int(differences["right_rows"]),
                "shared_masks": int(differences["shared_masks"]),
                "mismatches": int(differences["mismatches"]),
            }

        task_diagnostics.append(
            {
                "task_id": task_id,
                "split_id": split_id,
                "counts": counts,
                "shared_random_policy_identity": split_identity,
            }
        )
        _append_jsonl(
            sensitivity_paths.log_path,
            {
                "event": "split_complete",
                "generated_at_utc": utc_now(),
                "task_id": task_id,
                "split_id": split_id,
                "counts": counts,
                "shared_random_policy_identity": split_identity,
            },
        )
        print(
            f"{prefix} [GENERATOR SENSITIVITY TASK-SPLIT COMPLETE] "
            f"{split_number}/{total_task_splits} "
            f"({100.0 * split_number / total_task_splits:.1f}%) | "
            f"task={task_id} split={split_id} | "
            f"remaining_task_splits={total_task_splits - split_number}",
            file=sys.stderr,
            flush=True,
        )

    metric_manifest_frame = pd.DataFrame(
        metric_manifest_rows,
        columns=["task_id", "split_id", "split_index", "metric_path", "metric_rows", "metric_sha256"],
    )
    decision_manifest_frame = pd.DataFrame(
        decision_manifest_rows,
        columns=["task_id", "split_id", "split_index", "decision_path", "decision_rows", "decision_sha256"],
    )
    atomic_write_parquet(sensitivity_paths.metric_manifest_path, metric_manifest_frame)
    atomic_write_parquet(sensitivity_paths.decision_manifest_path, decision_manifest_frame)

    covered_task_splits = {
        (str(row["task_id"]), str(row["split_id"])) for row in metric_manifest_rows
    }
    expected_cells = int(len(selected) * len(model_ids))
    aggregate["task_splits"] = int(len(covered_task_splits))
    aggregate["task_count"] = int(selected["task_id"].nunique())
    aggregate["sensitivity_mask_rows"] = sensitivity_mask_rows
    aggregate["shared_random_policy_mask_rows"] = shared_mask_rows
    aggregate["mask_rows"] = int(len(selected))
    aggregate["model_count"] = int(len(model_ids))
    aggregate["metrics_per_cell"] = int(len(metric_specs))
    aggregate["expected_model_mask_cells"] = expected_cells
    aggregate["expected_metric_rows"] = int(expected_cells * len(metric_specs))
    aggregate["metric_output_files"] = int(len(metric_manifest_frame))
    aggregate["decision_output_files"] = int(len(decision_manifest_frame))
    aggregate["deployment_threshold_rows_compared"] = int(threshold_rows_compared)
    aggregate["deployment_threshold_mismatches"] = int(threshold_mismatches)

    checks = {
        "sensitivity_masks_present": sensitivity_mask_rows > 0,
        "task_splits_match_primary": covered_task_splits == primary_task_splits,
        "matrix_terminal_status": aggregate["terminal_complete_cells"] == expected_cells
        and aggregate["terminal_failed_cells"] == 0,
        "expected_metric_rows": aggregate["metric_rows"] == aggregate["expected_metric_rows"],
        "undefined_reason_missing_zero": aggregate["undefined_reason_missing"] == 0,
        "invalid_to_zero_replacement_zero": aggregate["invalid_to_zero_replacements"] == 0,
        "direction_mismatch_zero": aggregate["direction_mismatches"] == 0,
        "random_pairing_missing_zero": aggregate["random_pairing_missing"] == 0,
        "observed_action_oracle_label_use_zero": aggregate["observed_action_oracle_label_use"] == 0,
        "deployment_thresholds_match_primary": threshold_mismatches == 0,
        "shared_random_policy_rows_identical": all(
            identity[table]["mismatches"] == 0
            and identity[table]["files_without_primary"] == 0
            and identity[table]["files_compared"] == len(covered_task_splits)
            for table in ("metric", "decision")
        ),
    }
    if not limited:
        checks["registered_sensitivity_masks_complete"] = (
            sensitivity_mask_rows == EXPECTED_C5_SENSITIVITY_MASKS
        )
        checks["shared_random_policy_masks_all_compared"] = all(
            identity[table]["shared_masks"] == shared_mask_rows
            and identity[table]["sensitivity_only_masks"] == 0
            for table in ("metric", "decision")
        )
    blockers = [name for name, ok in checks.items() if not ok]
    return {
        "status": "PASS" if not blockers else "BLOCKED",
        "policy_score_generator": SENSITIVITY_GENERATOR,
        "mask_scope": GENERATOR_SENSITIVITY_MASK_SCOPE,
        "shared_random_policy_id": SHARED_RANDOM_POLICY_ID,
        "limited_run": bool(limited),
        "counts": aggregate,
        "shared_random_policy_identity": {
            "tolerance": SHARED_ROW_IDENTITY_TOLERANCE,
            **identity,
        },
        "checks": {name: bool(ok) for name, ok in checks.items()},
        "blockers": blockers,
        "diagnostics": {"task_split_counts": task_diagnostics},
        "outputs": {
            "metric_long": _relative(paths.root, sensitivity_paths.metric_long_root),
            "decision_long": _relative(paths.root, sensitivity_paths.decision_long_root),
            "metric_manifest": _relative(paths.root, sensitivity_paths.metric_manifest_path),
            "decision_manifest": _relative(paths.root, sensitivity_paths.decision_manifest_path),
            "log": _relative(paths.root, sensitivity_paths.log_path),
        },
        "hashes": {
            "metric_manifest": sha256_file(sensitivity_paths.metric_manifest_path),
            "decision_manifest": sha256_file(sensitivity_paths.decision_manifest_path),
            "metric_files": sha256_json(metric_manifest_rows),
            "decision_files": sha256_json(decision_manifest_rows),
        },
    }


def run_stage05(root: str | Path, protocol_root: str | Path | None = None, max_masks: int | None = None) -> dict[str, Any]:
    paths = default_stage05_paths(root, protocol_root)
    if max_masks is None and not _stage04_passed(paths):
        raise ConfigError("Stage 05 requires strict Stage 04 PASS before metric computation")
    paths.log_path.parent.mkdir(parents=True, exist_ok=True)
    paths.log_path.write_text("", encoding="utf-8")

    metric_config = load_yaml(paths.protocol_root / "configs" / "metrics.yaml")
    if "never replace with zero" not in str(metric_config.get("invalid_rule", "")):
        raise ConfigError("Stage 05 requires protocol invalid_rule preserving undefined metrics")
    specs = {spec.task_id: spec for spec in load_dataset_registry(paths.protocol_root)}
    metric_specs = {spec.metric_id: spec for spec in load_metric_registry(paths.protocol_root)}
    stage03_manifest = pd.read_parquet(paths.stage03_manifest_path)
    model_ids = sorted(stage03_manifest["model_id"].drop_duplicates().astype(str).tolist())
    complete_mask_index = pd.read_parquet(paths.stage04_mask_index_path)
    mask_index = complete_mask_index[complete_mask_index["mask_scope"] == PRIMARY_MASK_SCOPE].copy()
    if max_masks is not None:
        mask_index = mask_index.sort_values(["task_id", "split_index", "policy_id", "budget", "mask_repeat"], kind="mergesort").head(int(max_masks))
    mask_manifest = pd.read_parquet(paths.stage04_mask_bundle_manifest_path)
    propensity_manifest = pd.read_parquet(paths.stage04_propensity_bundle_manifest_path)

    input_files = [
        paths.stage03_manifest_path,
        paths.stage04_mask_index_path,
        paths.stage04_mask_bundle_manifest_path,
        paths.stage04_propensity_bundle_manifest_path,
    ]
    for rel_path in mask_manifest["mask_bundle_path"].astype(str).tolist():
        input_files.append(paths.root / rel_path)
    for rel_path in propensity_manifest["propensity_bundle_path"].astype(str).tolist():
        input_files.append(paths.root / rel_path)

    metric_manifest_rows: list[dict[str, Any]] = []
    decision_manifest_rows: list[dict[str, Any]] = []
    deployment_threshold_rows: list[dict[str, Any]] = []
    aggregate = {
        "model_mask_cells": 0,
        "metric_rows": 0,
        "decision_rows": 0,
        "undefined_reason_missing": 0,
        "invalid_to_zero_replacements": 0,
        "direction_mismatches": 0,
        "random_pairing_missing": 0,
        "observed_action_oracle_label_use": 0,
        "terminal_complete_cells": 0,
        "terminal_failed_cells": 0,
    }
    task_diagnostics: list[dict[str, Any]] = []
    mask_bundle_by_task = {
        str(row["task_id"]): pd.read_parquet(paths.root / str(row["mask_bundle_path"])) for _, row in mask_manifest.iterrows()
    }

    split_groups = mask_index.groupby(
        ["task_id", "split_id", "split_index"],
        sort=False,
    )
    total_task_splits = int(split_groups.ngroups)
    total_datasets = int(mask_index["task_id"].nunique())
    task_split_totals = (
        mask_index[["task_id", "split_id"]]
        .drop_duplicates()
        .groupby("task_id", sort=False)
        .size()
        .astype(int)
        .to_dict()
    )
    task_split_completed = {str(task_id): 0 for task_id in task_split_totals}
    completed_datasets = 0
    prefix = _active_stage_prefix()
    print(
        f"{prefix} [WORK PLAN] task_splits={total_task_splits} | "
        f"datasets={total_datasets}",
        file=sys.stderr,
        flush=True,
    )
    for split_number, (
        (task_id, split_id, split_index),
        split_masks,
    ) in enumerate(split_groups, start=1):
        task_id = str(task_id)
        split_id = str(split_id)
        if task_id not in specs:
            raise ConfigError(f"Missing dataset spec for Stage 05 task: {task_id}")
        _append_jsonl(paths.log_path, {"event": "split_start", "generated_at_utc": utc_now(), "task_id": task_id, "split_id": split_id})
        try:
            metric_manifest, decision_manifest, threshold_rows, counts = _write_split_outputs(
                paths,
                task_id,
                split_id,
                int(split_index),
                split_masks,
                mask_bundle_by_task[task_id],
                specs[task_id],
                model_ids,
                metric_specs,
            )
        except Exception as exc:
            aggregate["terminal_failed_cells"] += int(len(split_masks) * len(model_ids))
            raise ConfigError(f"Stage 05 failed for {task_id} {split_id}: {exc}") from exc
        metric_manifest_rows.append(metric_manifest)
        decision_manifest_rows.append(decision_manifest)
        deployment_threshold_rows.extend(threshold_rows)
        for key in aggregate:
            aggregate[key] += int(counts.get(key, 0))
        task_diagnostics.append({"task_id": task_id, "split_id": split_id, "counts": counts})
        _append_jsonl(
            paths.log_path,
            {"event": "split_complete", "generated_at_utc": utc_now(), "task_id": task_id, "split_id": split_id, "counts": counts},
        )
        task_split_completed[task_id] += 1
        if task_split_completed[task_id] == int(task_split_totals[task_id]):
            completed_datasets += 1
        print(
            f"{prefix} [TASK-SPLIT COMPLETE] "
            f"{split_number}/{total_task_splits} "
            f"({100.0 * split_number / total_task_splits:.1f}%) | "
            f"task={task_id} split={split_id} | "
            f"datasets={completed_datasets}/{total_datasets} | "
            f"remaining_task_splits={total_task_splits - split_number} | "
            f"remaining_datasets={total_datasets - completed_datasets}",
            file=sys.stderr,
            flush=True,
        )

    metric_manifest_frame = pd.DataFrame(metric_manifest_rows)
    decision_manifest_frame = pd.DataFrame(decision_manifest_rows)
    atomic_write_parquet(paths.metric_manifest_path, metric_manifest_frame)
    atomic_write_parquet(paths.decision_manifest_path, decision_manifest_frame)
    atomic_write_parquet(
        paths.deployment_threshold_path,
        pd.DataFrame(deployment_threshold_rows),
    )

    generator_sensitivity = _run_generator_sensitivity(
        paths,
        complete_mask_index,
        mask_index,
        metric_manifest_rows,
        decision_manifest_rows,
        deployment_threshold_rows,
        mask_bundle_by_task,
        specs,
        model_ids,
        metric_specs,
        limited=max_masks is not None,
    )

    expected_cells = int(len(mask_index) * len(model_ids))
    expected_metric_rows = int(expected_cells * len(metric_specs))
    aggregate["task_splits"] = int(mask_index[["task_id", "split_id"]].drop_duplicates().shape[0])
    aggregate["task_count"] = int(mask_index["task_id"].nunique())
    aggregate["primary_mask_rows"] = int(len(mask_index))
    aggregate["model_count"] = int(len(model_ids))
    aggregate["metrics_per_cell"] = int(len(metric_specs))
    aggregate["expected_model_mask_cells"] = expected_cells
    aggregate["expected_metric_rows"] = expected_metric_rows
    aggregate["metric_output_files"] = int(len(metric_manifest_frame))
    aggregate["decision_output_files"] = int(len(decision_manifest_frame))
    aggregate["deployment_threshold_rows"] = int(len(deployment_threshold_rows))
    aggregate["setup_reports_files"] = len(list((paths.root / "setup" / "reports").glob("*"))) if (paths.root / "setup" / "reports").exists() else 0

    if max_masks is None:
        checks = {
            "stage04_pass_required": True,
            "full_matrix_terminal_status": aggregate["terminal_complete_cells"] == EXPECTED_MODEL_MASK_CELLS
            and aggregate["terminal_failed_cells"] == 0,
            "expected_metric_rows": aggregate["metric_rows"] == EXPECTED_MODEL_MASK_CELLS * EXPECTED_METRICS_PER_CELL,
            "undefined_reason_missing_zero": aggregate["undefined_reason_missing"] == 0,
            "invalid_to_zero_replacement_zero": aggregate["invalid_to_zero_replacements"] == 0,
            "direction_mismatch_zero": aggregate["direction_mismatches"] == 0,
            "random_pairing_missing_zero": aggregate["random_pairing_missing"] == 0,
            "observed_action_oracle_label_use_zero": aggregate["observed_action_oracle_label_use"] == 0,
            "deployment_thresholds_complete": aggregate[
                "deployment_threshold_rows"
            ]
            == 1_593,
            "setup_reports_empty": aggregate["setup_reports_files"] == 0,
        }
    else:
        checks = {
            "limited_run": True,
            "undefined_reason_missing_zero": aggregate["undefined_reason_missing"] == 0,
            "invalid_to_zero_replacement_zero": aggregate["invalid_to_zero_replacements"] == 0,
            "direction_mismatch_zero": aggregate["direction_mismatches"] == 0,
            "observed_action_oracle_label_use_zero": aggregate["observed_action_oracle_label_use"] == 0,
        }
    blockers = [name for name, ok in checks.items() if not ok]
    # The generator sensitivity run is a computation of this stage: a failed
    # check there blocks the stage like a failed primary check.
    blockers.extend(
        f"generator_sensitivity:{name}"
        for name in generator_sensitivity["blockers"]
    )
    verification = {
        "stage": "05",
        "stage05_status": "PASS" if not blockers else "BLOCKED",
        "run_id": RUN_ID,
        "generated_at_utc": utc_now(),
        "cache_version": STAGE05_VERSION,
        "counts": aggregate,
        "schemas": {"metric_long": _metric_schema(), "decision_long": _decision_schema()},
        "checks": checks,
        "blockers": blockers,
        "generator_sensitivity": generator_sensitivity,
        "diagnostics": {"task_split_counts": task_diagnostics},
        "outputs": {
            "stage05_metric_long": _relative(paths.root, paths.metric_long_root),
            "stage05_decision_long": _relative(paths.root, paths.decision_long_root),
            "stage05_metric_manifest": _relative(paths.root, paths.metric_manifest_path),
            "stage05_decision_manifest": _relative(paths.root, paths.decision_manifest_path),
            "stage05_deployment_thresholds": _relative(
                paths.root, paths.deployment_threshold_path
            ),
            "stage05_verification": _relative(paths.root, paths.verification_path),
            "stage05_log": _relative(paths.root, paths.log_path),
        },
        "hashes": {
            "stage05_metric_manifest": sha256_file(paths.metric_manifest_path),
            "stage05_decision_manifest": sha256_file(paths.decision_manifest_path),
            "stage05_deployment_thresholds": sha256_file(
                paths.deployment_threshold_path
            ),
            "stage05_metric_files": sha256_json(metric_manifest_rows),
            "stage05_decision_files": sha256_json(decision_manifest_rows),
            "stage05_input_files": sha256_json(
                [{"path": _relative(paths.root, path), "sha256": sha256_file(path)} for path in sorted(set(input_files))]
            ),
        },
    }
    atomic_write_json(paths.verification_path, verification)
    return verification
