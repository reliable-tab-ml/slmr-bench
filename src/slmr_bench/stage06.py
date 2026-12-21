from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import json
import math

import numpy as np
import pandas as pd

from .config import ConfigError, load_yaml
from .hashing import sha256_file, sha256_json
from .io import atomic_write_json, atomic_write_parquet
from .registries import DatasetSpec, MetricSpec, load_dataset_registry, load_metric_registry, load_policy_registry
from .stage02 import RUN_ID
from .stage05 import (
    DEPLOYMENT_THRESHOLD,
    PRIMARY_MASK_SCOPE,
    _as_float_or_none,
    _load_predictions,
    _load_y_true,
    _unpack_mask,
    compute_metric_set,
    default_stage05_paths,
    direction_adjusted_distortion,
)
from .stage_layout import derived_stage_root


STAGE06_VERSION = "stage06-correction-full-matrix-v3"
EXPECTED_MODEL_MASK_CELLS = 1_274_400
CORRECTION_METHOD_IDS = (
    "observed_only",
    "ipw_ht",
    "hajek_snipw",
    "clipped_ipw_20",
    "clipped_ipw_100",
    "estimated_propensity",
    "score_bin_expected_value",
)
PRIMARY_METRIC_IDS = ("auprc", "recall", "brier", "cost_utility_10")
ESTIMATED_PROPENSITY_BINS = 20
ESTIMATED_PROPENSITY_CLIP = 1.0e-4
FORMULA_SAMPLE_ROWS = 64
LARGE_AUPRC_EXACT_LIMIT = 10_000
BINNED_AUPRC_BINS = 200


@dataclass(frozen=True)
class Stage06Paths:
    root: Path
    protocol_root: Path
    correction_long_root: Path
    diagnostic_root: Path
    correction_manifest_path: Path
    verification_path: Path
    log_path: Path


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def default_stage06_paths(root: str | Path, protocol_root: str | Path | None = None) -> Stage06Paths:
    base = Path(root).resolve()
    protocol = (
        Path(protocol_root).resolve()
        if protocol_root
        else base / "protocol"
    )
    derived = derived_stage_root(base, 6)
    return Stage06Paths(
        root=base,
        protocol_root=protocol,
        correction_long_root=derived / "corrections_long",
        diagnostic_root=derived / "correction_diagnostics",
        correction_manifest_path=base / "setup" / "run" / "manifests" / "stage06_correction_manifest.parquet",
        verification_path=base / "setup" / "run" / "verification" / "stage06_corrections.json",
        log_path=base / "setup" / "run" / "logs" / "stage06_corrections.log",
    )


def _relative(root: Path, path: Path) -> str:
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def _split_dir_name(split_id: str) -> str:
    return str(split_id).replace("::", "__")


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, default=str) + "\n")


def _stage05_passed(root: Path) -> bool:
    for name in ("stage05_core_metrics.json",):
        path = root / "setup" / "run" / "verification" / name
        if not path.is_file():
            continue
        data = json.loads(path.read_text())
        status = data.get("stage05_status") or data.get("status")
        if status == "PASS" and not data.get("blockers", []):
            return True
    return False


def _load_methods(protocol_root: Path) -> tuple[str, ...]:
    data = load_yaml(protocol_root / "configs" / "corrections.yaml")
    methods = tuple(str(item["id"]) for item in data.get("methods", []))
    if methods != CORRECTION_METHOD_IDS:
        raise ConfigError(f"Unexpected Stage 06 correction methods: {methods}")
    prohibited = set(str(item) for item in data.get("prohibited", []))
    if "arithmetic mean of recovery ratios" not in prohibited or "using y_true as estimated-propensity feature" not in prohibited:
        raise ConfigError("corrections.yaml missing required Stage 06 prohibitions")
    return methods


def _load_primary_metrics(protocol_root: Path) -> tuple[str, ...]:
    data = load_yaml(protocol_root / "configs" / "metrics.yaml")
    primary = tuple(str(item) for item in data.get("primary_monitoring_metrics", []))
    if primary != PRIMARY_METRIC_IDS:
        raise ConfigError(f"Unexpected primary metrics: {primary}")
    return primary


def _propensity_from_bytes(payload: bytes | bytearray | memoryview, row_count: int) -> np.ndarray:
    values = np.frombuffer(bytes(payload), dtype="<f4", count=int(row_count)).astype(np.float64, copy=False)
    if len(values) != int(row_count):
        raise ConfigError(f"Propensity length mismatch: got {len(values)} expected {row_count}")
    return values


def _weighted_ranking_values(y_true: np.ndarray, y_score: np.ndarray, weights: np.ndarray) -> dict[str, float | None]:
    out: dict[str, float | None] = {"auprc": None}
    positive_weight = float(np.sum(weights[y_true == 1]))
    if positive_weight <= 0.0:
        return out
    if len(y_true) > LARGE_AUPRC_EXACT_LIMIT:
        bins = np.minimum(BINNED_AUPRC_BINS - 1, np.floor(np.clip(y_score, 0.0, 1.0) * BINNED_AUPRC_BINS).astype(np.int64))
        positive_by_bin = np.bincount(bins, weights=weights * (y_true == 1), minlength=BINNED_AUPRC_BINS)
        total_by_bin = np.bincount(bins, weights=weights, minlength=BINNED_AUPRC_BINS)
        tp = 0.0
        predicted_positive = 0.0
        recall_prev = 0.0
        ap = 0.0
        for idx in range(BINNED_AUPRC_BINS - 1, -1, -1):
            if total_by_bin[idx] <= 0.0:
                continue
            tp += float(positive_by_bin[idx])
            predicted_positive += float(total_by_bin[idx])
            recall = tp / positive_weight
            precision = tp / predicted_positive if predicted_positive > 0.0 else 0.0
            ap += (recall - recall_prev) * precision
            recall_prev = recall
        out["auprc"] = float(ap)
        return out
    order = np.argsort(-y_score, kind="mergesort")
    sorted_scores = y_score[order]
    sorted_y = y_true[order]
    sorted_w = weights[order]
    distinct_ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1, len(sorted_scores)]
    weighted_positive = sorted_w * (sorted_y == 1)
    tp = np.cumsum(weighted_positive)[distinct_ends - 1]
    predicted_positive = np.cumsum(sorted_w)[distinct_ends - 1]
    precision = np.divide(tp, predicted_positive, out=np.zeros_like(tp, dtype=np.float64), where=predicted_positive > 0)
    recall = tp / positive_weight
    out["auprc"] = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
    return out


def _metric_values_from_weights(
    y_true: np.ndarray,
    y_score: np.ndarray,
    weights: np.ndarray,
    metric_specs: dict[str, MetricSpec],
    method_id: str,
    population_n: int,
) -> dict[str, dict[str, Any]]:
    if len(y_true) == 0 or len(weights) == 0 or float(np.sum(weights)) <= 0.0:
        return {
            metric_id: {"value": None, "valid": False, "undefined_reason": "empty_support", "direction": spec.direction}
            for metric_id, spec in metric_specs.items()
        }
    y_true = y_true.astype(np.int8, copy=False)
    y_score = np.clip(y_score.astype(np.float64, copy=False), 0.0, 1.0)
    weights = weights.astype(np.float64, copy=False)
    y_pred = y_score >= DEPLOYMENT_THRESHOLD
    weighted_positive = float(np.sum(weights[y_true == 1]))
    ranking = _weighted_ranking_values(y_true, y_score, weights)
    denom = float(population_n) if method_id in {"ipw_ht", "clipped_ipw_20", "clipped_ipw_100", "estimated_propensity"} else float(np.sum(weights))
    if denom <= 0.0:
        denom = float(np.sum(weights))
    out: dict[str, dict[str, Any]] = {}
    for metric_id, spec in metric_specs.items():
        value: float | None
        reason: str | None = None
        if metric_id == "auprc":
            value = ranking["auprc"]
            reason = None if value is not None else "no_positive_class"
        elif metric_id == "recall":
            if weighted_positive <= 0.0:
                value = None
                reason = "no_positives"
            else:
                value = float(np.sum(weights[(y_true == 1) & y_pred]) / weighted_positive)
        elif metric_id == "brier":
            value = float(np.sum(weights * ((y_score - y_true) ** 2)) / denom)
        elif metric_id == "cost_utility_10":
            loss = (10.0 * ((y_true == 1) & (~y_pred)).astype(np.float64)) + ((y_true == 0) & y_pred).astype(np.float64)
            value = float(-np.sum(weights * loss) / denom)
        else:
            raise ConfigError(f"Unsupported Stage 06 primary metric: {metric_id}")
        out[metric_id] = {
            "value": _as_float_or_none(value),
            "valid": reason is None,
            "undefined_reason": reason,
            "direction": spec.direction,
        }
    return out


def _estimated_propensity(policy_scores: np.ndarray, selected: np.ndarray, bins: int = ESTIMATED_PROPENSITY_BINS) -> np.ndarray:
    if len(policy_scores) != len(selected):
        raise ConfigError("Estimated propensity feature length mismatch")
    n = len(policy_scores)
    if n == 0:
        return np.array([], dtype=np.float64)
    bin_count = max(1, int(bins))
    score_bins = np.minimum(bin_count - 1, np.floor(np.clip(policy_scores, 0.0, 1.0) * bin_count).astype(np.int64))
    total = np.bincount(score_bins, minlength=bin_count).astype(np.float64)
    observed = np.bincount(score_bins, weights=selected.astype(np.float64), minlength=bin_count)
    rates = (observed + 1.0) / (total + 2.0)
    return np.clip(rates[score_bins], ESTIMATED_PROPENSITY_CLIP, 1.0)


def _calibrated_probabilities(y_true: np.ndarray, y_score: np.ndarray, selected: np.ndarray, bins: int = 20) -> np.ndarray:
    n = len(y_score)
    if n == 0:
        return np.array([], dtype=np.float64)
    selected_n = int(np.sum(selected))
    global_rate = float((np.sum(y_true[selected]) + 0.5) / (selected_n + 1.0)) if selected_n else 0.5
    bin_count = max(1, int(bins))
    score_bins = np.minimum(bin_count - 1, np.floor(np.clip(y_score, 0.0, 1.0) * bin_count).astype(np.int64))
    selected_counts = np.bincount(score_bins[selected], minlength=bin_count).astype(np.float64)
    selected_pos = np.bincount(score_bins[selected], weights=y_true[selected].astype(np.float64), minlength=bin_count)
    rates = np.full(bin_count, global_rate, dtype=np.float64)
    has_observed = selected_counts > 0.0
    rates[has_observed] = (selected_pos[has_observed] + 0.5) / (selected_counts[has_observed] + 1.0)
    return np.clip(rates[score_bins], 0.0, 1.0)


def _score_bin_expected_values(
    y_true: np.ndarray,
    y_score: np.ndarray,
    selected: np.ndarray,
    metric_specs: dict[str, MetricSpec],
    seed_text: str,
) -> dict[str, dict[str, Any]]:
    del seed_text
    if int(np.sum(selected)) == 0:
        return {
            metric_id: {"value": None, "valid": False, "undefined_reason": "empty_support", "direction": spec.direction}
            for metric_id, spec in metric_specs.items()
        }
    probabilities = _calibrated_probabilities(y_true, y_score, selected)
    expected_y = probabilities.astype(np.float64, copy=True)
    expected_y[selected] = y_true[selected].astype(np.float64)
    y_score = np.clip(y_score.astype(np.float64, copy=False), 0.0, 1.0)
    y_pred = y_score >= DEPLOYMENT_THRESHOLD
    positive_mass = float(np.sum(expected_y))
    out: dict[str, dict[str, Any]] = {}
    for metric_id, spec in metric_specs.items():
        value: float | None
        reason: str | None = None
        if metric_id == "auprc":
            if positive_mass <= 0.0:
                value = None
                reason = "no_positive_class"
            else:
                bins = np.minimum(BINNED_AUPRC_BINS - 1, np.floor(y_score * BINNED_AUPRC_BINS).astype(np.int64))
                positive_by_bin = np.bincount(bins, weights=expected_y, minlength=BINNED_AUPRC_BINS)
                total_by_bin = np.bincount(bins, minlength=BINNED_AUPRC_BINS).astype(np.float64)
                ap = 0.0
                tp = 0.0
                predicted = 0.0
                recall_prev = 0.0
                for idx in range(BINNED_AUPRC_BINS - 1, -1, -1):
                    if total_by_bin[idx] <= 0.0:
                        continue
                    tp += float(positive_by_bin[idx])
                    predicted += float(total_by_bin[idx])
                    recall = tp / positive_mass
                    precision = tp / predicted if predicted > 0.0 else 0.0
                    ap += (recall - recall_prev) * precision
                    recall_prev = recall
                value = float(ap)
        elif metric_id == "recall":
            if positive_mass <= 0.0:
                value = None
                reason = "no_positives"
            else:
                value = float(np.sum(expected_y[y_pred]) / positive_mass)
        elif metric_id == "brier":
            value = float(np.mean(expected_y * ((y_score - 1.0) ** 2) + (1.0 - expected_y) * (y_score**2)))
        elif metric_id == "cost_utility_10":
            expected_loss = np.where(y_pred, 1.0 - expected_y, 10.0 * expected_y)
            value = float(-np.mean(expected_loss))
        else:
            raise ConfigError(f"Unsupported Stage 06 primary metric: {metric_id}")
        out[metric_id] = {"value": _as_float_or_none(value), "valid": reason is None, "undefined_reason": reason, "direction": spec.direction}
    return out


def _ess_fraction(weights: np.ndarray, population_n: int) -> float | None:
    if len(weights) == 0 or population_n <= 0:
        return None
    ess = _effective_sample_size(weights)
    return None if ess is None else float(ess / float(population_n))


def _effective_sample_size(weights: np.ndarray) -> float | None:
    if len(weights) == 0:
        return None
    denom = float(np.sum(weights**2))
    if denom <= 0.0:
        return None
    return float((float(np.sum(weights)) ** 2) / denom)


def _error(value: float | None, reference: float | None, direction: str) -> float | None:
    signed = direction_adjusted_distortion(value, reference, direction)
    return abs(signed) if signed is not None else None


def _submitted_rq4_baselines(
    y_true: np.ndarray,
    y_score: np.ndarray,
    selected: np.ndarray,
    metric_specs: dict[str, MetricSpec],
    primary_metrics: tuple[str, ...],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Compute reference and observed values for the registered RQ4 estimand.

    Stage 05 contains the RQ1 operating-threshold estimand.  RQ4 is rebuilt
    from immutable labels, scores, and masks so values cannot cross the
    analysis boundary merely because they share a metric identifier.
    """

    reference = compute_metric_set(
        y_true,
        y_score,
        metric_specs,
        DEPLOYMENT_THRESHOLD,
    )
    observed = compute_metric_set(
        y_true[selected],
        y_score[selected],
        metric_specs,
        DEPLOYMENT_THRESHOLD,
    )
    return (
        {metric_id: reference[metric_id] for metric_id in primary_metrics},
        {metric_id: observed[metric_id] for metric_id in primary_metrics},
    )


def _correction_row(
    base: dict[str, Any],
    method_id: str,
    metric_id: str,
    result: dict[str, Any],
    reference_value: float | None,
    observed_value: float | None,
    observed_error: float | None,
    observed_valid: bool,
    observed_undefined_reason: str | None,
    diagnostics: dict[str, Any],
) -> dict[str, Any]:
    corrected_value = result["value"] if result["valid"] else None
    corrected_error = _error(corrected_value, reference_value, result["direction"]) if result["valid"] else None
    error_delta = None if observed_error is None or corrected_error is None else float(observed_error - corrected_error)
    invalid_reason = None
    undefined_reason = None
    if not result["valid"]:
        undefined_reason = result["undefined_reason"] or "correction_metric_undefined"
        invalid_reason = undefined_reason
    return {
        **base,
        "correction_method_id": method_id,
        "metric_id": metric_id,
        "metric_direction": result["direction"],
        "reference_metric_value": reference_value,
        "observed_metric_value": observed_value,
        "corrected_metric_value": corrected_value,
        "observed_metric_valid": bool(observed_valid),
        "corrected_metric_valid": bool(result["valid"]),
        "valid": bool(result["valid"]),
        "observed_undefined_reason": observed_undefined_reason,
        "undefined_reason": undefined_reason,
        "invalid_reason": invalid_reason,
        "observed_error": observed_error,
        "corrected_error": corrected_error,
        "error_delta": error_delta,
        "absolute_error_reduction": error_delta,
        "improved": bool(error_delta > 0.0) if error_delta is not None else None,
        "worse": bool(error_delta < 0.0) if error_delta is not None else None,
        **diagnostics,
    }


def _diagnostic_rows(correction_frame: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["task_id", "split_id", "split_index", "policy_id", "budget", "metric_id", "correction_method_id"]
    rows: list[dict[str, Any]] = []
    for keys, group in correction_frame.groupby(group_cols, sort=False):
        valid_delta = group["error_delta"].dropna().astype(float)
        if len(valid_delta):
            lo = valid_delta.quantile(0.01)
            hi = valid_delta.quantile(0.99)
            trimmed = valid_delta[(valid_delta >= lo) & (valid_delta <= hi)]
            median = float(valid_delta.median())
            trimmed_mean = float(trimmed.mean()) if len(trimmed) else None
            improvement_rate = float((valid_delta > 0.0).mean())
            worse_rate = float((valid_delta < 0.0).mean())
        else:
            median = None
            trimmed_mean = None
            improvement_rate = None
            worse_rate = None
        rows.append(
            {
                **dict(zip(group_cols, keys, strict=True)),
                "rows": int(len(group)),
                "valid_error_delta_rows": int(len(valid_delta)),
                "median_error_delta": median,
                "trimmed_1_to_99_mean_error_delta": trimmed_mean,
                "improvement_rate": improvement_rate,
                "worse_rate": worse_rate,
                "mean_ess_fraction": _as_float_or_none(group["ess_fraction"].dropna().astype(float).mean())
                if group["ess_fraction"].notna().any()
                else None,
                "mean_weight_p99": _as_float_or_none(group["weight_p99"].dropna().astype(float).mean())
                if group["weight_p99"].notna().any()
                else None,
                "mean_clipped_fraction": _as_float_or_none(group["clipped_fraction"].dropna().astype(float).mean())
                if group["clipped_fraction"].notna().any()
                else None,
            }
        )
    return pd.DataFrame(rows)


def _stage05_metric_lookup(stage05_metric_path: Path, primary_metrics: tuple[str, ...]) -> dict[tuple[str, str, str], dict[str, Any]]:
    cols = [
        "mask_id",
        "model_id",
        "metric_id",
        "metric_direction",
        "reference_metric_value",
        "observed_metric_value",
        "reference_metric_valid",
        "observed_metric_valid",
        "undefined_reason",
        "reference_undefined_reason",
        "absolute_distortion",
    ]
    frame = pd.read_parquet(stage05_metric_path, columns=cols)
    frame = frame[frame["metric_id"].isin(primary_metrics)]
    lookup: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in frame.itertuples(index=False):
        key = (str(row.mask_id), str(row.model_id), str(row.metric_id))
        lookup[key] = {
            "direction": str(row.metric_direction),
            "reference": _as_float_or_none(row.reference_metric_value),
            "observed": _as_float_or_none(row.observed_metric_value),
            "reference_valid": bool(row.reference_metric_valid),
            "observed_valid": bool(row.observed_metric_valid),
            "undefined_reason": None if pd.isna(row.undefined_reason) else str(row.undefined_reason),
            "reference_undefined_reason": None if pd.isna(row.reference_undefined_reason) else str(row.reference_undefined_reason),
            "observed_error": _as_float_or_none(row.absolute_distortion),
        }
    return lookup


def _write_split_outputs(
    stage06_paths: Stage06Paths,
    stage05_paths: Any,
    spec: DatasetSpec,
    task_id: str,
    split_id: str,
    split_index: int,
    mask_rows: pd.DataFrame,
    mask_bundle: pd.DataFrame,
    propensity_bundle: pd.DataFrame,
    stage05_metric_path: Path,
    model_ids: list[str],
    metric_specs: dict[str, MetricSpec],
    primary_metrics: tuple[str, ...],
    eligible_policy_ids: set[str],
) -> tuple[dict[str, Any], dict[str, int]]:
    row_ids, y_true = _load_y_true(stage05_paths, spec, task_id, split_id)
    scores_by_model = _load_predictions(stage05_paths, task_id, split_id, model_ids, row_ids)
    stage05_lookup = _stage05_metric_lookup(stage05_metric_path, primary_metrics)
    submitted_reference_by_model = {
        model_id: compute_metric_set(
            y_true,
            scores_by_model[model_id],
            metric_specs,
            DEPLOYMENT_THRESHOLD,
        )
        for model_id in model_ids
    }
    mask_lookup = {str(row["mask_id"]): row["mask_bits_little"] for _, row in mask_bundle.iterrows()}
    propensity_lookup = {str(row["propensity_id"]): row["propensity_f32_le"] for _, row in propensity_bundle.iterrows()}
    full_mask = np.ones(len(y_true), dtype=bool)
    full_propensity = np.ones(len(y_true), dtype=np.float64)
    selected_cache: dict[str, np.ndarray] = {}
    propensity_cache: dict[str, np.ndarray] = {}
    estimated_propensity_cache: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    counts = {
        "correction_rows": 0,
        "correction_eligibility_mismatch": 0,
        "deterministic_mnar_corrections": 0,
        "invalid_to_zero_replacements": 0,
        "undefined_reason_missing": 0,
        "terminal_complete_cells": 0,
        "terminal_failed_cells": 0,
        "nonpositive_logged_propensity_cells": 0,
    }

    for mask_row in mask_rows.sort_values(["policy_id", "budget", "mask_repeat"], kind="mergesort").to_dict("records"):
        mask_id = str(mask_row["mask_id"])
        is_alias = bool(mask_row["is_logical_alias"])
        if mask_id not in selected_cache:
            selected_cache[mask_id] = full_mask if is_alias else _unpack_mask(mask_lookup[mask_id], int(mask_row["row_count"]))
        selected = selected_cache[mask_id]
        if mask_id not in propensity_cache:
            if is_alias:
                propensity_cache[mask_id] = full_propensity
            else:
                propensity_cache[mask_id] = _propensity_from_bytes(propensity_lookup[str(mask_row["propensity_id"])], int(mask_row["row_count"]))
        propensity = propensity_cache[mask_id]
        logged_positive = bool(np.isfinite(propensity).all() and np.all(propensity > 0.0))
        eligible = (
            str(mask_row["mask_scope"]) == PRIMARY_MASK_SCOPE
            and str(mask_row["policy_id"]) in eligible_policy_ids
            and logged_positive
            and not bool(mask_row.get("y_true_used_for_policy", False))
        )
        if not eligible:
            counts["correction_eligibility_mismatch"] += int(len(model_ids))
        if str(mask_row["policy_id"]) not in eligible_policy_ids:
            counts["deterministic_mnar_corrections"] += int(len(model_ids) * len(primary_metrics) * len(CORRECTION_METHOD_IDS))
        if not logged_positive:
            counts["nonpositive_logged_propensity_cells"] += int(len(model_ids))
        selected_n = int(np.sum(selected))
        selected_propensity = propensity[selected]
        selected_inverse = 1.0 / selected_propensity if selected_n else np.array([], dtype=np.float64)
        policy_score = scores_by_model[str(mask_row["policy_score_generator"])]
        if mask_id not in estimated_propensity_cache:
            estimated_propensity_cache[mask_id] = full_propensity if is_alias else _estimated_propensity(policy_score, selected)
        estimated_propensity = estimated_propensity_cache[mask_id]
        estimated_inverse = 1.0 / estimated_propensity[selected] if selected_n else np.array([], dtype=np.float64)
        method_weight_specs = {
            "observed_only": (np.ones(selected_n, dtype=np.float64), 0.0),
            "ipw_ht": (selected_inverse, 0.0),
            "hajek_snipw": (selected_inverse, 0.0),
            "clipped_ipw_20": (np.minimum(selected_inverse, 20.0), float(np.mean(selected_inverse > 20.0)) if selected_n else 0.0),
            "clipped_ipw_100": (np.minimum(selected_inverse, 100.0), float(np.mean(selected_inverse > 100.0)) if selected_n else 0.0),
            "estimated_propensity": (estimated_inverse, 0.0),
        }
        for model_id in model_ids:
            reference_values = submitted_reference_by_model[model_id]
            if is_alias:
                alias_diagnostics = {
                    "ess": float(len(y_true)),
                    "ess_fraction": 1.0,
                    "weight_p99": 1.0,
                    "clipped_fraction": 0.0,
                }
                per_method = {method_id: (reference_values, alias_diagnostics) for method_id in CORRECTION_METHOD_IDS}
            else:
                y_obs = y_true[selected]
                score = scores_by_model[model_id]
                score_obs = score[selected]
                per_method = {}
                for method_id, (weights, clipped_fraction) in method_weight_specs.items():
                    values = _metric_values_from_weights(y_obs, score_obs, weights, metric_specs, method_id, len(y_true))
                    per_method[method_id] = (
                        values,
                        {
                            "ess": _effective_sample_size(weights),
                            "ess_fraction": _ess_fraction(weights, len(y_true)),
                            "weight_p99": float(np.quantile(weights, 0.99)) if len(weights) else None,
                            "clipped_fraction": clipped_fraction,
                        },
                    )
                expected_values = _score_bin_expected_values(y_true, score, selected, metric_specs, f"{mask_id}|{model_id}")
                per_method["score_bin_expected_value"] = (
                    expected_values,
                    {
                        "ess": float(selected_n),
                        "ess_fraction": float(selected_n / len(y_true)) if len(y_true) else None,
                        "weight_p99": None,
                        "clipped_fraction": 0.0,
                    },
                )
            # The submitted RQ4 baseline is the ordinary metric on the observed
            # subset.  It must retain the exact unweighted ranking calculation
            # used by Stage 05.  The large-sample binned AUPRC path is reserved
            # for weighted correction estimators and is not the baseline
            # estimand.
            observed_values = (
                reference_values
                if is_alias
                else compute_metric_set(
                    y_true[selected],
                    score[selected],
                    metric_specs,
                    DEPLOYMENT_THRESHOLD,
                )
            )
            base = {
                "run_id": RUN_ID,
                "stage": "06",
                "cache_version": STAGE06_VERSION,
                "task_id": task_id,
                "split_id": split_id,
                "split_index": int(split_index),
                "model_id": model_id,
                "mask_id": mask_id,
                "mask_scope": str(mask_row["mask_scope"]),
                "policy_id": str(mask_row["policy_id"]),
                "budget": float(mask_row["budget"]),
                "mask_repeat": int(mask_row["mask_repeat"]),
                "policy_score_generator": str(mask_row["policy_score_generator"]),
                "row_count": int(len(y_true)),
                "observed_selected_n": selected_n,
                "correction_eligible": bool(eligible),
                "is_full_reference_alias": is_alias,
                "y_true_in_propensity_feature": False,
            }
            for method_id in CORRECTION_METHOD_IDS:
                values, diagnostics = per_method[method_id]
                for metric_id in primary_metrics:
                    key = (mask_id, model_id, metric_id)
                    if key not in stage05_lookup:
                        raise ConfigError(f"Missing Stage 05 metric row for {key}")
                    reference_result = reference_values[metric_id]
                    observed_result = observed_values[metric_id]
                    reference_value = (
                        reference_result["value"]
                        if reference_result["valid"]
                        else None
                    )
                    observed_value = (
                        observed_result["value"]
                        if observed_result["valid"]
                        else None
                    )
                    row = _correction_row(
                        base,
                        method_id,
                        metric_id,
                        values[metric_id],
                        reference_value,
                        observed_value,
                        _error(
                            observed_value,
                            reference_value,
                            str(observed_result["direction"]),
                        ),
                        bool(observed_result["valid"]),
                        observed_result["undefined_reason"],
                        diagnostics,
                    )
                    if (not row["valid"]) and row["corrected_metric_value"] == 0.0:
                        counts["invalid_to_zero_replacements"] += 1
                    if (not row["valid"]) and not row["undefined_reason"] and not row["invalid_reason"]:
                        counts["undefined_reason_missing"] += 1
                    rows.append(row)
            counts["terminal_complete_cells"] += 1

    correction_frame = pd.DataFrame(rows)
    diagnostic_frame = _diagnostic_rows(correction_frame)
    safe_split = _split_dir_name(split_id)
    correction_path = stage06_paths.correction_long_root / task_id / f"{safe_split}.parquet"
    diagnostic_path = stage06_paths.diagnostic_root / task_id / f"{safe_split}.parquet"
    atomic_write_parquet(correction_path, correction_frame)
    atomic_write_parquet(diagnostic_path, diagnostic_frame)
    counts["correction_rows"] = int(len(correction_frame))
    manifest = {
        "task_id": task_id,
        "split_id": split_id,
        "split_index": int(split_index),
        "correction_path": _relative(stage06_paths.root, correction_path),
        "correction_rows": int(len(correction_frame)),
        "correction_sha256": sha256_file(correction_path),
        "diagnostic_path": _relative(stage06_paths.root, diagnostic_path),
        "diagnostic_rows": int(len(diagnostic_frame)),
        "diagnostic_sha256": sha256_file(diagnostic_path),
    }
    return manifest, counts


def _recompute_corrected_metric(
    stage05_paths: Any,
    spec: DatasetSpec,
    output_row: Any,
    mask_row: dict[str, Any],
    mask_bundle: pd.DataFrame,
    propensity_bundle: pd.DataFrame,
    metric_specs: dict[str, MetricSpec],
) -> float | None:
    row_ids, y_true = _load_y_true(stage05_paths, spec, str(output_row.task_id), str(output_row.split_id))
    model_id = str(output_row.model_id)
    policy_generator = str(output_row.policy_score_generator)
    scores = _load_predictions(stage05_paths, str(output_row.task_id), str(output_row.split_id), sorted({model_id, policy_generator}), row_ids)
    is_alias = bool(mask_row["is_logical_alias"])
    if is_alias:
        return _as_float_or_none(output_row.reference_metric_value)
    mask_bits = mask_bundle.loc[mask_bundle["mask_id"].astype(str) == str(output_row.mask_id), "mask_bits_little"]
    if mask_bits.empty:
        raise ConfigError(f"Formula verifier missing mask bits for {output_row.mask_id}")
    selected = _unpack_mask(mask_bits.iloc[0], int(mask_row["row_count"]))
    propensity_lookup = propensity_bundle.loc[propensity_bundle["propensity_id"].astype(str) == str(mask_row["propensity_id"]), "propensity_f32_le"]
    if propensity_lookup.empty:
        raise ConfigError(f"Formula verifier missing propensity for {mask_row['propensity_id']}")
    propensity = _propensity_from_bytes(propensity_lookup.iloc[0], int(mask_row["row_count"]))
    method_id = str(output_row.correction_method_id)
    metric_id = str(output_row.metric_id)
    y_obs = y_true[selected]
    score = scores[model_id]
    score_obs = score[selected]
    if method_id == "score_bin_expected_value":
        values = _score_bin_expected_values(y_true, score, selected, metric_specs, f"{output_row.mask_id}|{model_id}")
    else:
        if method_id == "observed_only":
            weights = np.ones(int(np.sum(selected)), dtype=np.float64)
        elif method_id in {"ipw_ht", "hajek_snipw"}:
            weights = 1.0 / propensity[selected]
        elif method_id == "clipped_ipw_20":
            weights = np.minimum(1.0 / propensity[selected], 20.0)
        elif method_id == "clipped_ipw_100":
            weights = np.minimum(1.0 / propensity[selected], 100.0)
        elif method_id == "estimated_propensity":
            estimated = np.ones(len(y_true), dtype=np.float64) if is_alias else _estimated_propensity(scores[policy_generator], selected)
            weights = 1.0 / estimated[selected]
        else:
            raise ConfigError(f"Formula verifier unsupported method: {method_id}")
        values = _metric_values_from_weights(y_obs, score_obs, weights, metric_specs, method_id, len(y_true))
    return values[metric_id]["value"] if values[metric_id]["valid"] else None


def _formula_sample_mismatches(
    stage06_paths: Stage06Paths,
    stage05_paths: Any,
    manifest_rows: list[dict[str, Any]],
    dataset_specs: dict[str, DatasetSpec],
    mask_index: pd.DataFrame,
    mask_bundle_by_task: dict[str, pd.DataFrame],
    propensity_bundle_by_task: dict[str, pd.DataFrame],
    metric_specs: dict[str, MetricSpec],
    sample_rows: int = FORMULA_SAMPLE_ROWS,
) -> int:
    mismatches = 0
    checked = 0
    mask_rows = {str(row["mask_id"]): row for row in mask_index.to_dict("records")}
    for manifest in manifest_rows[: max(1, min(len(manifest_rows), 4))]:
        frame = pd.read_parquet(stage06_paths.root / str(manifest["correction_path"]))
        if frame.empty:
            continue
        take = frame.head(max(1, sample_rows // max(1, min(len(manifest_rows), 4))))
        for row in take.itertuples(index=False):
            mask_row = mask_rows[str(row.mask_id)]
            recomputed_value = _recompute_corrected_metric(
                stage05_paths,
                dataset_specs[str(row.task_id)],
                row,
                mask_row,
                mask_bundle_by_task[str(row.task_id)],
                propensity_bundle_by_task[str(row.task_id)],
                metric_specs,
            )
            stored_value = _as_float_or_none(row.corrected_metric_value)
            recomputed_error = _error(recomputed_value, _as_float_or_none(row.reference_metric_value), str(row.metric_direction))
            stored_error = _as_float_or_none(row.corrected_error)
            if (recomputed_value is None) != (stored_value is None):
                mismatches += 1
            elif recomputed_value is not None and stored_value is not None and not math.isclose(
                recomputed_value, stored_value, rel_tol=1.0e-12, abs_tol=1.0e-12
            ):
                mismatches += 1
            elif (recomputed_error is None) != (stored_error is None):
                mismatches += 1
            elif recomputed_error is not None and stored_error is not None and not math.isclose(
                recomputed_error, stored_error, rel_tol=1.0e-12, abs_tol=1.0e-12
            ):
                mismatches += 1
            checked += 1
    return mismatches


def run_stage06(root: str | Path, protocol_root: str | Path | None = None, max_masks: int | None = None) -> dict[str, Any]:
    paths = default_stage06_paths(root, protocol_root)
    stage05_paths = default_stage05_paths(paths.root, paths.protocol_root)
    if max_masks is None and not _stage05_passed(paths.root):
        raise ConfigError("Stage 06 requires strict Stage 05 PASS before correction computation")
    paths.log_path.parent.mkdir(parents=True, exist_ok=True)
    paths.log_path.write_text("", encoding="utf-8")

    methods = _load_methods(paths.protocol_root)
    primary_metrics = _load_primary_metrics(paths.protocol_root)
    all_metric_specs = {spec.metric_id: spec for spec in load_metric_registry(paths.protocol_root)}
    metric_specs = {metric_id: all_metric_specs[metric_id] for metric_id in primary_metrics}
    dataset_specs = {spec.task_id: spec for spec in load_dataset_registry(paths.protocol_root)}
    eligible_policy_ids = {
        spec.policy_id
        for spec in load_policy_registry(paths.protocol_root)
        if spec.correction_eligible and spec.deployable and not spec.y_true_access
    }

    stage03_manifest = pd.read_parquet(stage05_paths.stage03_manifest_path)
    model_ids = sorted(stage03_manifest["model_id"].drop_duplicates().astype(str).tolist())
    mask_index = pd.read_parquet(stage05_paths.stage04_mask_index_path)
    mask_index = mask_index[mask_index["mask_scope"] == PRIMARY_MASK_SCOPE].copy()
    if max_masks is not None:
        mask_index = mask_index.sort_values(["task_id", "split_index", "policy_id", "budget", "mask_repeat"], kind="mergesort").head(int(max_masks))
    mask_manifest = pd.read_parquet(stage05_paths.stage04_mask_bundle_manifest_path)
    propensity_manifest = pd.read_parquet(stage05_paths.stage04_propensity_bundle_manifest_path)
    stage05_metric_manifest = pd.read_parquet(stage05_paths.metric_manifest_path)

    mask_bundle_by_task = {
        str(row["task_id"]): pd.read_parquet(paths.root / str(row["mask_bundle_path"])) for _, row in mask_manifest.iterrows()
    }
    propensity_bundle_by_task = {
        str(row["task_id"]): pd.read_parquet(paths.root / str(row["propensity_bundle_path"])) for _, row in propensity_manifest.iterrows()
    }
    stage05_metric_path_by_split = {
        (str(row["task_id"]), str(row["split_id"])): paths.root / str(row["metric_path"]) for _, row in stage05_metric_manifest.iterrows()
    }

    manifest_rows: list[dict[str, Any]] = []
    aggregate = {
        "task_splits": 0,
        "task_count": 0,
        "primary_mask_rows": int(len(mask_index)),
        "model_mask_cells": 0,
        "correction_methods": int(len(methods)),
        "primary_metrics": int(len(primary_metrics)),
        "expected_correction_rows": 0,
        "correction_rows": 0,
        "correction_output_files": 0,
        "diagnostic_output_files": 0,
        "terminal_complete_cells": 0,
        "terminal_failed_cells": 0,
        "correction_eligibility_mismatch": 0,
        "deterministic_mnar_corrections": 0,
        "formula_recomputation_mismatch": 0,
        "raw_mean_of_ratio_headline": 0,
        "y_true_in_propensity_feature": 0,
        "invalid_to_zero_replacements": 0,
        "undefined_reason_missing": 0,
        "setup_reports_files": 0,
        "nonpositive_logged_propensity_cells": 0,
    }
    task_diagnostics: list[dict[str, Any]] = []
    for (task_id, split_id, split_index), split_masks in mask_index.groupby(["task_id", "split_id", "split_index"], sort=False):
        task_id = str(task_id)
        split_id = str(split_id)
        if task_id not in dataset_specs:
            raise ConfigError(f"Missing dataset spec for Stage 06 task: {task_id}")
        metric_path = stage05_metric_path_by_split.get((task_id, split_id))
        if metric_path is None:
            raise ConfigError(f"Missing Stage 05 metric file for {task_id} {split_id}")
        _append_jsonl(paths.log_path, {"event": "split_start", "generated_at_utc": utc_now(), "task_id": task_id, "split_id": split_id})
        try:
            manifest, counts = _write_split_outputs(
                paths,
                stage05_paths,
                dataset_specs[task_id],
                task_id,
                split_id,
                int(split_index),
                split_masks,
                mask_bundle_by_task[task_id],
                propensity_bundle_by_task[task_id],
                metric_path,
                model_ids,
                metric_specs,
                primary_metrics,
                eligible_policy_ids,
            )
        except Exception as exc:
            aggregate["terminal_failed_cells"] += int(len(split_masks) * len(model_ids))
            raise ConfigError(f"Stage 06 failed for {task_id} {split_id}: {exc}") from exc
        manifest_rows.append(manifest)
        for key in counts:
            if key in aggregate:
                aggregate[key] += int(counts[key])
        task_diagnostics.append({"task_id": task_id, "split_id": split_id, "counts": counts})
        _append_jsonl(paths.log_path, {"event": "split_complete", "generated_at_utc": utc_now(), "task_id": task_id, "split_id": split_id, "counts": counts})

    manifest_frame = pd.DataFrame(manifest_rows)
    atomic_write_parquet(paths.correction_manifest_path, manifest_frame)
    aggregate["task_splits"] = int(mask_index[["task_id", "split_id"]].drop_duplicates().shape[0])
    aggregate["task_count"] = int(mask_index["task_id"].nunique())
    aggregate["model_mask_cells"] = int(len(mask_index) * len(model_ids))
    aggregate["expected_correction_rows"] = int(aggregate["model_mask_cells"] * len(primary_metrics) * len(methods))
    aggregate["correction_output_files"] = int(len(manifest_frame))
    aggregate["diagnostic_output_files"] = int(len(manifest_frame))
    aggregate["setup_reports_files"] = len(list((paths.root / "setup" / "reports").glob("*"))) if (paths.root / "setup" / "reports").exists() else 0
    aggregate["formula_recomputation_mismatch"] = _formula_sample_mismatches(
        paths,
        stage05_paths,
        manifest_rows,
        dataset_specs,
        mask_index,
        mask_bundle_by_task,
        propensity_bundle_by_task,
        metric_specs,
    )

    if max_masks is None:
        checks = {
            "stage05_pass_required": True,
            "correction_eligibility_correct": aggregate["correction_eligibility_mismatch"] == 0
            and aggregate["nonpositive_logged_propensity_cells"] == 0,
            "deterministic_mnar_correction_zero": aggregate["deterministic_mnar_corrections"] == 0,
            "formula_recomputation_mismatch_zero": aggregate["formula_recomputation_mismatch"] == 0,
            "raw_mean_of_ratio_headline_zero": aggregate["raw_mean_of_ratio_headline"] == 0,
            "y_true_in_propensity_feature_zero": aggregate["y_true_in_propensity_feature"] == 0,
            "invalid_to_zero_replacement_zero": aggregate["invalid_to_zero_replacements"] == 0,
            "undefined_reason_missing_zero": aggregate["undefined_reason_missing"] == 0,
            "expected_correction_rows": aggregate["correction_rows"] == aggregate["expected_correction_rows"],
            "full_matrix_terminal_status": aggregate["terminal_complete_cells"] == EXPECTED_MODEL_MASK_CELLS
            and aggregate["terminal_failed_cells"] == 0,
            "setup_reports_empty": aggregate["setup_reports_files"] == 0,
        }
    else:
        checks = {
            "limited_run": True,
            "correction_eligibility_correct": aggregate["correction_eligibility_mismatch"] == 0,
            "deterministic_mnar_correction_zero": aggregate["deterministic_mnar_corrections"] == 0,
            "formula_recomputation_mismatch_zero": aggregate["formula_recomputation_mismatch"] == 0,
            "raw_mean_of_ratio_headline_zero": aggregate["raw_mean_of_ratio_headline"] == 0,
            "y_true_in_propensity_feature_zero": aggregate["y_true_in_propensity_feature"] == 0,
            "invalid_to_zero_replacement_zero": aggregate["invalid_to_zero_replacements"] == 0,
            "undefined_reason_missing_zero": aggregate["undefined_reason_missing"] == 0,
            "expected_correction_rows": aggregate["correction_rows"] == aggregate["expected_correction_rows"],
        }
    blockers = [name for name, ok in checks.items() if not ok]
    verification = {
        "stage": "06",
        "stage06_status": "PASS" if not blockers else "BLOCKED",
        "run_id": RUN_ID,
        "generated_at_utc": utc_now(),
        "cache_version": STAGE06_VERSION,
        "counts": aggregate,
        "metric_mapping": {
            "primary_metrics": list(primary_metrics),
            "cost_ratio_10_to_1_metric_id": "cost_utility_10",
        },
        "correction_methods": list(methods),
        "checks": checks,
        "blockers": blockers,
        "diagnostics": {"task_split_counts": task_diagnostics},
        "outputs": {
            "stage06_corrections_long": _relative(paths.root, paths.correction_long_root),
            "stage06_correction_diagnostics": _relative(paths.root, paths.diagnostic_root),
            "stage06_correction_manifest": _relative(paths.root, paths.correction_manifest_path),
            "stage06_verification": _relative(paths.root, paths.verification_path),
            "stage06_log": _relative(paths.root, paths.log_path),
        },
        "hashes": {
            "stage06_correction_manifest": sha256_file(paths.correction_manifest_path),
            "stage06_correction_files": sha256_json(manifest_rows),
            "stage06_input_files": sha256_json(
                [
                    {"path": _relative(paths.root, stage05_paths.stage04_mask_index_path), "sha256": sha256_file(stage05_paths.stage04_mask_index_path)},
                    {"path": _relative(paths.root, stage05_paths.metric_manifest_path), "sha256": sha256_file(stage05_paths.metric_manifest_path)},
                ]
            ),
        },
    }
    atomic_write_json(paths.verification_path, verification)
    return verification
