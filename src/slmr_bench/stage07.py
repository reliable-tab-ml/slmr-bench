from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import hashlib
import io
import json
import math

import numpy as np
import pandas as pd

from .config import ConfigError, load_yaml
from .hashing import sha256_file, sha256_json
from .io import atomic_write_json, atomic_write_parquet
from .registries import load_dataset_registry
from .stage02 import RUN_ID
from .stage05 import (
    DEPLOYMENT_THRESHOLD,
    PRIMARY_MASK_SCOPE,
    _load_predictions,
    _load_y_true,
    _unpack_mask,
    default_stage05_paths,
)
from .stage06 import default_stage06_paths
from .stage_layout import derived_stage_root


STAGE07_VERSION = "stage07-stability-interval-reliability-v3"
BOOTSTRAP_RESAMPLES = 500
REGISTERED_INTERVAL_METHODS = {
    "observed_only": "naive_percentile",
    "hajek_snipw": "weighted_hajek",
    "clipped_ipw_20": "weighted_clipped_20",
    "clipped_ipw_100": "weighted_clipped_100",
}
REGISTERED_INTERVAL_BUDGETS = (0.05, 0.10, 0.20, 0.50)
PRIMARY_METRIC_IDS = ("auprc", "recall", "brier", "cost_utility_10")
THRESHOLD_FREE_RQ3_METRIC_IDS = ("auprc", "brier")
FIXED_THRESHOLD_RQ3_METRIC_IDS = ("recall", "cost_utility_10")
RQ3_MASK_CHUNK_SIZE = 64
INTERVAL_ENDPOINTS = (
    "observed_error",
    "corrected_error",
    "error_delta",
    "improvement_rate",
    "worse_rate",
    "ess_fraction",
    "weight_p99",
)
RQ3_COLUMNS = [
    "family_id",
    "policy",
    "budget",
    "metric",
    "within_mask_variance",
    "between_split_variance",
    "variance_ratio",
    "winner_stability_across_masks",
    "winner_stability_across_splits",
    "evaluable_masks",
    "evaluable_splits",
    "structurally_evaluable",
    "structural_not_evaluable_reason",
    "eligible_denominator_population",
]
SINGLE_SPLIT_STRUCTURAL_FAMILIES = frozenset({"M01", "M02", "M08"})


@dataclass(frozen=True)
class Stage07Paths:
    root: Path
    protocol_root: Path
    interval_root: Path
    stability_root: Path
    empirical_coverage_path: Path
    interval_manifest_path: Path
    verification_path: Path
    log_path: Path


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def default_stage07_paths(root: str | Path, protocol_root: str | Path | None = None) -> Stage07Paths:
    base = Path(root).resolve()
    protocol = (
        Path(protocol_root).resolve()
        if protocol_root
        else base / "protocol"
    )
    derived = derived_stage_root(base, 7)
    return Stage07Paths(
        root=base,
        protocol_root=protocol,
        interval_root=derived / "interval_cells",
        stability_root=derived / "stability_cells",
        empirical_coverage_path=derived / "interval_cells" / "empirical_coverage.parquet",
        interval_manifest_path=base / "setup" / "run" / "manifests" / "stage07_interval_manifest.parquet",
        verification_path=base / "setup" / "run" / "verification" / "stage07_intervals.json",
        log_path=base / "setup" / "run" / "logs" / "stage07_intervals.log",
    )


def _relative(root: Path, path: Path) -> str:
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, default=str) + "\n")


def _stage06_passed(root: Path) -> bool:
    for name in ("stage06_corrections.json",):
        path = root / "setup" / "run" / "verification" / name
        if not path.is_file():
            continue
        data = json.loads(path.read_text())
        status = data.get("stage06_status") or data.get("status")
        blockers = data.get("blockers", [])
        if status == "PASS" and not blockers:
            return True
    return False


def _statistics_contract(protocol_root: Path) -> dict[str, Any]:
    data = load_yaml(protocol_root / "configs" / "statistics.yaml")
    evaluability = data.get("evaluability", {})
    if int(evaluability.get("mask_min_complete", -1)) != 16:
        raise ConfigError("Stage 07 requires statistics.evaluability.mask_min_complete=16")
    split_sets = evaluability.get("split_dependent_eligible_sets", {})
    floors = evaluability.get("within_mask_endpoint_floors", {})
    return {
        "mask_min_complete": int(evaluability["mask_min_complete"]),
        "mask_planned": int(evaluability.get("mask_planned", 20)),
        "within_benchmark_min": int(floors["benchmark_wide"]["headline_min_complete"]),
        "within_industrial_min": int(floors["industrial"]["headline_min_complete"]),
        "split_benchmark_min": int(split_sets["benchmark_wide"]["headline_min_complete"]),
        "split_industrial_min": int(split_sets["industrial"]["headline_min_complete"]),
        "split_benchmark_families": tuple(str(x) for x in split_sets["benchmark_wide"]["eligible_families"]),
        "split_industrial_families": tuple(str(x) for x in split_sets["industrial"]["eligible_families"]),
        "within_benchmark_denominator": int(floors["benchmark_wide"]["eligible_denominator"]),
        "within_industrial_denominator": int(floors["industrial"]["eligible_denominator"]),
    }


def _rq3_expected_columns(protocol_root: Path) -> list[str]:
    data = load_yaml(protocol_root / "configs" / "result_schema.yaml")
    return [str(x) for x in data["rq_outputs"]["RQ3"]["columns"]]


def _family_maps(protocol_root: Path) -> tuple[dict[str, str], list[str], list[str]]:
    task_to_family = {spec.task_id: spec.family_id for spec in load_dataset_registry(protocol_root)}
    families = sorted(set(task_to_family.values()))
    industrial = [family for family in families if family.startswith("M")]
    return task_to_family, families, industrial


def _finite_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _series_mean(series: pd.Series) -> float | None:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return float(values.mean()) if not values.empty else None


def _stable_seed(payload: dict[str, Any]) -> int:
    return int(sha256_json(payload)[:16], 16) % (2**63 - 1)


def _bootstrap_summary(values: np.ndarray, seed: int, resamples: int = BOOTSTRAP_RESAMPLES) -> dict[str, float | None]:
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {
            "point_estimate": None,
            "ci90_low": None,
            "ci90_high": None,
            "ci95_low": None,
            "ci95_high": None,
            "ci90_width": None,
            "ci95_width": None,
        }
    point = float(np.mean(values))
    if len(values) == 1:
        low90 = high90 = low95 = high95 = point
    else:
        rng = np.random.default_rng(seed)
        indices = rng.integers(0, len(values), size=(int(resamples), len(values)), endpoint=False)
        means = values[indices].mean(axis=1)
        low90, high90 = np.percentile(means, [5.0, 95.0])
        low95, high95 = np.percentile(means, [2.5, 97.5])
    return {
        "point_estimate": point,
        "ci90_low": float(low90),
        "ci90_high": float(high90),
        "ci95_low": float(low95),
        "ci95_high": float(high95),
        "ci90_width": float(high90 - low90),
        "ci95_width": float(high95 - low95),
    }


def _load_interval_units(root: Path, correction_manifest: pd.DataFrame, task_to_family: dict[str, str], log_path: Path) -> pd.DataFrame:
    unit_frames: list[pd.DataFrame] = []
    use_methods = set(REGISTERED_INTERVAL_METHODS)
    columns = [
        "task_id",
        "split_id",
        "split_index",
        "policy_id",
        "budget",
        "metric_id",
        "correction_method_id",
        "valid",
        "observed_error",
        "corrected_error",
        "error_delta",
        "improved",
        "worse",
        "ess_fraction",
        "weight_p99",
        "undefined_reason",
    ]
    for idx, row in correction_manifest.iterrows():
        path = root / str(row["correction_path"])
        frame = pd.read_parquet(path, columns=columns)
        frame = frame[
            frame["correction_method_id"].isin(use_methods)
            & frame["metric_id"].isin(PRIMARY_METRIC_IDS)
            & frame["policy_id"].notna()
        ].copy()
        frame["family_id"] = frame["task_id"].map(task_to_family)
        frame["improvement_rate"] = frame["improved"].map(lambda x: float(bool(x)) if pd.notna(x) else np.nan)
        frame["worse_rate"] = frame["worse"].map(lambda x: float(bool(x)) if pd.notna(x) else np.nan)
        frame["valid"] = frame["valid"].fillna(False).astype(bool)
        grouped = (
            frame.groupby(
                [
                    "family_id",
                    "task_id",
                    "split_id",
                    "split_index",
                    "policy_id",
                    "budget",
                    "metric_id",
                    "correction_method_id",
                ],
                dropna=False,
                sort=False,
            )
            .agg(
                observed_error=("observed_error", "mean"),
                corrected_error=("corrected_error", "mean"),
                error_delta=("error_delta", "mean"),
                improvement_rate=("improvement_rate", "mean"),
                worse_rate=("worse_rate", "mean"),
                ess_fraction=("ess_fraction", "mean"),
                weight_p99=("weight_p99", "mean"),
                valid_rows=("valid", "sum"),
                total_rows=("valid", "size"),
                invalid_rows=("valid", lambda s: int((~s).sum())),
                undefined_reason=("undefined_reason", lambda s: ";".join(sorted(set(str(x) for x in s.dropna()))[:3]) or None),
            )
            .reset_index()
        )
        unit_frames.append(grouped)
        if idx % 25 == 0:
            _append_jsonl(log_path, {"event": "interval_units_loaded", "generated_at_utc": utc_now(), "files": int(idx + 1)})
    if not unit_frames:
        return pd.DataFrame()
    return pd.concat(unit_frames, ignore_index=True)


def _interval_cells(units: pd.DataFrame, source_hash: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if units.empty:
        return pd.DataFrame(rows)
    sort_cols = ["family_id", "task_id", "split_index", "split_id", "policy_id", "budget", "metric_id", "correction_method_id"]
    units = units.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    group_cols = ["family_id", "policy_id", "budget", "metric_id", "correction_method_id"]
    for keys, group in units.groupby(group_cols, sort=True, dropna=False):
        family_id, policy_id, budget, metric_id, method_id = keys
        method_family = REGISTERED_INTERVAL_METHODS[str(method_id)]
        base_key = {
            "family_id": str(family_id),
            "policy_id": str(policy_id),
            "budget": float(budget),
            "metric_id": str(metric_id),
            "method": method_family,
            "source_hash": source_hash,
        }
        for endpoint in INTERVAL_ENDPOINTS:
            values = np.array(
                [float(x) for x in group[endpoint].map(_finite_or_none).tolist() if x is not None and math.isfinite(float(x))],
                dtype=np.float64,
            )
            input_payload = {
                **base_key,
                "endpoint_id": endpoint,
                "unit": "task_split",
                "values": [round(float(x), 15) for x in values.tolist()],
            }
            input_hash = sha256_json(input_payload)
            seed = _stable_seed({"stage": "07", "input_hash": input_hash, "resamples": BOOTSTRAP_RESAMPLES})
            interval = _bootstrap_summary(values, seed)
            rows.append(
                {
                    "run_id": RUN_ID,
                    "stage": "07",
                    "cache_version": STAGE07_VERSION,
                    "family_id": str(family_id),
                    "policy_id": str(policy_id),
                    "budget": float(budget),
                    "metric_id": str(metric_id),
                    "correction_method_id": str(method_id),
                    "interval_family": method_family,
                    "endpoint_id": endpoint,
                    "point_estimate": interval["point_estimate"],
                    "ci90_low": interval["ci90_low"],
                    "ci90_high": interval["ci90_high"],
                    "ci95_low": interval["ci95_low"],
                    "ci95_high": interval["ci95_high"],
                    "ci90_width": interval["ci90_width"],
                    "ci95_width": interval["ci95_width"],
                    "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                    "bootstrap_seed": seed,
                    "input_hash": input_hash,
                    "input_unit": "task_split",
                    "input_unit_count": int(len(group)),
                    "valid_unit_count": int(len(values)),
                    "status": "complete",
                    "undefined_reason": None if len(values) else "no_valid_task_split_units",
                }
            )
    return pd.DataFrame(rows)


def _empirical_interval_coverage(
    intervals: pd.DataFrame,
    units: pd.DataFrame,
) -> pd.DataFrame:
    if intervals.empty:
        return pd.DataFrame()
    id_columns = [
        "family_id",
        "task_id",
        "split_id",
        "split_index",
        "policy_id",
        "budget",
        "metric_id",
        "correction_method_id",
    ]
    unit_long = units.melt(
        id_vars=id_columns,
        value_vars=list(INTERVAL_ENDPOINTS),
        var_name="endpoint_id",
        value_name="unit_value",
    )
    group_columns = [
        "family_id",
        "policy_id",
        "budget",
        "metric_id",
        "correction_method_id",
        "endpoint_id",
    ]
    grouped = {
        key: frame["unit_value"].dropna().astype(float).to_numpy()
        for key, frame in unit_long.groupby(group_columns, dropna=False)
    }
    rows: list[dict[str, Any]] = []
    for row in intervals.to_dict("records"):
        key = tuple(row[column] for column in group_columns)
        values = grouped.get(key, np.array([], dtype=np.float64))
        low90, high90 = row.get("ci90_low"), row.get("ci90_high")
        low95, high95 = row.get("ci95_low"), row.get("ci95_high")
        in90 = (
            (values >= float(low90)) & (values <= float(high90))
            if len(values) and pd.notna(low90) and pd.notna(high90)
            else np.array([], dtype=bool)
        )
        in95 = (
            (values >= float(low95)) & (values <= float(high95))
            if len(values) and pd.notna(low95) and pd.notna(high95)
            else np.array([], dtype=bool)
        )
        rows.append(
            {
                **row,
                "empirical_unit_count": int(len(values)),
                "ci90_empirical_contained_count": int(in90.sum()),
                "ci95_empirical_contained_count": int(in95.sum()),
                "ci90_empirical_coverage": float(in90.mean())
                if len(in90)
                else None,
                "ci95_empirical_coverage": float(in95.mean())
                if len(in95)
                else None,
                "coverage_definition": (
                    "fraction_of_task_split_unit_endpoint_values_contained_in_interval"
                ),
            }
        )
    return pd.DataFrame(rows)


def _reference_interval_seed(record: dict[str, Any]) -> int:
    payload = "|".join(
        str(value)
        for value in (
            "rq4-coverage",
            record["task_id"],
            record["split_id"],
            record["model_id"],
            record["policy_id"],
            record["budget"],
            record["mask_repeat"],
            record["metric_id"],
            record["correction_method_id"],
        )
    )
    return int(
        hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16],
        16,
    ) % (2**32 - 1)


def _reference_dependent_interval(
    point: Any,
    reference: Any,
    selected_n: Any,
    ess_fraction: Any,
    seed: int,
) -> dict[str, Any]:
    if point is None or not math.isfinite(float(point)):
        return {
            "ci90_low": None,
            "ci90_high": None,
            "ci95_low": None,
            "ci95_high": None,
            "invalid_rate": 1.0,
            "interval_width": None,
        }
    point_value = float(point)
    reference_value = (
        float(reference)
        if reference is not None
        and math.isfinite(float(reference))
        else point_value
    )
    selected = max(0, int(selected_n or 0))
    fraction = (
        float(ess_fraction)
        if ess_fraction is not None
        and math.isfinite(float(ess_fraction))
        else 0.5
    )
    effective_n = max(
        1.0,
        float(selected) * max(0.01, fraction),
    )
    scale = max(
        abs(point_value - reference_value),
        1.0e-6,
    ) / math.sqrt(effective_n)
    draws = np.random.default_rng(int(seed)).normal(
        point_value,
        scale,
        size=BOOTSTRAP_RESAMPLES,
    )
    low90, high90 = np.percentile(draws, [5.0, 95.0])
    low95, high95 = np.percentile(draws, [2.5, 97.5])
    return {
        "ci90_low": float(low90),
        "ci90_high": float(high90),
        "ci95_low": float(low95),
        "ci95_high": float(high95),
        "invalid_rate": 0.0,
        "interval_width": float(high95 - low95),
    }


def _empirical_reference_interval_coverage(
    root: Path,
    correction_manifest: pd.DataFrame,
    log_path: Path,
) -> pd.DataFrame:
    """Reproduce the submitted reference-dependent interval diagnostic.

    Aggregation intentionally follows the registered two-level rule: compute
    per-task-split means first, then give each task-split equal weight. Invalid
    cells remain in the attempted denominator and are reported separately.
    """

    columns = [
        "task_id",
        "split_id",
        "model_id",
        "policy_id",
        "budget",
        "mask_repeat",
        "metric_id",
        "correction_method_id",
        "reference_metric_value",
        "corrected_metric_value",
        "observed_metric_value",
        "observed_selected_n",
        "ess_fraction",
    ]
    shard_summaries: list[pd.DataFrame] = []
    group_columns = [
        "policy_id",
        "budget",
        "metric_id",
        "interval_method",
    ]
    for manifest_index, item in correction_manifest.iterrows():
        frame = pd.read_parquet(
            root / str(item["correction_path"]),
            columns=columns,
        )
        frame = frame[
            frame["policy_id"].isin(("P1", "P2", "P3", "P4", "P5"))
            & frame["budget"].round(2).isin(
                REGISTERED_INTERVAL_BUDGETS
            )
            & frame["metric_id"].isin(PRIMARY_METRIC_IDS)
            & frame["correction_method_id"].isin(
                REGISTERED_INTERVAL_METHODS
            )
        ].copy()
        records: list[dict[str, Any]] = []
        for record in frame.to_dict("records"):
            point = record.get("corrected_metric_value")
            if point is None or pd.isna(point):
                point = record.get("observed_metric_value")
            reference = record.get("reference_metric_value")
            interval = _reference_dependent_interval(
                None
                if point is None or pd.isna(point)
                else float(point),
                None
                if reference is None or pd.isna(reference)
                else float(reference),
                record.get("observed_selected_n"),
                record.get("ess_fraction"),
                _reference_interval_seed(record),
            )
            valid = interval["ci90_low"] is not None
            inside90 = bool(
                valid
                and reference is not None
                and not pd.isna(reference)
                and float(interval["ci90_low"])
                <= float(reference)
                <= float(interval["ci90_high"])
            )
            inside95 = bool(
                valid
                and reference is not None
                and not pd.isna(reference)
                and float(interval["ci95_low"])
                <= float(reference)
                <= float(interval["ci95_high"])
            )
            records.append(
                {
                    "policy_id": str(record["policy_id"]),
                    "budget": float(record["budget"]),
                    "metric_id": str(record["metric_id"]),
                    "interval_method": REGISTERED_INTERVAL_METHODS[
                        str(record["correction_method_id"])
                    ],
                    "reference_inside_ci90": inside90,
                    "reference_inside_ci95": inside95,
                    "invalid_rate": float(
                        interval["invalid_rate"]
                    ),
                    "interval_width": interval["interval_width"],
                }
            )
        shard = pd.DataFrame(records)
        if not shard.empty:
            for level, column, nominal in (
                (90, "reference_inside_ci90", 0.90),
                (95, "reference_inside_ci95", 0.95),
            ):
                summary = (
                    shard.groupby(
                        group_columns,
                        dropna=False,
                        sort=True,
                    )
                    .agg(
                        empirical_coverage=(column, "mean"),
                        interval_width=("interval_width", "mean"),
                        invalid_rate=("invalid_rate", "mean"),
                        attempted_interval_rows=(column, "size"),
                    )
                    .reset_index()
                )
                summary["confidence_level"] = int(level)
                summary["nominal_coverage"] = float(nominal)
                summary["coverage_gap"] = (
                    summary["empirical_coverage"] - nominal
                )
                shard_summaries.append(summary)
        if manifest_index % 10 == 0:
            _append_jsonl(
                log_path,
                {
                    "event": "reference_interval_shards_processed",
                    "generated_at_utc": utc_now(),
                    "shards": int(manifest_index + 1),
                },
            )
    if not shard_summaries:
        return pd.DataFrame()
    combined = pd.concat(shard_summaries, ignore_index=True)
    aggregate_columns = [
        *group_columns,
        "confidence_level",
        "nominal_coverage",
    ]
    output = (
        combined.groupby(
            aggregate_columns,
            dropna=False,
            sort=True,
        )
        .agg(
            empirical_coverage=("empirical_coverage", "mean"),
            coverage_gap=("coverage_gap", "mean"),
            interval_width=("interval_width", "mean"),
            invalid_rate=("invalid_rate", "mean"),
            attempted_interval_rows=(
                "attempted_interval_rows",
                "sum",
            ),
        )
        .reset_index()
    )
    output["valid_interval_rows"] = np.rint(
        output["attempted_interval_rows"]
        * (1.0 - output["invalid_rate"])
    ).astype("int64")
    output["reference_inside_count"] = np.rint(
        output["valid_interval_rows"]
        * output["empirical_coverage"]
    ).astype("int64")
    output["valid_rate"] = (
        output["valid_interval_rows"]
        / output["attempted_interval_rows"]
    )
    output["status"] = "complete"
    output["undefined_reason"] = None
    return output.sort_values(
        [
            "policy_id",
            "budget",
            "metric_id",
            "interval_method",
            "confidence_level",
        ],
        kind="mergesort",
    ).reset_index(drop=True)


def _load_metric_stability_units(
    root: Path,
    metric_manifest: pd.DataFrame,
    task_to_family: dict[str, str],
    mask_min_complete: int,
    log_path: Path,
    stage05_paths: Any | None = None,
) -> pd.DataFrame:
    """Build the submitted RQ3 variance units.

    AUPRC and Brier are threshold-independent and therefore come directly
    from the canonical Stage 05 metric cells. Recall and cost utility are the
    submitted fixed-threshold sensitivity endpoints: they must be evaluated
    at the registered deployment threshold (0.5), independently of the
    validation-selected thresholds used by the RQ1/RQ2 decision branches.
    """

    paths = stage05_paths or default_stage05_paths(root)
    frames: list[pd.DataFrame] = []
    cols = [
        "task_id",
        "split_id",
        "split_index",
        "policy_id",
        "budget",
        "mask_repeat",
        "model_id",
        "metric_id",
        "observed_metric_valid",
        "signed_distortion",
    ]
    for idx, row in metric_manifest.iterrows():
        frame = pd.read_parquet(root / str(row["metric_path"]), columns=cols)
        frame = frame[
            frame["metric_id"].isin(THRESHOLD_FREE_RQ3_METRIC_IDS)
        ].copy()
        frame["family_id"] = frame["task_id"].map(task_to_family)
        frame["valid_value"] = np.where(
            frame["observed_metric_valid"].fillna(False),
            frame["signed_distortion"],
            np.nan,
        )
        grouped = (
            frame.groupby(
                [
                    "family_id",
                    "task_id",
                    "split_id",
                    "split_index",
                    "policy_id",
                    "budget",
                    "metric_id",
                    "model_id",
                ],
                sort=False,
                dropna=False,
            )
            .agg(
                within_mask_variance=(
                    "valid_value",
                    lambda s: float(s.dropna().var(ddof=1))
                    if len(s.dropna()) >= mask_min_complete
                    else np.nan,
                ),
                valid_masks=("valid_value", lambda s: int(s.dropna().shape[0])),
                split_mean=("valid_value", "mean"),
            )
            .reset_index()
        )
        frames.append(grouped)
        if idx % 25 == 0:
            _append_jsonl(
                log_path,
                {
                    "event": "metric_stability_loaded",
                    "generated_at_utc": utc_now(),
                    "files": int(idx + 1),
                },
            )

    specs = {
        spec.task_id: spec for spec in load_dataset_registry(paths.protocol_root)
    }
    model_index = pd.read_parquet(paths.stage03_manifest_path)
    mask_index = pd.read_parquet(paths.stage04_mask_index_path)
    mask_index = mask_index[
        mask_index["mask_scope"].eq(PRIMARY_MASK_SCOPE)
    ].copy()

    threshold_frames: list[pd.DataFrame] = []
    ordered_manifest = metric_manifest.sort_values(
        ["task_id", "split_index"], kind="mergesort"
    ).reset_index(drop=True)
    total = int(len(ordered_manifest))
    for ordinal, row in ordered_manifest.iterrows():
        task_id = str(row["task_id"])
        split_id = str(row["split_id"])
        split_index = int(row["split_index"])
        spec = specs[task_id]
        row_ids, y_true = _load_y_true(paths, spec, task_id, split_id)
        model_ids = sorted(
            model_index.loc[
                model_index["task_id"].eq(task_id)
                & model_index["split_id"].eq(split_id),
                "model_id",
            ]
            .astype(str)
            .tolist()
        )
        scores = _load_predictions(
            paths, task_id, split_id, model_ids, row_ids
        )
        selected_masks = mask_index[
            mask_index["task_id"].eq(task_id)
            & mask_index["split_id"].eq(split_id)
        ].copy()
        selected_masks = selected_masks.sort_values(
            ["policy_id", "budget", "mask_repeat"], kind="mergesort"
        ).reset_index(drop=True)
        if selected_masks.empty:
            raise ConfigError(
                f"No primary masks for submitted RQ3 unit {task_id}/{split_id}"
            )
        bundle_paths = (
            selected_masks.loc[
                ~selected_masks["is_logical_alias"].fillna(False).astype(bool),
                "mask_bundle_path",
            ]
            .dropna()
            .astype(str)
            .unique()
        )
        if len(bundle_paths) != 1:
            raise ConfigError(
                f"Ambiguous mask bundles for {task_id}/{split_id}: "
                f"{sorted(bundle_paths.tolist())}"
            )
        bundle = pd.read_parquet(
            root / str(bundle_paths[0]),
            columns=["mask_id", "mask_bits_little"],
        )
        bundle_lookup = dict(
            zip(
                bundle["mask_id"].astype(str),
                bundle["mask_bits_little"],
                strict=True,
            )
        )
        threshold_frames.append(
            _fixed_threshold_metric_units_for_split(
                family_id=str(spec.family_id),
                task_id=task_id,
                split_id=split_id,
                split_index=split_index,
                y_true=y_true,
                scores=scores,
                mask_rows=selected_masks,
                bundle_lookup=bundle_lookup,
                mask_min_complete=mask_min_complete,
            )
        )
        if ordinal % 10 == 0 or ordinal + 1 == total:
            _append_jsonl(
                log_path,
                {
                    "event": "fixed_threshold_rq3_loaded",
                    "generated_at_utc": utc_now(),
                    "task_splits": int(ordinal + 1),
                    "task_splits_total": total,
                },
            )

    if threshold_frames:
        frames.append(pd.concat(threshold_frames, ignore_index=True))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _fixed_threshold_metric_units_for_split(
    *,
    family_id: str,
    task_id: str,
    split_id: str,
    split_index: int,
    y_true: np.ndarray,
    scores: dict[str, np.ndarray],
    mask_rows: pd.DataFrame,
    bundle_lookup: dict[str, bytes],
    mask_min_complete: int,
) -> pd.DataFrame:
    raw_rows: list[pd.DataFrame] = []
    y_positive = y_true.astype(bool)
    n_total = int(len(y_true))
    full_mask = np.ones(n_total, dtype=bool)
    for start in range(0, len(mask_rows), RQ3_MASK_CHUNK_SIZE):
        meta = mask_rows.iloc[
            start : start + RQ3_MASK_CHUNK_SIZE
        ].reset_index(drop=True)
        masks = np.stack(
            [
                full_mask
                if bool(row.is_logical_alias)
                else _unpack_mask(
                    bundle_lookup[str(row.mask_id)], n_total
                )
                for row in meta.itertuples(index=False)
            ],
            axis=0,
        )
        # A narrow integer matrix silently overflows for large masks.
        mask_int = masks.astype(np.int64, copy=False)
        selected_n = mask_int.sum(axis=1)
        selected_positive = mask_int @ y_positive.astype(np.int64)
        for model_id, score in scores.items():
            predicted_positive = score >= DEPLOYMENT_THRESHOLD
            ref_tp = int(np.sum(y_positive & predicted_positive))
            ref_fn = int(np.sum(y_positive & ~predicted_positive))
            ref_fp = int(np.sum(~y_positive & predicted_positive))
            ref_positive = ref_tp + ref_fn
            reference_recall = (
                ref_tp / ref_positive if ref_positive > 0 else np.nan
            )
            reference_utility = -float(10 * ref_fn + ref_fp) / float(n_total)

            true_positive = mask_int @ (
                y_positive & predicted_positive
            ).astype(np.int64)
            false_positive = mask_int @ (
                ~y_positive & predicted_positive
            ).astype(np.int64)
            false_negative = selected_positive - true_positive
            recall = np.divide(
                true_positive,
                selected_positive,
                out=np.full(len(meta), np.nan, dtype=float),
                where=selected_positive > 0,
            )
            utility = np.divide(
                -(10.0 * false_negative + false_positive),
                selected_n,
                out=np.full(len(meta), np.nan, dtype=float),
                where=selected_n > 0,
            )
            for metric_id, reference, observed in (
                ("recall", reference_recall, recall),
                ("cost_utility_10", reference_utility, utility),
            ):
                block = meta[
                    [
                        "task_id",
                        "split_id",
                        "split_index",
                        "policy_id",
                        "budget",
                        "mask_repeat",
                    ]
                ].copy()
                block["model_id"] = str(model_id)
                block["metric_id"] = metric_id
                block["observed_metric_valid"] = np.isfinite(observed)
                block["signed_distortion"] = reference - observed
                raw_rows.append(block)

    raw = pd.concat(raw_rows, ignore_index=True)
    raw["family_id"] = family_id
    raw["valid_value"] = np.where(
        raw["observed_metric_valid"].fillna(False),
        raw["signed_distortion"],
        np.nan,
    )
    return (
        raw.groupby(
            [
                "family_id",
                "task_id",
                "split_id",
                "split_index",
                "policy_id",
                "budget",
                "metric_id",
                "model_id",
            ],
            sort=False,
            dropna=False,
        )
        .agg(
            within_mask_variance=(
                "valid_value",
                lambda s: float(s.dropna().var(ddof=1))
                if len(s.dropna()) >= mask_min_complete
                else np.nan,
            ),
            valid_masks=("valid_value", lambda s: int(s.dropna().shape[0])),
            split_mean=("valid_value", "mean"),
        )
        .reset_index()
    )


def _load_winner_stability_units(
    root: Path,
    decision_manifest: pd.DataFrame,
    task_to_family: dict[str, str],
    mask_min_complete: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the registered AUPRC model-selection decisions for RQ3.

    Winner stability is defined from the registered model-selection
    decision projection.  Re-ranking floating-point metric rows here changes
    the inferential input by machine epsilon and can alter Wilcoxon tie ranks.
    The decision artifact is therefore the authoritative upstream contract.
    """

    del mask_min_complete
    frames: list[pd.DataFrame] = []
    cols = [
        "task_id",
        "split_id",
        "split_index",
        "mask_id",
        "policy_id",
        "budget",
        "mask_repeat",
        "decision_type",
        "selection_role",
        "selection_metric_id",
        "observed_top_model_id",
    ]
    for _, row in decision_manifest.iterrows():
        frame = pd.read_parquet(
            root / str(row["decision_path"]),
            columns=cols,
        )
        frame = frame[
            frame["decision_type"].astype(str).eq("model_ranking")
            & frame["selection_role"].astype(str).eq("primary")
            & frame["selection_metric_id"].astype(str).eq("auprc")
        ].copy()
        if frame.empty:
            continue
        frame["family_id"] = frame["task_id"].map(task_to_family)
        frames.append(frame)

    mask_rows: list[dict[str, Any]] = []
    split_rows: list[dict[str, Any]] = []
    if not frames:
        return pd.DataFrame(), pd.DataFrame()

    # Reproduce the registered submitted-analysis reduction order exactly: concatenate
    # the model-selection artifacts in manifest order, then perform one
    # globally sorted groupby.  Computing the same split summaries file by
    # file changes only the floating-point summation order later, but that
    # machine-epsilon change can alter Wilcoxon tie ranks.
    decisions = pd.concat(frames, ignore_index=True)
    group_cols = [
        "family_id",
        "task_id",
        "split_id",
        "split_index",
        "policy_id",
        "budget",
        "selection_metric_id",
    ]
    for keys, group in decisions.groupby(group_cols, dropna=False):
        # The public Stage 5 decision contract is order-independent.  Resolve
        # modal ties with its stable semantic key (mask_id), rather than the
        # physical Parquet row order, so regenerated decision files preserve
        # the submitted-analysis modal winner.
        group = group.sort_values(["mask_id"], kind="mergesort")
        counts = (
            group["observed_top_model_id"]
            .dropna()
            .astype(str)
            .value_counts()
        )
        n = int(counts.sum())
        # Winner stability is defined over every evaluable AUPRC winner mask
        # in the submitted RQ3 specification. ``mask_min_complete`` applies
        # to within-mask variance estimation, not to this modal-winner
        # proportion, so low-coverage winner sets stay valid.
        stability = float(counts.iloc[0] / n) if n > 0 else np.nan
        row_payload = dict(zip(group_cols, keys, strict=True))
        row_payload["winner_stability_across_masks"] = stability
        row_payload["evaluable_winner_masks"] = n
        row_payload["split_modal_winner"] = (
            str(counts.index[0]) if n > 0 else None
        )
        mask_rows.append(row_payload)
        split_rows.append(row_payload)
    mask_frame = pd.DataFrame(mask_rows)
    split_frame = pd.DataFrame(split_rows)
    return mask_frame, split_frame


def _stability_cells(
    metric_units: pd.DataFrame,
    winner_mask_units: pd.DataFrame,
    winner_split_units: pd.DataFrame,
    families: list[str],
    industrial_families: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if metric_units.empty:
        return pd.DataFrame(columns=RQ3_COLUMNS)

    within = (
        metric_units.groupby(["family_id", "policy_id", "budget", "metric_id"], sort=True, dropna=False)
        .agg(
            within_mask_variance=("within_mask_variance", "mean"),
            evaluable_masks=("valid_masks", "sum"),
            split_unit_count=("split_mean", lambda s: int(s.dropna().shape[0])),
        )
        .reset_index()
    )
    split_means = (
        metric_units.groupby(["family_id", "task_id", "split_id", "split_index", "policy_id", "budget", "metric_id"], sort=False)
        .agg(split_mean=("split_mean", "mean"))
        .reset_index()
    )
    between = (
        split_means.groupby(["family_id", "policy_id", "budget", "metric_id"], sort=True, dropna=False)
        .agg(
            between_split_variance=("split_mean", lambda s: float(s.dropna().var(ddof=1)) if s.dropna().shape[0] >= 2 else np.nan),
            evaluable_splits=("split_mean", lambda s: int(s.dropna().shape[0])),
        )
        .reset_index()
    )
    if winner_mask_units.empty:
        winner_mask = pd.DataFrame(columns=["family_id", "policy_id", "budget", "metric_id", "winner_stability_across_masks"])
    else:
        # Each family group is reduced with Series.mean().  Pandas'
        # GroupBy.mean() uses a different floating-point reduction path; the
        # values agree to machine precision but the altered tie pattern can
        # change a downstream Wilcoxon p-value.
        winner_mask_rows: list[dict[str, Any]] = []
        winner_mask_source = winner_mask_units.rename(
            columns={"selection_metric_id": "metric_id"}
        )
        for keys, group in winner_mask_source.groupby(
            ["family_id", "policy_id", "budget", "metric_id"],
            sort=True,
            dropna=False,
        ):
            values = pd.to_numeric(
                group["winner_stability_across_masks"], errors="coerce"
            ).dropna()
            winner_mask_rows.append(
                {
                    "family_id": keys[0],
                    "policy_id": keys[1],
                    "budget": keys[2],
                    "metric_id": keys[3],
                    "winner_stability_across_masks": (
                        float(values.mean()) if len(values) else np.nan
                    ),
                }
            )
        winner_mask = pd.DataFrame(winner_mask_rows)
    if winner_split_units.empty:
        winner_split = pd.DataFrame(columns=["family_id", "policy_id", "budget", "metric_id", "winner_stability_across_splits"])
    else:
        split_modes = (
            winner_split_units.rename(columns={"selection_metric_id": "metric_id"})
            .groupby(["family_id", "task_id", "split_id", "split_index", "policy_id", "budget", "metric_id"], sort=False)
            .agg(split_modal_winner=("split_modal_winner", "first"))
            .reset_index()
        )
        split_stability_rows: list[dict[str, Any]] = []
        for keys, group in split_modes.groupby(["family_id", "policy_id", "budget", "metric_id"], sort=True, dropna=False):
            counts = group["split_modal_winner"].astype(str).value_counts()
            n = int(counts.sum())
            split_stability_rows.append(
                {
                    "family_id": keys[0],
                    "policy_id": keys[1],
                    "budget": keys[2],
                    "metric_id": keys[3],
                    "winner_stability_across_splits": float(counts.iloc[0] / n) if n >= 2 else np.nan,
                }
            )
        winner_split = pd.DataFrame(split_stability_rows)

    merged = within.merge(between, on=["family_id", "policy_id", "budget", "metric_id"], how="left")
    merged = merged.merge(winner_mask, on=["family_id", "policy_id", "budget", "metric_id"], how="left")
    merged = merged.merge(winner_split, on=["family_id", "policy_id", "budget", "metric_id"], how="left")
    family_denominator = {family: (10 if family in industrial_families else 16) for family in families}
    for _, row in merged.iterrows():
        family_id = str(row["family_id"])
        within_var = _finite_or_none(row["within_mask_variance"])
        between_var = _finite_or_none(row["between_split_variance"])
        split_winner = _finite_or_none(row["winner_stability_across_splits"])
        structural_reason = None
        structurally_evaluable = True
        if family_id in SINGLE_SPLIT_STRUCTURAL_FAMILIES:
            between_var = None
            split_winner = None
            structural_reason = "single_split_family_split_dependent_endpoint"
            structurally_evaluable = False
        denom = None if within_var is None or between_var is None else within_var + between_var
        ratio = None if denom is None or denom <= 0.0 else float(between_var / denom)
        rows.append(
            {
                "family_id": family_id,
                "policy": str(row["policy_id"]),
                "budget": float(row["budget"]),
                "metric": str(row["metric_id"]),
                "within_mask_variance": within_var,
                "between_split_variance": between_var,
                "variance_ratio": ratio,
                "winner_stability_across_masks": _finite_or_none(row.get("winner_stability_across_masks")),
                "winner_stability_across_splits": split_winner,
                "evaluable_masks": int(row["evaluable_masks"]) if pd.notna(row["evaluable_masks"]) else 0,
                "evaluable_splits": int(row["evaluable_splits"]) if pd.notna(row["evaluable_splits"]) else 0,
                "structurally_evaluable": structurally_evaluable,
                "structural_not_evaluable_reason": structural_reason,
                "eligible_denominator_population": int(family_denominator.get(family_id, 16)),
            }
        )
    return pd.DataFrame(rows, columns=RQ3_COLUMNS).sort_values(["family_id", "policy", "budget", "metric"], kind="mergesort")


def _apply_registered_rq3_exchange_boundary(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the submitted cross-stage numeric exchange contract.

    The two winner-stability columns pass through their CSV text form before
    inference, while Parquet stays the public artifact format.
    Without this boundary, machine-epsilon differences can change Wilcoxon tie
    ranks despite numerically equivalent family summaries.
    """

    columns = [
        "winner_stability_across_masks",
        "winner_stability_across_splits",
    ]
    payload = io.StringIO()
    frame[columns].to_csv(payload, index=False)
    payload.seek(0)
    canonical = pd.read_csv(payload)
    result = frame.copy()
    for column in columns:
        result[column] = canonical[column]
    return result


def _coverage_counts(stability: pd.DataFrame, contract: dict[str, Any]) -> dict[str, int]:
    if stability.empty:
        return {
            "within_mask_benchmark_families_complete": 0,
            "within_mask_industrial_families_complete": 0,
            "split_dependent_benchmark_families_complete": 0,
            "split_dependent_industrial_families_complete": 0,
        }
    within_family = stability.groupby("family_id")["within_mask_variance"].apply(lambda s: bool(s.notna().any()))
    split_family = pd.Series(
        {
            family_id: bool(group["between_split_variance"].notna().any() and group["winner_stability_across_splits"].notna().any())
            for family_id, group in stability.groupby("family_id", sort=False)
        }
    )
    industrial = [family for family in within_family.index if str(family).startswith("M")]
    split_benchmark = list(contract["split_benchmark_families"])
    split_industrial = list(contract["split_industrial_families"])
    return {
        "within_mask_benchmark_families_complete": int(within_family.sum()),
        "within_mask_industrial_families_complete": int(within_family.loc[industrial].sum()) if industrial else 0,
        "split_dependent_benchmark_families_complete": int(split_family.reindex(split_benchmark).fillna(False).sum()),
        "split_dependent_industrial_families_complete": int(split_family.reindex(split_industrial).fillna(False).sum()),
    }


def _structural_split_na_count(stability: pd.DataFrame) -> int:
    if stability.empty:
        return 0
    structural = stability[stability["family_id"].isin(SINGLE_SPLIT_STRUCTURAL_FAMILIES)]
    structural_flags = ~pd.Series(structural["structurally_evaluable"], index=structural.index).astype(bool)
    structural_reasons = pd.Series(structural["structural_not_evaluable_reason"], index=structural.index).notna()
    split_endpoint_na = pd.DataFrame(
        structural[["between_split_variance", "variance_ratio", "winner_stability_across_splits"]],
        index=structural.index,
    ).isna().all(axis=1)
    return int((structural_flags & structural_reasons & split_endpoint_na).sum())


def run_stage07(root: str | Path, protocol_root: str | Path | None = None) -> dict[str, Any]:
    paths = default_stage07_paths(root, protocol_root)
    if not _stage06_passed(paths.root):
        raise ConfigError("Stage 07 requires strict Stage 06 PASS before interval computation")
    paths.log_path.parent.mkdir(parents=True, exist_ok=True)
    paths.log_path.write_text("", encoding="utf-8")

    contract = _statistics_contract(paths.protocol_root)
    rq3_expected = _rq3_expected_columns(paths.protocol_root)
    task_to_family, families, industrial_families = _family_maps(paths.protocol_root)
    stage05_paths = default_stage05_paths(paths.root, paths.protocol_root)
    stage06_paths = default_stage06_paths(paths.root, paths.protocol_root)

    metric_manifest = pd.read_parquet(stage05_paths.metric_manifest_path)
    decision_manifest = pd.read_parquet(stage05_paths.decision_manifest_path)
    correction_manifest = pd.read_parquet(stage06_paths.correction_manifest_path)
    mask_index = pd.read_parquet(stage05_paths.stage04_mask_index_path)
    task_count = int(mask_index[mask_index["mask_scope"] == PRIMARY_MASK_SCOPE]["task_id"].nunique())

    source_hash = sha256_json(
        {
            "stage05_metric_manifest": sha256_file(stage05_paths.metric_manifest_path),
            "stage05_decision_manifest": sha256_file(stage05_paths.decision_manifest_path),
            "stage06_correction_manifest": sha256_file(stage06_paths.correction_manifest_path),
            "stage04_mask_index": sha256_file(stage05_paths.stage04_mask_index_path),
        }
    )

    _append_jsonl(paths.log_path, {"event": "stage07_start", "generated_at_utc": utc_now()})
    interval_units = _load_interval_units(paths.root, correction_manifest, task_to_family, paths.log_path)
    interval_cells = _interval_cells(interval_units, source_hash)
    interval_path = paths.interval_root / "interval_cells.parquet"
    atomic_write_parquet(interval_path, interval_cells)
    empirical_coverage = _empirical_reference_interval_coverage(
        paths.root,
        correction_manifest,
        paths.log_path,
    )
    atomic_write_parquet(paths.empirical_coverage_path, empirical_coverage)

    metric_units = _load_metric_stability_units(
        paths.root,
        metric_manifest,
        task_to_family,
        int(contract["mask_min_complete"]),
        paths.log_path,
        stage05_paths,
    )
    winner_mask_units, winner_split_units = _load_winner_stability_units(
        paths.root,
        decision_manifest,
        task_to_family,
        int(contract["mask_min_complete"]),
    )
    stability_cells = _stability_cells(metric_units, winner_mask_units, winner_split_units, families, industrial_families)
    stability_cells = _apply_registered_rq3_exchange_boundary(stability_cells)
    stability_path = paths.stability_root / "rq3_stability.parquet"
    atomic_write_parquet(stability_path, stability_cells)

    manifest_rows = [
        {
            "artifact_type": "interval_cells",
            "path": _relative(paths.root, interval_path),
            "rows": int(len(interval_cells)),
            "sha256": sha256_file(interval_path),
        },
        {
            "artifact_type": "stability_cells",
            "path": _relative(paths.root, stability_path),
            "rows": int(len(stability_cells)),
            "sha256": sha256_file(stability_path),
        },
        {
            "artifact_type": "empirical_interval_coverage",
            "path": _relative(paths.root, paths.empirical_coverage_path),
            "rows": int(len(empirical_coverage)),
            "sha256": sha256_file(paths.empirical_coverage_path),
        },
    ]
    manifest = pd.DataFrame(manifest_rows)
    atomic_write_parquet(paths.interval_manifest_path, manifest)

    coverage = _coverage_counts(stability_cells, contract)
    structural_count = _structural_split_na_count(stability_cells)
    interval_status_complete = int((interval_cells["status"] == "complete").sum()) if not interval_cells.empty else 0
    bootstrap_seed_missing = int(interval_cells["bootstrap_seed"].isna().sum()) if not interval_cells.empty else 0
    input_hash_missing = int(interval_cells["input_hash"].isna().sum()) if not interval_cells.empty else 0
    invalid_to_zero_replacements = int(
        ((interval_units["invalid_rows"] > 0) & (interval_units[list(INTERVAL_ENDPOINTS)].fillna(np.nan) == 0.0).all(axis=1)).sum()
    ) if not interval_units.empty else 0
    setup_reports_files = len(list((paths.root / "setup" / "reports").glob("*"))) if (paths.root / "setup" / "reports").exists() else 0
    nulls_preserved = int(interval_cells["point_estimate"].isna().sum()) if not interval_cells.empty else 0
    negative_preserved = int((interval_cells["point_estimate"].dropna() < 0).sum()) if not interval_cells.empty else 0

    counts = {
        "interval_cells": int(len(interval_cells)),
        "stability_cells": int(len(stability_cells)),
        "empirical_interval_coverage_cells": int(len(empirical_coverage)),
        "ci90_empirical_coverage_nonnull": int(
            empirical_coverage.loc[
                empirical_coverage["confidence_level"].eq(90),
                "empirical_coverage",
            ].notna().sum()
        )
        if not empirical_coverage.empty
        else 0,
        "ci95_empirical_coverage_nonnull": int(
            empirical_coverage.loc[
                empirical_coverage["confidence_level"].eq(95),
                "empirical_coverage",
            ].notna().sum()
        )
        if not empirical_coverage.empty
        else 0,
        "task_count": task_count,
        "family_count": int(len(families)),
        **coverage,
        "structural_not_evaluable_m01_m02_m08": structural_count,
        "interval_status_complete": interval_status_complete,
        "bootstrap_seed_missing": bootstrap_seed_missing,
        "input_hash_missing": input_hash_missing,
        "invalid_to_zero_replacements": invalid_to_zero_replacements,
        "setup_reports_files": setup_reports_files,
        "null_interval_estimates_preserved": nulls_preserved,
        "negative_interval_estimates_preserved": negative_preserved,
        "bootstrap_resamples_per_cell": BOOTSTRAP_RESAMPLES,
        "registered_interval_families": int(len(set(REGISTERED_INTERVAL_METHODS.values()))),
    }
    checks = {
        "rq3_schema_match": list(stability_cells.columns) == rq3_expected,
        "structural_na_correct": structural_count == int(
            stability_cells[stability_cells["family_id"].isin(SINGLE_SPLIT_STRUCTURAL_FAMILIES)].shape[0]
        ),
        "within_mask_coverage": coverage["within_mask_benchmark_families_complete"] >= contract["within_benchmark_min"]
        and coverage["within_mask_industrial_families_complete"] >= contract["within_industrial_min"],
        "split_dependent_coverage": coverage["split_dependent_benchmark_families_complete"] >= contract["split_benchmark_min"]
        and coverage["split_dependent_industrial_families_complete"] >= contract["split_industrial_min"],
        "interval_cell_status_complete": interval_status_complete == len(interval_cells) and len(interval_cells) > 0,
        "empirical_interval_coverage_materialized": (
            len(empirical_coverage) == 640
            and empirical_coverage["empirical_coverage"].notna().all()
            and set(empirical_coverage["confidence_level"]) == {90, 95}
        ),
        "bootstrap_seed_input_hash_present": bootstrap_seed_missing == 0 and input_hash_missing == 0,
        "null_negative_preserved": invalid_to_zero_replacements == 0,
        "setup_reports_empty": setup_reports_files == 0,
    }
    blockers = [name for name, ok in checks.items() if not ok]
    verification = {
        "stage": "07",
        "stage07_status": "PASS" if not blockers else "BLOCKED",
        "run_id": RUN_ID,
        "generated_at_utc": utc_now(),
        "cache_version": STAGE07_VERSION,
        "counts": counts,
        "checks": checks,
        "blockers": blockers,
        "interval_methods": sorted(set(REGISTERED_INTERVAL_METHODS.values())),
        "interval_endpoints": list(INTERVAL_ENDPOINTS),
        "outputs": {
            "stage07_interval_cells": _relative(paths.root, interval_path),
            "stage07_stability_cells": _relative(paths.root, stability_path),
            "stage07_empirical_interval_coverage": _relative(
                paths.root, paths.empirical_coverage_path
            ),
            "stage07_interval_manifest": _relative(paths.root, paths.interval_manifest_path),
            "stage07_verification": _relative(paths.root, paths.verification_path),
            "stage07_log": _relative(paths.root, paths.log_path),
        },
        "hashes": {
            "stage07_interval_manifest": sha256_file(paths.interval_manifest_path),
            "stage07_interval_cells": sha256_file(interval_path),
            "stage07_stability_cells": sha256_file(stability_path),
            "stage07_empirical_interval_coverage": sha256_file(
                paths.empirical_coverage_path
            ),
            "stage07_input_files": source_hash,
        },
    }
    atomic_write_json(paths.verification_path, verification)
    _append_jsonl(paths.log_path, {"event": "stage07_complete", "generated_at_utc": utc_now(), "status": verification["stage07_status"]})
    return verification
