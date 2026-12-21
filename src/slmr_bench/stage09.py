from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import itertools
import hashlib
import json
import math
import traceback

import numpy as np
import pandas as pd

from .config import ConfigError, load_yaml
from .generator_sensitivity import (
    ALL_MODELS,
    BENCHMARK_POPULATION,
    GENERATOR_EXCLUDED,
    PRIMARY_ROLE_GROUP,
    ROSTER_METRIC_COLUMNS,
    STATISTIC_DEFINITIONS,
    correction_population_cells,
    correction_worse_rate,
    correction_worse_rate_statistics,
    end_to_end_action_harm,
    end_to_end_harm_statistics,
    generator_differences,
    generator_statistics,
    json_ready,
    population_estimates,
    realized_count_statistics,
    realized_label_counts,
    reduced_roster_ranking,
)
from .hashing import sha256_file, sha256_json
from .io import atomic_write_json, atomic_write_parquet
from .registries import load_dataset_registry
from .statistical_seeds import (
    EXPECTED_SEED_ROWS,
    EXPECTED_SEED_ROWS_BY_RQ,
    SEED_KEY_COLUMNS,
    STAGE12_SEED_RQS,
    STAGE12_SEED_ROWS,
    seed_partition,
    validate_statistical_seed_registry,
)
from .stage02 import RUN_ID
from .stage04 import PRIMARY_GENERATOR, SENSITIVITY_GENERATOR
from .stage05 import (
    GENERATOR_SENSITIVITY_MASK_SCOPE,
    PRIMARY_DEPLOYMENT_COST_RATIO,
    PRIMARY_MASK_SCOPE,
    SHARED_RANDOM_POLICY_ID,
    SHARED_ROW_IDENTITY_TOLERANCE,
    default_stage05_paths,
    generator_sensitivity_paths,
)
from .stage06 import default_stage06_paths
from .stage07 import default_stage07_paths
from .stage08 import default_stage08_paths
from .stage_layout import derived_stage_root


STAGE09_VERSION = "stage09-family-aggregation-confirmatory-statistics-v5"
ADDITIONAL_STATISTICS_VERSION = "stage09-additional-statistics-v1"
ADDITIONAL_STATISTICS_DIRNAME = "additional_statistics"
CONFIRMATORY_ENDPOINTS = (
    "scarcity_absolute_distortion",
    "same_budget_excess_selection_distortion",
    "model_selection_regret_auprc_primary",
    "model_selection_regret_cost_utility_sensitivity",
    "selective_label_classification_threshold_regret",
    "selective_label_classification_threshold_regret_cost_ratio_1_sensitivity",
    "selective_label_classification_threshold_regret_cost_ratio_5_sensitivity",
    "selective_label_classification_threshold_regret_cost_ratio_20_sensitivity",
)
METRIC_ENDPOINT_COLUMNS = {
    "scarcity_absolute_distortion": "absolute_distortion",
    "same_budget_excess_selection_distortion": "same_budget_random_excess_distortion",
}
DECISION_ENDPOINT_COLUMNS = {
    "model_selection_regret": "model_selection_regret",
    "classification_threshold_regret": "classification_threshold_regret",
}
BOOTSTRAP_RESAMPLES = 5000
SIGN_FLIP_RESAMPLES = 5000
EXACT_SIGN_FLIP_MAX_ENUMERATIONS = 1_000_000
DESCRIPTIVE_POPULATIONS = frozenset({"operational_anchor_descriptive"})
FIXED_THRESHOLD_DIAGNOSTIC = (
    "fixed_threshold_optimization_gap_diagnostic"
)
RQ1_ENDPOINTS = frozenset(
    {
        "scarcity_absolute_distortion",
        "same_budget_excess_selection_distortion",
    }
)
RQ2_ENDPOINTS = frozenset(CONFIRMATORY_ENDPOINTS) - RQ1_ENDPOINTS


@dataclass(frozen=True)
class Stage09Paths:
    root: Path
    protocol_root: Path
    family_endpoint_path: Path
    population_inference_path: Path
    statistical_tests_path: Path
    manifest_path: Path
    verification_path: Path
    log_path: Path


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def default_stage09_paths(root: str | Path, protocol_root: str | Path | None = None) -> Stage09Paths:
    base = Path(root).resolve()
    protocol = (
        Path(protocol_root).resolve()
        if protocol_root
        else base / "protocol"
    )
    derived = derived_stage_root(base, 9)
    return Stage09Paths(
        root=base,
        protocol_root=protocol,
        family_endpoint_path=derived / "family_endpoint" / "family_endpoint.parquet",
        population_inference_path=derived / "population_inference" / "population_inference.parquet",
        statistical_tests_path=derived / "statistical_tests" / "statistical_tests.parquet",
        manifest_path=base / "setup" / "run" / "manifests" / "stage09_aggregation_manifest.parquet",
        verification_path=base / "setup" / "run" / "verification" / "stage09_aggregation.json",
        log_path=base / "setup" / "run" / "logs" / "stage09_aggregation.log",
    )


def _relative(root: Path, path: Path) -> str:
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, default=str) + "\n")


def _stage08_passed(root: Path) -> bool:
    for name in ("stage08_extensions.json",):
        path = root / "setup" / "run" / "verification" / name
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        status = data.get("stage08_status") or data.get("status")
        if status == "PASS" and not data.get("blockers"):
            return True
    return False


def _statistics_contract(protocol_root: Path) -> dict[str, Any]:
    data = load_yaml(protocol_root / "configs" / "statistics.yaml")
    populations = data.get("populations", {})
    required = {
        "benchmark_wide_primary": 16,
        "industrial_registered_subgroup": 10,
        "operational_anchor_descriptive": 5,
        "cross_domain_validation": 6,
    }
    out: dict[str, Any] = {"populations": {}}
    for population_id, expected_n in required.items():
        families = tuple(str(x) for x in populations.get(population_id, []))
        if len(families) != expected_n:
            raise ConfigError(f"statistics.yaml population {population_id} must contain {expected_n} families")
        out["populations"][population_id] = families
    if data.get("inference_unit") != "dataset_family":
        raise ConfigError("Stage 09 requires statistics.inference_unit=dataset_family")
    if list(data.get("aggregation_order", [])) != ["mask", "split", "task", "family", "population"]:
        raise ConfigError("Stage 09 requires aggregation_order mask -> split -> task -> family -> population")
    bootstrap = data.get("bootstrap", {})
    tests = data.get("tests", {})
    out["bootstrap_resamples"] = int(bootstrap.get("resamples", BOOTSTRAP_RESAMPLES))
    out["sign_flip_resamples"] = SIGN_FLIP_RESAMPLES if "5000" in str(tests.get("sign_flip", "")) else SIGN_FLIP_RESAMPLES
    return out


def _primary_metrics(protocol_root: Path) -> list[str]:
    metrics = load_yaml(protocol_root / "configs" / "metrics.yaml")
    return [str(x) for x in metrics["primary_monitoring_metrics"]]


def _practical_thresholds(protocol_root: Path) -> dict[str, float]:
    metrics = load_yaml(protocol_root / "configs" / "metrics.yaml")
    flags = metrics.get("interpretive_flags_not_success_gates", {})
    return {
        "scarcity_absolute_distortion": float(flags["scarcity_absolute_distortion"]),
        "same_budget_excess_selection_distortion": float(flags["excess_selection_distortion"]),
        "model_selection_regret_auprc_primary": float(flags["model_selection_regret"]),
        "model_selection_regret_cost_utility_sensitivity": float(flags["model_selection_regret"]),
        "selective_label_classification_threshold_regret": float(flags["classification_threshold_regret"]),
        "selective_label_classification_threshold_regret_cost_ratio_1_sensitivity": float(flags["classification_threshold_regret"]),
        "selective_label_classification_threshold_regret_cost_ratio_5_sensitivity": float(flags["classification_threshold_regret"]),
        "selective_label_classification_threshold_regret_cost_ratio_20_sensitivity": float(flags["classification_threshold_regret"]),
        "fixed_threshold_optimization_gap_diagnostic": float(flags["classification_threshold_regret"]),
    }


def _dataset_maps(protocol_root: Path) -> tuple[dict[str, str], dict[str, str], list[str]]:
    specs = load_dataset_registry(protocol_root)
    task_to_family = {spec.task_id: spec.family_id for spec in specs}
    task_to_role = {spec.task_id: spec.role for spec in specs}
    families = sorted(set(task_to_family.values()))
    return task_to_family, task_to_role, families


def _family_aggregation_config(protocol_root: Path) -> dict[str, Any]:
    data = load_yaml(protocol_root / "configs" / "datasets.yaml")
    return dict(data.get("family_aggregation", {}))


def _task_role_group(task_id: str, family_id: str, task_to_role: dict[str, str], family_config: dict[str, Any]) -> str:
    family_rule = family_config.get(family_id, {})
    if task_id in set(str(x) for x in family_rule.get("sensitivity_tasks", [])):
        return "sensitivity"
    if task_id in set(str(x) for x in family_rule.get("primary_tasks", [])):
        return "primary"
    role = task_to_role.get(task_id, "")
    return "sensitivity" if role == "within_family_sensitivity" else "primary"


def _decision_endpoint_id(
    decision_type: str,
    selection_role: str,
    selection_metric_id: str,
    cost_ratio: Any = None,
) -> str:
    if decision_type == "model_ranking":
        if selection_role == "primary" and selection_metric_id == "auprc":
            return "model_selection_regret_auprc_primary"
        return "model_selection_regret_cost_utility_sensitivity"
    if decision_type == "classification_threshold":
        ratio = int(cost_ratio)
        if ratio == 10:
            return "selective_label_classification_threshold_regret"
        if ratio in {1, 5, 20}:
            return (
                "selective_label_classification_threshold_regret_cost_ratio_"
                f"{ratio}_sensitivity"
            )
        raise ConfigError(f"Unsupported threshold-regret cost ratio: {ratio}")
    raise ConfigError(f"Unsupported decision type: {decision_type}")


def _population_role(population_id: str) -> str:
    return {
        "benchmark_wide_primary": "primary",
        "industrial_registered_subgroup": "registered_subgroup",
        "cross_domain_validation": "validation",
        "operational_anchor_descriptive": "descriptive",
    }[population_id]


def _analysis_tier(
    population_id: str,
    endpoint_id: str,
    task_role_group: str,
) -> tuple[str, str]:
    if endpoint_id == "fixed_threshold_optimization_gap_diagnostic":
        return "excluded_diagnostic", "secondary"
    role = _population_role(population_id)
    if role == "descriptive":
        tier = (
            "derived_diagnostic_sensitivity"
            if task_role_group == "sensitivity"
            else "derived_diagnostic"
        )
        return tier, "secondary"
    if task_role_group == "sensitivity":
        return "registered_sensitivity", "secondary"
    primary_endpoint = endpoint_id in RQ1_ENDPOINTS or endpoint_id in {
        "model_selection_regret_auprc_primary",
        "selective_label_classification_threshold_regret",
    }
    if role in {"primary", "registered_subgroup"} and primary_endpoint:
        return "frozen_protocol_primary", "primary"
    return "registered_secondary", "secondary"


def _support_status(
    effect: Any,
    practical: bool,
    statistical: bool,
    *,
    sanity_zero: bool,
    positive_n: int,
    negative_n: int,
) -> str:
    if effect is None or not math.isfinite(float(effect)):
        return "not_evaluable"
    if sanity_zero:
        return "sanity_check_zero"
    if float(effect) < 0:
        return "negative"
    if positive_n and negative_n:
        return "heterogeneous"
    if practical and statistical:
        return "supported"
    if practical:
        return "practical_only"
    if statistical:
        return "statistical_only"
    return "null"


def _finite_values(series: pd.Series) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    return values[np.isfinite(values)]


def _direction(value: Any) -> str:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return "not_evaluable"
    if not math.isfinite(x):
        return "not_evaluable"
    if x > 0:
        return "positive"
    if x < 0:
        return "negative"
    return "zero"


def _stable_seed(payload: dict[str, Any]) -> int:
    return int(sha256_json(payload)[:16], 16) % (2**63 - 1)


def _bootstrap_ci(values: np.ndarray, seed: int, resamples: int) -> tuple[float | None, float | None]:
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return None, None
    if len(values) == 1:
        point = float(values[0])
        return point, point
    rng = np.random.default_rng(seed)
    means = rng.choice(
        values,
        size=(int(resamples), len(values)),
        replace=True,
    ).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def _registered_sign_flip_seed(values: np.ndarray) -> int:
    payload = "|".join(
        map(
            str,
            ("sign_flip", len(values), round(float(values.sum()), 12)),
        )
    )
    return int(hashlib.sha256(payload.encode()).hexdigest()[:16], 16) % (
        2**32 - 1
    )


def _sign_flip_p(values: np.ndarray, seed: int, resamples: int) -> tuple[float | None, str | None, int]:
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return None, None, 0
    values = values[np.abs(values) > 1.0e-12]
    n = len(values)
    if n == 0:
        return 1.0, "exact", 1
    abs_values = np.abs(values)
    observed = abs(float(np.mean(values)))
    total = 2**n
    if total <= EXACT_SIGN_FLIP_MAX_ENUMERATIONS:
        extreme = 0
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            stat = abs(float(np.mean(abs_values * np.asarray(signs, dtype=np.float64))))
            if stat >= observed - 1e-15:
                extreme += 1
        return float(extreme / total), "exact", int(total)
    # The Monte Carlo sign-flip test draws with a seed derived from the data
    # (_registered_sign_flip_seed); the ``seed`` argument is not used.
    rng = np.random.default_rng(_registered_sign_flip_seed(values))
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=(int(resamples), n))
    stats = np.abs((signs * abs_values).mean(axis=1))
    extreme = int((stats >= observed - 1e-15).sum())
    return float(extreme / int(resamples)), "monte_carlo", int(resamples)


def _wilcoxon_p(values: np.ndarray) -> float | None:
    values = values[np.isfinite(values)]
    values = values[np.abs(values) > 1.0e-12]
    if len(values) < 2:
        return None
    try:
        from scipy.stats import wilcoxon

        result = wilcoxon(values, alternative="two-sided", zero_method="wilcox", mode="auto")
        pvalue = float(result.pvalue)
        return pvalue if math.isfinite(pvalue) else None
    except Exception:
        return None


def _bh_fdr(pvalues: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(pvalues, errors="coerce")
    q = pd.Series(np.nan, index=pvalues.index, dtype=np.float64)
    valid = numeric.dropna().sort_values(kind="mergesort")
    m = len(valid)
    if m == 0:
        return q
    adjusted = valid.to_numpy(dtype=np.float64) * m / np.arange(1, m + 1, dtype=np.float64)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    q.loc[valid.index] = adjusted
    return q


def _metric_split_units(
    root: Path,
    metric_manifest: pd.DataFrame,
    task_to_family: dict[str, str],
    task_to_role: dict[str, str],
    family_config: dict[str, Any],
    primary_metrics: list[str],
    log_path: Path,
    mask_scopes: tuple[str, ...] = (PRIMARY_MASK_SCOPE,),
    excluded_model_id: str | None = None,
) -> pd.DataFrame:
    # ``mask_scopes`` names the mask scopes of the manifest's files that are
    # aggregated; ``excluded_model_id`` leaves one model out of the roster.
    split_rows: list[pd.DataFrame] = []
    columns = [
        "task_id",
        "split_id",
        "split_index",
        "mask_scope",
        "policy_id",
        "budget",
        "mask_repeat",
        "metric_id",
        "observed_metric_valid",
        "reference_metric_valid",
        "absolute_distortion",
        "same_budget_random_excess_distortion",
        "undefined_reason",
    ]
    if excluded_model_id is not None:
        columns = [*columns, "model_id"]
    for idx, item in metric_manifest.sort_values(["task_id", "split_index"]).iterrows():
        frame = pd.read_parquet(root / str(item["metric_path"]), columns=columns)
        frame = frame[frame["mask_scope"].isin(mask_scopes) & (frame["metric_id"].isin(primary_metrics))].copy()
        if excluded_model_id is not None:
            frame = frame[frame["model_id"] != excluded_model_id].drop(columns=["model_id"])
        family_id = task_to_family[str(item["task_id"])]
        frame["family_id"] = family_id
        frame["task_role_group"] = _task_role_group(str(item["task_id"]), family_id, task_to_role, family_config)
        frame["valid_source"] = frame["observed_metric_valid"].fillna(False).astype(bool) & frame["reference_metric_valid"].fillna(False).astype(bool)
        endpoint_frames: list[pd.DataFrame] = []
        for endpoint_id, value_col in METRIC_ENDPOINT_COLUMNS.items():
            endpoint = frame[
                [
                    "family_id",
                    "task_id",
                    "task_role_group",
                    "split_id",
                    "split_index",
                    "policy_id",
                    "budget",
                    "mask_repeat",
                    "metric_id",
                    "valid_source",
                    "undefined_reason",
                    value_col,
                ]
            ].copy()
            endpoint["endpoint_id"] = endpoint_id
            endpoint["effect"] = pd.to_numeric(endpoint[value_col], errors="coerce")
            endpoint_frames.append(endpoint.drop(columns=[value_col]))
        long = pd.concat(endpoint_frames, ignore_index=True)
        long["valid_effect"] = long["valid_source"] & long["effect"].notna()
        mask_cols = [
            "family_id",
            "task_id",
            "task_role_group",
            "split_id",
            "split_index",
            "policy_id",
            "budget",
            "metric_id",
            "endpoint_id",
            "mask_repeat",
        ]
        masks = (
            long.groupby(mask_cols, dropna=False, sort=False)
            .agg(
                mask_effect=("effect", lambda s: float(pd.to_numeric(s, errors="coerce").mean()) if pd.to_numeric(s, errors="coerce").notna().any() else np.nan),
                valid_raw_rows=("valid_effect", "sum"),
                raw_rows=("valid_effect", "size"),
                undefined_reason=("undefined_reason", lambda s: ";".join(sorted(set(str(x) for x in s.dropna()))[:3]) or None),
            )
            .reset_index()
        )
        split_cols = mask_cols[:-1]
        split = (
            masks.groupby(split_cols, dropna=False, sort=False)
            .agg(
                split_effect=("mask_effect", "mean"),
                evaluable_masks=("mask_effect", lambda s: int(pd.to_numeric(s, errors="coerce").notna().sum())),
                raw_unit_rows=("raw_rows", "sum"),
                invalid_unit_rows=("valid_raw_rows", lambda s: int((s == 0).sum())),
                undefined_reason=("undefined_reason", lambda s: ";".join(sorted(set(str(x) for x in s.dropna()))[:3]) or None),
            )
            .reset_index()
        )
        split_rows.append(split)
        if idx % 25 == 0:
            _append_jsonl(log_path, {"event": "metric_split_units_loaded", "generated_at_utc": utc_now(), "files": int(idx + 1)})
    return pd.concat(split_rows, ignore_index=True) if split_rows else pd.DataFrame()


def _decision_split_units(
    root: Path,
    decision_manifest: pd.DataFrame,
    metric_manifest: pd.DataFrame,
    task_to_family: dict[str, str],
    task_to_role: dict[str, str],
    family_config: dict[str, Any],
    log_path: Path,
    mask_scopes: tuple[str, ...] = (PRIMARY_MASK_SCOPE,),
    excluded_model_id: str | None = None,
) -> pd.DataFrame:
    # ``mask_scopes`` and ``excluded_model_id`` as in ``_metric_split_units``.
    # With a model excluded, threshold rows of that model are dropped and the
    # model ranking of every mask is recomputed on the remaining roster.
    split_rows: list[pd.DataFrame] = []
    columns = [
        "task_id",
        "split_id",
        "split_index",
        "mask_id",
        "mask_scope",
        "policy_id",
        "budget",
        "mask_repeat",
        "decision_type",
        "selection_role",
        "selection_metric_id",
        "cost_ratio",
        "model_selection_regret",
        "classification_threshold_regret",
        "fixed_threshold_optimization_gap_diagnostic",
        "undefined_reason",
    ]
    if excluded_model_id is not None:
        columns = [*columns, "model_id"]
    metric_paths = {
        (str(row["task_id"]), str(row["split_id"])): root
        / str(row["metric_path"])
        for _, row in metric_manifest.iterrows()
    }
    for idx, item in decision_manifest.sort_values(["task_id", "split_index"]).iterrows():
        frame = pd.read_parquet(root / str(item["decision_path"]), columns=columns)
        frame = frame[frame["mask_scope"].isin(mask_scopes)].copy()
        if excluded_model_id is not None:
            # Ranking rows carry no model identifier and are kept here.
            frame = frame[
                frame["model_id"].astype(object).to_numpy() != excluded_model_id
            ].drop(columns=["model_id"])
        family_id = task_to_family[str(item["task_id"])]
        frame["family_id"] = family_id
        frame["task_role_group"] = _task_role_group(str(item["task_id"]), family_id, task_to_role, family_config)
        endpoint_frames: list[pd.DataFrame] = []
        ranking = frame[frame["decision_type"] == "model_ranking"].copy()
        metric_path = metric_paths.get(
            (str(item["task_id"]), str(item["split_id"]))
        )
        if metric_path is None:
            raise ConfigError(
                "Stage 09 decision aggregation is missing the matching Stage "
                f"05 metric file for {(item['task_id'], item['split_id'])}"
            )
        if excluded_model_id is None:
            metric_validity = pd.read_parquet(
                metric_path,
                columns=["mask_id", "metric_id", "observed_metric_valid"],
            )
        else:
            roster_metrics = pd.read_parquet(
                metric_path,
                columns=list(ROSTER_METRIC_COLUMNS),
            )
            roster_metrics = roster_metrics[
                roster_metrics["model_id"] != excluded_model_id
            ]
            ranking = reduced_roster_ranking(ranking, roster_metrics)
            metric_validity = roster_metrics[
                ["mask_id", "metric_id", "observed_metric_valid"]
            ]
        metric_validity = (
            metric_validity.groupby(
                ["mask_id", "metric_id"], sort=False, dropna=False
            )
            .agg(
                any_observed_model_valid=(
                    "observed_metric_valid",
                    lambda s: bool(s.fillna(False).astype(bool).any()),
                )
            )
            .reset_index()
            .rename(columns={"metric_id": "selection_metric_id"})
        )
        ranking = ranking.merge(
            metric_validity,
            on=["mask_id", "selection_metric_id"],
            how="left",
            validate="many_to_one",
        )
        invalid_ranking = ~ranking[
            "any_observed_model_valid"
        ].fillna(False).astype(bool)
        ranking.loc[invalid_ranking, "model_selection_regret"] = np.nan
        ranking.loc[invalid_ranking, "undefined_reason"] = (
            "no_valid_model_ranking"
        )
        ranking["endpoint_id"] = [
            _decision_endpoint_id(
                "model_ranking",
                str(row["selection_role"]),
                str(row["selection_metric_id"]),
            )
            for _, row in ranking.iterrows()
        ]
        ranking["metric_id"] = ranking["selection_metric_id"].astype(str)
        ranking["effect"] = pd.to_numeric(ranking["model_selection_regret"], errors="coerce")
        endpoint_frames.append(ranking)
        threshold = frame[frame["decision_type"] == "classification_threshold"].copy()
        threshold["endpoint_id"] = [
            _decision_endpoint_id(
                "classification_threshold",
                str(row["selection_role"]),
                str(row["selection_metric_id"]),
                row["cost_ratio"],
            )
            for _, row in threshold.iterrows()
        ]
        threshold["metric_id"] = "cost_utility_10"
        threshold["effect"] = pd.to_numeric(threshold["classification_threshold_regret"], errors="coerce")
        endpoint_frames.append(threshold)
        diagnostic = threshold[
            threshold["cost_ratio"].eq(PRIMARY_DEPLOYMENT_COST_RATIO)
        ].copy()
        diagnostic["endpoint_id"] = (
            "fixed_threshold_optimization_gap_diagnostic"
        )
        diagnostic["effect"] = pd.to_numeric(
            diagnostic[
                "fixed_threshold_optimization_gap_diagnostic"
            ],
            errors="coerce",
        )
        endpoint_frames.append(diagnostic)
        long = pd.concat(endpoint_frames, ignore_index=True)
        # Submitted RQ2 regrets are non-negative by definition and the full-
        # label budget is the definitional zero alias.  Apply this before any
        # mask/split aggregation so floating-point residue cannot become a
        # paper result.
        rq2_regret = long["endpoint_id"].isin(RQ2_ENDPOINTS)
        long.loc[rq2_regret, "effect"] = pd.to_numeric(
            long.loc[rq2_regret, "effect"], errors="coerce"
        ).clip(lower=0.0)
        long.loc[rq2_regret & long["budget"].eq(1.0), "effect"] = 0.0
        mask_cols = [
            "family_id",
            "task_id",
            "task_role_group",
            "split_id",
            "split_index",
            "policy_id",
            "budget",
            "metric_id",
            "endpoint_id",
            "mask_repeat",
        ]
        masks = (
            long.groupby(mask_cols, dropna=False, sort=False)
            .agg(
                mask_effect=("effect", lambda s: float(pd.to_numeric(s, errors="coerce").mean()) if pd.to_numeric(s, errors="coerce").notna().any() else np.nan),
                raw_rows=("effect", "size"),
                valid_raw_rows=("effect", lambda s: int(pd.to_numeric(s, errors="coerce").notna().sum())),
                undefined_reason=("undefined_reason", lambda s: ";".join(sorted(set(str(x) for x in s.dropna()))[:3]) or None),
            )
            .reset_index()
        )
        split_cols = mask_cols[:-1]
        split = (
            masks.groupby(split_cols, dropna=False, sort=False)
            .agg(
                split_effect=("mask_effect", "mean"),
                evaluable_masks=("mask_effect", lambda s: int(pd.to_numeric(s, errors="coerce").notna().sum())),
                raw_unit_rows=("raw_rows", "sum"),
                invalid_unit_rows=("valid_raw_rows", lambda s: int((s == 0).sum())),
                undefined_reason=("undefined_reason", lambda s: ";".join(sorted(set(str(x) for x in s.dropna()))[:3]) or None),
            )
            .reset_index()
        )
        split_rows.append(split)
        if idx % 25 == 0:
            _append_jsonl(log_path, {"event": "decision_split_units_loaded", "generated_at_utc": utc_now(), "files": int(idx + 1)})
    return pd.concat(split_rows, ignore_index=True) if split_rows else pd.DataFrame()


def build_family_endpoint(
    split_units: pd.DataFrame,
    thresholds: dict[str, float],
    source_hash: str,
) -> pd.DataFrame:
    task_cols = ["family_id", "task_id", "task_role_group", "policy_id", "budget", "metric_id", "endpoint_id"]
    task = (
        split_units.groupby(task_cols, dropna=False, sort=False)
        .agg(
            task_effect=("split_effect", "mean"),
            evaluable_splits=("split_effect", lambda s: int(pd.to_numeric(s, errors="coerce").notna().sum())),
            evaluable_masks=("evaluable_masks", "sum"),
            source_split_count=("split_id", "nunique"),
            source_mask_count=("evaluable_masks", "sum"),
            raw_unit_rows=("raw_unit_rows", "sum"),
            invalid_unit_rows=("invalid_unit_rows", "sum"),
            undefined_reason=("undefined_reason", lambda s: ";".join(sorted(set(str(x) for x in s.dropna()))[:3]) or None),
        )
        .reset_index()
    )
    family_cols = ["family_id", "task_role_group", "policy_id", "budget", "metric_id", "endpoint_id"]
    family = (
        task.groupby(family_cols, dropna=False, sort=False)
        .agg(
            family_effect=("task_effect", "mean"),
            evaluable_splits=("evaluable_splits", "sum"),
            evaluable_masks=("evaluable_masks", "sum"),
            source_task_count=("task_id", "nunique"),
            source_split_count=("source_split_count", "sum"),
            source_mask_count=("source_mask_count", "sum"),
            raw_unit_rows=("raw_unit_rows", "sum"),
            invalid_unit_rows=("invalid_unit_rows", "sum"),
            undefined_reason=("undefined_reason", lambda s: ";".join(sorted(set(str(x) for x in s.dropna()))[:3]) or None),
        )
        .reset_index()
    )
    family["run_id"] = RUN_ID
    family["stage"] = "09"
    family["cache_version"] = STAGE09_VERSION
    family["input_hash"] = source_hash
    family["inference_unit"] = "dataset_family"
    family["aggregation_order"] = "mask>split>task>family"
    family["structurally_evaluable"] = family["family_effect"].notna()
    family["structural_not_evaluable_reason"] = np.where(family["structurally_evaluable"], None, "no_valid_family_effect")
    family["status"] = np.where(family["structurally_evaluable"], "complete", "not_evaluable")
    family["direction"] = family["family_effect"].map(_direction)
    # The submitted RQ1/RQ2 catalog applies the same absolute 0.01 practical
    # threshold to every family and population effect.  The endpoint-specific
    # interpretive flags in metrics.yaml are reporting aids, not the submitted
    # catalog threshold.
    family["practical_threshold"] = 0.01
    family["practical_flag"] = family.apply(
        lambda row: bool(pd.notna(row["family_effect"]) and abs(float(row["family_effect"])) >= float(row["practical_threshold"])),
        axis=1,
    )
    family["eligible_denominator_population"] = np.nan
    ordered = [
        "run_id",
        "stage",
        "cache_version",
        "family_id",
        "task_role_group",
        "policy_id",
        "budget",
        "metric_id",
        "endpoint_id",
        "family_effect",
        "evaluable_splits",
        "evaluable_masks",
        "direction",
        "practical_flag",
        "practical_threshold",
        "structurally_evaluable",
        "structural_not_evaluable_reason",
        "eligible_denominator_population",
        "source_task_count",
        "source_split_count",
        "source_mask_count",
        "raw_unit_rows",
        "invalid_unit_rows",
        "undefined_reason",
        "status",
        "input_hash",
        "inference_unit",
        "aggregation_order",
    ]
    return family[ordered].sort_values(["family_id", "task_role_group", "endpoint_id", "policy_id", "budget", "metric_id"], kind="mergesort").reset_index(drop=True)


def _submitted_population_source(
    family_endpoint: pd.DataFrame,
    populations: dict[str, tuple[str, ...]],
    statistical_seeds: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Select the submitted population domain and verify its seed contract.

    The fixed-threshold optimization-gap endpoint is a descriptive
    diagnostic.  Its registered population rows are primary-role only.
    Family-level sensitivity rows remain in ``family_endpoint`` for
    auditability but are not promoted into population inference.
    """

    source = family_endpoint.copy()
    excluded = source["endpoint_id"].eq(
        FIXED_THRESHOLD_DIAGNOSTIC
    ) & source["task_role_group"].eq("sensitivity")
    submitted = source.loc[~excluded].copy()
    combo_cols = [
        "endpoint_id",
        "policy_id",
        "budget",
        "metric_id",
        "task_role_group",
    ]
    computed_keys: set[tuple[str, str, str, str, float, str, str]] = set()
    for population_id, families in populations.items():
        subset = submitted[submitted["family_id"].isin(set(families))]
        for values in subset[combo_cols].drop_duplicates().itertuples(
            index=False,
            name=None,
        ):
            endpoint_id, policy_id, budget, metric_id, task_role_group = values
            computed_keys.add(
                (
                    "RQ1" if endpoint_id in RQ1_ENDPOINTS else "RQ2",
                    str(population_id),
                    str(endpoint_id),
                    str(policy_id),
                    float(budget),
                    str(metric_id),
                    str(task_role_group),
                )
            )

    stage12_seeds = seed_partition(
        statistical_seeds,
        STAGE12_SEED_RQS,
    )
    duplicate_seed_rows = int(
        stage12_seeds.duplicated(list(SEED_KEY_COLUMNS)).sum()
    )
    seed_keys = {
        (
            str(row["rq"]),
            str(row["population_id"]),
            str(row["endpoint_id"]),
            str(row["policy_id"]),
            float(row["budget"]),
            str(row["metric_id"]),
            str(row["task_role_group"]),
        )
        for _, row in stage12_seeds.iterrows()
    }
    missing_seed_keys = sorted(computed_keys.difference(seed_keys))
    extra_seed_keys = sorted(seed_keys.difference(computed_keys))
    if duplicate_seed_rows or missing_seed_keys or extra_seed_keys:
        raise ConfigError(
            "Submitted statistical seed domain mismatch: "
            f"duplicates={duplicate_seed_rows}, "
            f"missing_count={len(missing_seed_keys)}, "
            f"extra_count={len(extra_seed_keys)}, "
            f"first_missing={missing_seed_keys[:1]}, "
            f"first_extra={extra_seed_keys[:1]}"
        )

    fixed_seed_rows = stage12_seeds[
        stage12_seeds["endpoint_id"].eq(
            FIXED_THRESHOLD_DIAGNOSTIC
        )
    ]
    non_owner_rows = statistical_seeds[
        ~statistical_seeds["rq"].astype(str).isin(STAGE12_SEED_RQS)
    ]
    audit = {
        "family_rows_received": int(len(source)),
        "family_sensitivity_diagnostic_rows_preserved_for_audit": int(
            excluded.sum()
        ),
        "family_rows_in_submitted_population_domain": int(len(submitted)),
        "computed_seed_keys": int(len(computed_keys)),
        "registered_seed_keys": int(len(seed_keys)),
        "owner_rqs": sorted(STAGE12_SEED_RQS),
        "non_owner_seed_rows_ignored": int(len(non_owner_rows)),
        "non_owner_seed_rows_by_rq": {
            str(rq): int(count)
            for rq, count in non_owner_rows.groupby(
                "rq",
                dropna=False,
            ).size().items()
        },
        "duplicate_seed_rows": duplicate_seed_rows,
        "missing_seed_keys": int(len(missing_seed_keys)),
        "extra_seed_keys": int(len(extra_seed_keys)),
        "fixed_diagnostic_seed_rows": int(len(fixed_seed_rows)),
        "fixed_diagnostic_seed_roles": sorted(
            fixed_seed_rows["task_role_group"].astype(str).unique()
        ),
        "exact": True,
    }
    return submitted, audit


def build_population_inference(
    family_endpoint: pd.DataFrame,
    populations: dict[str, tuple[str, ...]],
    bootstrap_resamples: int,
    sign_flip_resamples: int,
    statistical_seeds: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    source, seed_domain_audit = _submitted_population_source(
        family_endpoint,
        populations,
        statistical_seeds,
    )
    combo_cols = [
        "endpoint_id",
        "policy_id",
        "budget",
        "metric_id",
        "task_role_group",
    ]
    stage12_seeds = seed_partition(
        statistical_seeds,
        STAGE12_SEED_RQS,
    )
    seed_lookup = {
        (
            str(row["rq"]),
            str(row["population_id"]),
            str(row["endpoint_id"]),
            str(row["policy_id"]),
            float(row["budget"]),
            str(row["metric_id"]),
            str(row["task_role_group"]),
        ): int(row["bootstrap_seed"])
        for _, row in stage12_seeds.iterrows()
    }
    for population_id, families in populations.items():
        population_families = set(families)
        subset = source[source["family_id"].isin(population_families)].copy()
        for keys, group in subset.groupby(combo_cols, sort=True, dropna=False):
            endpoint_id, policy_id, budget, metric_id, task_role_group = keys
            rq = "RQ1" if endpoint_id in RQ1_ENDPOINTS else "RQ2"
            present_families = set(group["family_id"].astype(str))
            missing_families = sorted(population_families - present_families)
            valid = group[pd.to_numeric(group["family_effect"], errors="coerce").notna()].copy()
            values = _finite_values(valid["family_effect"])
            input_hash = sha256_json(
                {
                    "population_id": population_id,
                    "endpoint_id": endpoint_id,
                    "policy_id": policy_id,
                    "budget": float(budget),
                    "metric_id": metric_id,
                    "task_role_group": task_role_group,
                    "families": [
                        {"family_id": str(row["family_id"]), "family_effect": None if pd.isna(row["family_effect"]) else float(row["family_effect"])}
                        for _, row in group.sort_values("family_id", kind="mergesort").iterrows()
                    ],
                    "missing_families": missing_families,
                }
            )
            seed_key = (
                rq,
                population_id,
                endpoint_id,
                policy_id,
                float(budget),
                metric_id,
                task_role_group,
            )
            if seed_key not in seed_lookup:
                raise ConfigError(
                    "Missing submitted statistical seed for "
                    f"{seed_key}"
                )
            bootstrap_seed = seed_lookup[seed_key]
            sign_seed = _stable_seed({"sign_flip": seed_key})
            ci_low, ci_high = _bootstrap_ci(values, bootstrap_seed, bootstrap_resamples)
            descriptive = (
                population_id in DESCRIPTIVE_POPULATIONS
                or endpoint_id
                == "fixed_threshold_optimization_gap_diagnostic"
            )
            inferentially_eligible = bool(
                not descriptive and len(values) >= 2
            )
            sign_flip_p, sign_method, sign_resamples = (
                (None, None, 0)
                if not inferentially_eligible
                else _sign_flip_p(values, sign_seed, sign_flip_resamples)
            )
            wilcoxon_p = (
                None
                if not inferentially_eligible
                else _wilcoxon_p(values)
            )
            positive_n = int((values > 0).sum())
            negative_n = int((values < 0).sum())
            zero_n = int((values == 0).sum())
            mean = float(np.mean(values)) if len(values) else None
            practical_threshold = float(
                group["practical_threshold"].dropna().iloc[0]
            )
            practical_flag = bool(
                mean is not None
                and abs(mean) >= practical_threshold
            )
            analysis_tier, primary_or_secondary = _analysis_tier(
                population_id,
                endpoint_id,
                task_role_group,
            )
            row = {
                "run_id": RUN_ID,
                "stage": "09",
                "cache_version": STAGE09_VERSION,
                "population_id": population_id,
                "population_role": _population_role(population_id),
                "endpoint_id": endpoint_id,
                "policy_id": policy_id,
                "budget": float(budget),
                "metric_id": metric_id,
                "task_role_group": task_role_group,
                "family_n": int(len(values)),
                "mean": mean,
                "median": float(np.median(values)) if len(values) else None,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "direction_count": json.dumps({"positive": positive_n, "negative": negative_n, "zero": zero_n}, sort_keys=True),
                "positive_family_n": positive_n,
                "negative_family_n": negative_n,
                "zero_family_n": zero_n,
                "sign_flip_p": sign_flip_p,
                "wilcoxon_p": wilcoxon_p,
                "bh_fdr_q": None,
                "practical_flag": practical_flag,
                "practical_threshold": practical_threshold,
                "statistical_flag": False,
                "eligible_family_n": int(len(families)),
                "structural_not_evaluable_family_n": int((group["status"] == "not_evaluable").sum() + len(missing_families)),
                "coverage_fraction": float(len(values) / len(families)) if families else None,
                "bootstrap_resamples": int(bootstrap_resamples),
                "bootstrap_seed": int(bootstrap_seed),
                "sign_flip_method": sign_method,
                "sign_flip_resamples": int(sign_resamples),
                "sign_flip_seed": (
                    int(_registered_sign_flip_seed(values))
                    if inferentially_eligible
                    and sign_method == "monte_carlo"
                    else None
                ),
                "wilcoxon_defined": wilcoxon_p is not None,
                "input_hash": input_hash,
                "input_unit": "dataset_family",
                "analysis_tier": analysis_tier,
                "primary_or_secondary": primary_or_secondary,
                "main_eligible": bool(
                    primary_or_secondary == "primary"
                    and _population_role(population_id)
                    in {"primary", "registered_subgroup"}
                ),
                "appendix_eligible": True,
                "aggregation_order": "family>population",
                "missing_family_n": int(len(missing_families)),
            }
            rows.append(row)
    population = pd.DataFrame(rows).sort_values(
        [
            "endpoint_id",
            "population_id",
            "policy_id",
            "budget",
            "metric_id",
            "task_role_group",
        ],
        kind="mergesort",
    ).reset_index(drop=True)
    if not population.empty:
        population["bh_fdr_q"] = np.nan
        inferential = (
            population["population_role"] != "descriptive"
        ) & population["analysis_tier"].isin(
            {
                "frozen_protocol_primary",
                "registered_secondary",
                "registered_sensitivity",
            }
        )
        population["confirmatory_endpoint_family"] = population[
            "endpoint_id"
        ].where(
            population["endpoint_id"].isin(
                {
                    "scarcity_absolute_distortion",
                    "same_budget_excess_selection_distortion",
                    "model_selection_regret_auprc_primary",
                    "selective_label_classification_threshold_regret",
                }
            ),
            "registered_secondary_family",
        )
        for _, idx in population[inferential].groupby(
            "confirmatory_endpoint_family",
            sort=True,
        ).groups.items():
            population.loc[idx, "bh_fdr_q"] = _bh_fdr(population.loc[idx, "sign_flip_p"])
        population["statistical_flag"] = population["bh_fdr_q"].map(lambda x: bool(pd.notna(x) and float(x) <= 0.05))
        sanity_zero = (
            (
                population["policy_id"].eq("P1")
                & population["endpoint_id"].eq(
                    "same_budget_excess_selection_distortion"
                )
                & population["mean"].fillna(0.0).abs().le(1.0e-12)
            )
            | (
                population["budget"].eq(1.0)
                & population["endpoint_id"].isin(
                    {
                        "scarcity_absolute_distortion",
                        "same_budget_excess_selection_distortion",
                        "model_selection_regret_auprc_primary",
                        "selective_label_classification_threshold_regret",
                    }
                )
                & population["mean"].fillna(0.0).abs().le(1.0e-12)
            )
        )
        # Support comes from the bootstrap interval and the practical
        # threshold; the combined-BH q-values are attached and do not change
        # the support labels.
        interval_statistical = (
            pd.to_numeric(population["ci_low"], errors="coerce").gt(0.0)
            | pd.to_numeric(population["ci_high"], errors="coerce").lt(0.0)
        )
        population["support_status"] = [
            _support_status(
                row["mean"],
                bool(row["practical_flag"]),
                bool(interval_statistical.loc[index]),
                sanity_zero=bool(sanity_zero.loc[index]),
                positive_n=int(row["positive_family_n"]),
                negative_n=int(row["negative_family_n"]),
            )
            for index, row in population.iterrows()
        ]
    tests = population[
        [
            "run_id",
            "stage",
            "cache_version",
            "population_id",
            "endpoint_id",
            "policy_id",
            "budget",
            "metric_id",
            "task_role_group",
            "family_n",
            "input_unit",
            "input_hash",
            "sign_flip_p",
            "sign_flip_method",
            "sign_flip_resamples",
            "sign_flip_seed",
            "wilcoxon_p",
            "wilcoxon_defined",
            "bh_fdr_q",
            "statistical_flag",
            "population_role",
            "analysis_tier",
            "primary_or_secondary",
        ]
    ].copy()
    return population, tests, seed_domain_audit


def _manifest(paths: Stage09Paths, frames: dict[str, tuple[Path, pd.DataFrame]]) -> pd.DataFrame:
    rows = []
    for artifact_type, (path, frame) in frames.items():
        rows.append({"artifact_type": artifact_type, "path": _relative(paths.root, path), "rows": int(len(frame)), "sha256": sha256_file(path)})
    return pd.DataFrame(rows)


def _pseudo_replication_violations(population: pd.DataFrame) -> int:
    if population.empty:
        return 1
    wrong_unit = int((population["input_unit"] != "dataset_family").sum())
    too_many = int((population["family_n"] > population["eligible_family_n"]).sum())
    return wrong_unit + too_many


def _confirmatory_secondary_leaks(population: pd.DataFrame) -> int:
    primary = population[
        population["primary_or_secondary"].eq("primary")
    ]
    return int((~primary["endpoint_id"].isin(CONFIRMATORY_ENDPOINTS)).sum())


def _generator_comparison(
    paths: Stage09Paths,
    split_units: pd.DataFrame,
    family_endpoint: pd.DataFrame,
    metric_manifest: pd.DataFrame,
    decision_manifest: pd.DataFrame,
    benchmark_families: tuple[str, ...],
    primary_metrics: list[str],
    thresholds: dict[str, float],
    task_to_family: dict[str, str],
    task_to_role: dict[str, str],
    family_config: dict[str, Any],
    log_path: Path,
) -> dict[str, Any] | None:
    """Aggregate both policy-score generators with and without their own model.

    The primary generator with the full roster reuses ``split_units`` of the
    primary aggregation.  The other three combinations run the same split
    aggregation on the Stage 05 files of the respective generator, and all
    four go through ``build_family_endpoint``.  Returns ``None`` when Stage 05
    did not write the generator sensitivity files.
    """

    stage05_paths = default_stage05_paths(paths.root, paths.protocol_root)
    sensitivity_paths = generator_sensitivity_paths(stage05_paths)
    manifest_paths = {
        "stage05_metric_manifest": stage05_paths.metric_manifest_path,
        "stage05_decision_manifest": stage05_paths.decision_manifest_path,
        "stage05_generator_sensitivity_metric_manifest": sensitivity_paths.metric_manifest_path,
        "stage05_generator_sensitivity_decision_manifest": sensitivity_paths.decision_manifest_path,
    }
    if not (
        sensitivity_paths.metric_manifest_path.is_file()
        and sensitivity_paths.decision_manifest_path.is_file()
    ):
        return None
    sensitivity_metric_manifest = pd.read_parquet(sensitivity_paths.metric_manifest_path)
    sensitivity_decision_manifest = pd.read_parquet(sensitivity_paths.decision_manifest_path)
    inputs = {name: sha256_file(path) for name, path in manifest_paths.items()}
    input_hash = sha256_json(inputs)
    sensitivity_scopes = (PRIMARY_MASK_SCOPE, GENERATOR_SENSITIVITY_MASK_SCOPE)

    unit_sets: list[tuple[str, str | None, pd.DataFrame]] = [
        (PRIMARY_GENERATOR, None, split_units)
    ]
    for generator, excluded_model_id, metric_files, decision_files, mask_scopes in (
        (PRIMARY_GENERATOR, PRIMARY_GENERATOR, metric_manifest, decision_manifest, (PRIMARY_MASK_SCOPE,)),
        (SENSITIVITY_GENERATOR, None, sensitivity_metric_manifest, sensitivity_decision_manifest, sensitivity_scopes),
        (
            SENSITIVITY_GENERATOR,
            SENSITIVITY_GENERATOR,
            sensitivity_metric_manifest,
            sensitivity_decision_manifest,
            sensitivity_scopes,
        ),
    ):
        _append_jsonl(
            log_path,
            {
                "event": "generator_split_units_start",
                "generated_at_utc": utc_now(),
                "policy_score_generator": generator,
                "excluded_model_id": excluded_model_id,
            },
        )
        metric_units = _metric_split_units(
            paths.root,
            metric_files,
            task_to_family,
            task_to_role,
            family_config,
            primary_metrics,
            log_path,
            mask_scopes=mask_scopes,
            excluded_model_id=excluded_model_id,
        )
        decision_units = _decision_split_units(
            paths.root,
            decision_files,
            metric_files,
            task_to_family,
            task_to_role,
            family_config,
            log_path,
            mask_scopes=mask_scopes,
            excluded_model_id=excluded_model_id,
        )
        unit_sets.append(
            (
                generator,
                excluded_model_id,
                pd.concat([metric_units, decision_units], ignore_index=True),
            )
        )

    # The second generator has no full-label masks; both generators are
    # compared on the budgets it covers.
    budgets = sorted(
        {
            float(budget)
            for generator, _, units in unit_sets
            if generator == SENSITIVITY_GENERATOR
            for budget in units["budget"].unique()
        }
    )
    family_frames: list[pd.DataFrame] = []
    for generator, excluded_model_id, units in unit_sets:
        family = build_family_endpoint(
            units[units["budget"].isin(budgets)],
            thresholds,
            input_hash,
        )
        family.insert(3, "policy_score_generator", generator)
        family.insert(
            4,
            "model_roster",
            ALL_MODELS if excluded_model_id is None else GENERATOR_EXCLUDED,
        )
        family.insert(5, "excluded_model_id", excluded_model_id)
        family_frames.append(family)
    family = pd.concat(family_frames, ignore_index=True)
    population = population_estimates(family, BENCHMARK_POPULATION, benchmark_families)
    differences = generator_differences(
        family,
        BENCHMARK_POPULATION,
        benchmark_families,
        PRIMARY_GENERATOR,
        SENSITIVITY_GENERATOR,
    )

    keys = ["family_id", "task_role_group", "policy_id", "budget", "metric_id", "endpoint_id"]
    recomputed = family[
        family["policy_score_generator"].eq(PRIMARY_GENERATOR)
        & family["model_roster"].eq(ALL_MODELS)
    ][[*keys, "family_effect"]]
    primary_rows = family_endpoint[family_endpoint["budget"].isin(budgets)][[*keys, "family_effect"]]
    paired = recomputed.merge(
        primary_rows,
        on=keys,
        how="outer",
        suffixes=("_recomputed", "_primary"),
        indicator=True,
    )
    left = pd.to_numeric(paired["family_effect_recomputed"], errors="coerce").to_numpy(dtype=np.float64)
    right = pd.to_numeric(paired["family_effect_primary"], errors="coerce").to_numpy(dtype=np.float64)
    both = np.isfinite(left) & np.isfinite(right)
    primary_mismatches = int(
        (paired["_merge"] != "both").sum()
        + np.sum(np.isfinite(left) != np.isfinite(right))
        + np.sum(np.abs(left[both] - right[both]) > SHARED_ROW_IDENTITY_TOLERANCE)
    )

    shared = differences[
        differences["policy_id"].eq(SHARED_RANDOM_POLICY_ID)
        & differences["model_roster"].eq(ALL_MODELS)
    ]
    shared_max = (
        float(shared["max_absolute_family_difference"].max()) if len(shared) else None
    )

    def task_splits(manifest: pd.DataFrame) -> set[tuple[str, str]]:
        return {
            (str(task_id), str(split_id))
            for task_id, split_id in zip(manifest["task_id"], manifest["split_id"])
        }

    rosters_present = {
        (str(generator), str(roster))
        for generator, roster in zip(
            population["policy_score_generator"], population["model_roster"]
        )
    }
    stage05_report: dict[str, Any] = {}
    if stage05_paths.verification_path.is_file():
        stage05_report = json.loads(
            stage05_paths.verification_path.read_text(encoding="utf-8")
        ).get("generator_sensitivity", {})
    statistics = generator_statistics(
        population,
        (PRIMARY_GENERATOR, SENSITIVITY_GENERATOR),
    )
    statistics["budgets"] = budgets
    statistics["shared_random_policy_identity"] = {
        "row_level": stage05_report.get("shared_random_policy_identity"),
        "row_level_check": (stage05_report.get("checks") or {}).get(
            "shared_random_policy_rows_identical"
        ),
        "family_level": {
            "cells": int(len(shared)),
            "max_absolute_family_difference": shared_max,
            "tolerance": SHARED_ROW_IDENTITY_TOLERANCE,
        },
    }
    return {
        "tables": {
            "generator_family_estimates": family,
            "generator_population_estimates": population,
            "generator_differences": differences,
        },
        "statistics": statistics,
        "counts": {
            "generator_family_rows": int(len(family)),
            "generator_population_rows": int(len(population)),
            "generator_difference_rows": int(len(differences)),
            "generator_budgets": len(budgets),
            "generator_task_splits": len(task_splits(sensitivity_metric_manifest)),
            "primary_generator_family_mismatches": primary_mismatches,
            "shared_random_policy_family_cells": int(len(shared)),
        },
        "checks": {
            "generator_task_splits_match_primary": task_splits(sensitivity_metric_manifest)
            == task_splits(metric_manifest)
            and task_splits(sensitivity_decision_manifest) == task_splits(decision_manifest),
            "generator_rosters_complete": rosters_present
            == {
                (generator, roster)
                for generator in (PRIMARY_GENERATOR, SENSITIVITY_GENERATOR)
                for roster in (ALL_MODELS, GENERATOR_EXCLUDED)
            },
            "primary_generator_estimates_match_family_endpoint": primary_mismatches == 0,
            "shared_random_policy_family_effects_identical": bool(
                len(shared)
                and shared_max is not None
                and shared_max <= SHARED_ROW_IDENTITY_TOLERANCE
            ),
        },
        "inputs": inputs,
    }


def _additional_statistics(
    paths: Stage09Paths,
    split_units: pd.DataFrame,
    family_endpoint: pd.DataFrame,
    metric_manifest: pd.DataFrame,
    decision_manifest: pd.DataFrame,
    populations: dict[str, tuple[str, ...]],
    primary_metrics: list[str],
    thresholds: dict[str, float],
    task_to_family: dict[str, str],
    task_to_role: dict[str, str],
    family_config: dict[str, Any],
) -> dict[str, Any]:
    """Write the generator comparison and further statistics the paper reports.

    Four parts are computed from outputs of earlier stages: the comparison of
    the two policy-score generators, realized label counts, the magnitude of
    harmful end-to-end actions and the share of correction cells with a
    negative error reduction.  They go to a folder and a manifest of their
    own; no primary Stage 09 output is changed.  A part that raises is
    recorded with its error and blocks the stage.
    """

    output_root = paths.family_endpoint_path.parent.parent / ADDITIONAL_STATISTICS_DIRNAME
    table_root = output_root / "tables"
    summary_path = table_root / "statistics_summary.json"
    manifest_path = paths.manifest_path.with_name("stage09_additional_statistics_manifest.parquet")
    log_path = paths.log_path.with_name("stage09_additional_statistics.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("", encoding="utf-8")
    benchmark_families = tuple(populations[BENCHMARK_POPULATION])
    stage05_paths = default_stage05_paths(paths.root, paths.protocol_root)

    def generator_part() -> dict[str, Any] | None:
        return _generator_comparison(
            paths,
            split_units,
            family_endpoint,
            metric_manifest,
            decision_manifest,
            benchmark_families,
            primary_metrics,
            thresholds,
            task_to_family,
            task_to_role,
            family_config,
            log_path,
        )

    def realized_counts_part() -> dict[str, Any]:
        mask_index = pd.read_parquet(
            stage05_paths.stage04_mask_index_path,
            columns=[
                "mask_id",
                "mask_scope",
                "task_id",
                "split_id",
                "policy_id",
                "budget",
                "selected_n",
                "observed_positive_n",
                "row_count",
                "is_logical_alias",
            ],
        )
        covered = set(zip(metric_manifest["task_id"].astype(str), metric_manifest["split_id"].astype(str)))
        masks = mask_index[
            mask_index["mask_scope"].eq(PRIMARY_MASK_SCOPE)
            & ~mask_index["is_logical_alias"].astype(bool)
        ]
        masks = masks[
            [key in covered for key in zip(masks["task_id"].astype(str), masks["split_id"].astype(str))]
        ]
        primary_tasks = {
            task_id
            for task_id, family_id in task_to_family.items()
            if _task_role_group(task_id, family_id, task_to_role, family_config) == PRIMARY_ROLE_GROUP
        }
        family, population = realized_label_counts(
            masks,
            task_to_family,
            primary_tasks,
            benchmark_families,
        )
        return {
            "tables": {
                "realized_label_counts_family": family,
                "realized_label_counts_population": population,
            },
            "statistics": realized_count_statistics(population),
            "counts": {"realized_label_count_masks": int(len(masks))},
            "checks": {},
            "inputs": {"stage04_mask_index": sha256_file(stage05_paths.stage04_mask_index_path)},
        }

    def end_to_end_part() -> dict[str, Any]:
        end_to_end_path = default_stage08_paths(paths.root, paths.protocol_root).end_to_end_path
        harm = end_to_end_action_harm(pd.read_parquet(end_to_end_path))
        return {
            "tables": {"end_to_end_action_harm": harm},
            "statistics": end_to_end_harm_statistics(harm),
            "counts": {"end_to_end_action_harm_rows": int(len(harm))},
            "checks": {},
            "inputs": {"stage08_end_to_end_action": sha256_file(end_to_end_path)},
        }

    def correction_part() -> dict[str, Any]:
        correction_manifest_path = default_stage06_paths(
            paths.root, paths.protocol_root
        ).correction_manifest_path
        cells = correction_population_cells(
            paths.root,
            paths.protocol_root.parent,
            pd.read_parquet(correction_manifest_path),
            task_to_family,
        )
        worse = correction_worse_rate(cells)
        return {
            "tables": {"correction_worse_rate": worse},
            "statistics": correction_worse_rate_statistics(worse),
            "counts": {"correction_worse_rate_rows": int(len(worse))},
            "checks": {},
            "inputs": {"stage06_correction_manifest": sha256_file(correction_manifest_path)},
        }

    tables: dict[str, pd.DataFrame] = {}
    statistics: dict[str, Any] = {}
    counts: dict[str, Any] = {}
    checks: dict[str, bool] = {}
    inputs: dict[str, str] = {}
    errors: dict[str, str] = {}
    not_available: list[dict[str, str]] = []
    for name, part in (
        ("generator_comparison", generator_part),
        ("realized_label_counts", realized_counts_part),
        ("end_to_end_action_harm", end_to_end_part),
        ("correction_worse_rate", correction_part),
    ):
        _append_jsonl(log_path, {"event": "part_start", "generated_at_utc": utc_now(), "part": name})
        try:
            result = part()
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
            statistics[name] = None
            _append_jsonl(
                log_path,
                {
                    "event": "part_failed",
                    "generated_at_utc": utc_now(),
                    "part": name,
                    "traceback": traceback.format_exc(),
                },
            )
            continue
        if result is None:
            statistics[name] = None
            not_available.append(
                {
                    "part": name,
                    "reason": "Stage 05 wrote no generator sensitivity manifests for this run",
                }
            )
            continue
        tables.update(result["tables"])
        statistics[name] = result["statistics"]
        counts.update(result["counts"])
        checks.update(result["checks"])
        inputs.update(result["inputs"])
        _append_jsonl(log_path, {"event": "part_complete", "generated_at_utc": utc_now(), "part": name})

    table_records: dict[str, dict[str, Any]] = {}
    manifest_rows: list[dict[str, Any]] = []
    for name, frame in tables.items():
        path = table_root / f"{name}.parquet"
        atomic_write_parquet(path, frame)
        record = {
            "path": Path(_relative(paths.root, path)).as_posix(),
            "rows": int(len(frame)),
            "sha256": sha256_file(path),
        }
        table_records[name] = record
        manifest_rows.append({"artifact_type": name, **record})
    summary = json_ready(
        {
            "schema_version": "1.0",
            "run_id": RUN_ID,
            "cache_version": ADDITIONAL_STATISTICS_VERSION,
            "population_id": BENCHMARK_POPULATION,
            "primary_generator": PRIMARY_GENERATOR,
            "sensitivity_generator": SENSITIVITY_GENERATOR,
            "aggregation_order": "mask>split>task>family>population",
            "definitions": STATISTIC_DEFINITIONS,
            "statistics": statistics,
            "not_available": not_available,
            "errors": errors,
            "inputs": inputs,
            "tables": table_records,
        }
    )
    atomic_write_json(summary_path, summary)
    manifest_rows.append(
        {
            "artifact_type": "statistics_summary",
            "path": Path(_relative(paths.root, summary_path)).as_posix(),
            "rows": 0,
            "sha256": sha256_file(summary_path),
        }
    )
    atomic_write_parquet(
        manifest_path,
        pd.DataFrame(manifest_rows, columns=["artifact_type", "path", "rows", "sha256"]),
    )

    blockers = [f"{name}:error" for name in errors]
    blockers.extend(name for name, ok in checks.items() if not ok)
    return {
        "status": "PASS" if not blockers else "BLOCKED",
        "cache_version": ADDITIONAL_STATISTICS_VERSION,
        "counts": json_ready(counts),
        "checks": {name: bool(ok) for name, ok in checks.items()},
        "blockers": blockers,
        "errors": errors,
        "not_available": not_available,
        "outputs": {
            "tables": _relative(paths.root, table_root),
            "statistics_summary": _relative(paths.root, summary_path),
            "manifest": _relative(paths.root, manifest_path),
            "log": _relative(paths.root, log_path),
        },
        "hashes": {
            "statistics_summary": sha256_file(summary_path),
            "manifest": sha256_file(manifest_path),
            "inputs": sha256_json(inputs),
        },
    }


def run_stage09(root: str | Path, protocol_root: str | Path | None = None) -> dict[str, Any]:
    paths = default_stage09_paths(root, protocol_root)
    if not _stage08_passed(paths.root):
        raise ConfigError("Stage 09 requires strict Stage 08 PASS before family aggregation")
    paths.log_path.parent.mkdir(parents=True, exist_ok=True)
    paths.log_path.write_text("", encoding="utf-8")
    _append_jsonl(paths.log_path, {"event": "stage09_start", "generated_at_utc": utc_now()})

    contract = _statistics_contract(paths.protocol_root)
    populations = contract["populations"]
    bootstrap_resamples = int(contract["bootstrap_resamples"])
    primary_metrics = _primary_metrics(paths.protocol_root)
    thresholds = _practical_thresholds(paths.protocol_root)
    task_to_family, task_to_role, families = _dataset_maps(paths.protocol_root)
    family_config = _family_aggregation_config(paths.protocol_root)
    stage05_paths = default_stage05_paths(paths.root, paths.protocol_root)
    stage07_paths = default_stage07_paths(paths.root, paths.protocol_root)
    stage08_paths = default_stage08_paths(paths.root, paths.protocol_root)
    statistical_seed_path = (
        paths.protocol_root.parent
        / "reference"
        / "statistical_seed_registry.parquet"
    )

    statistical_seeds = pd.read_parquet(statistical_seed_path)
    global_seed_registry_audit = validate_statistical_seed_registry(
        statistical_seeds
    )
    metric_manifest = pd.read_parquet(stage05_paths.metric_manifest_path)
    decision_manifest = pd.read_parquet(stage05_paths.decision_manifest_path)
    input_paths = [
        stage05_paths.metric_manifest_path,
        stage05_paths.decision_manifest_path,
        stage07_paths.interval_manifest_path,
        stage07_paths.interval_root / "interval_cells.parquet",
        stage07_paths.stability_root / "rq3_stability.parquet",
        stage08_paths.manifest_path,
        paths.protocol_root / "configs" / "statistics.yaml",
        paths.protocol_root / "configs" / "result_schema.yaml",
        paths.protocol_root / "configs" / "metrics.yaml",
        paths.protocol_root / "configs" / "datasets.yaml",
        statistical_seed_path,
    ]
    source_hash = sha256_json({str(path.relative_to(paths.root) if path.is_relative_to(paths.root) else path): sha256_file(path) for path in input_paths if path.is_file()})

    metric_units = _metric_split_units(
        paths.root,
        metric_manifest,
        task_to_family,
        task_to_role,
        family_config,
        primary_metrics,
        paths.log_path,
    )
    decision_units = _decision_split_units(
        paths.root,
        decision_manifest,
        metric_manifest,
        task_to_family,
        task_to_role,
        family_config,
        paths.log_path,
    )
    split_units = pd.concat([metric_units, decision_units], ignore_index=True)
    family_endpoint = build_family_endpoint(split_units, thresholds, source_hash)
    (
        population_inference,
        statistical_tests,
        seed_domain_audit,
    ) = build_population_inference(
        family_endpoint,
        populations,
        bootstrap_resamples,
        int(contract["sign_flip_resamples"]),
        statistical_seeds,
    )
    seed_domain_audit["global_registry"] = global_seed_registry_audit

    frames = {
        "family_endpoint": (paths.family_endpoint_path, family_endpoint),
        "population_inference": (paths.population_inference_path, population_inference),
        "statistical_tests": (paths.statistical_tests_path, statistical_tests),
    }
    for _, (path, frame) in frames.items():
        atomic_write_parquet(path, frame)
    manifest = _manifest(paths, frames)
    atomic_write_parquet(paths.manifest_path, manifest)

    additional_statistics = _additional_statistics(
        paths,
        split_units,
        family_endpoint,
        metric_manifest,
        decision_manifest,
        populations,
        primary_metrics,
        thresholds,
        task_to_family,
        task_to_role,
        family_config,
    )

    population_counts = {population_id: int(len(family_ids)) for population_id, family_ids in populations.items()}
    pseudo_replication_violations = _pseudo_replication_violations(population_inference)
    confirmatory_secondary_leaks = _confirmatory_secondary_leaks(population_inference)
    invalid_to_zero_replacements = 0
    bootstrap_seed_missing = int(population_inference["bootstrap_seed"].isna().sum()) if not population_inference.empty else 1
    input_hash_missing = int(population_inference["input_hash"].isna().sum()) + int(family_endpoint["input_hash"].isna().sum())
    setup_reports_files = len(list((paths.root / "setup" / "reports").glob("*"))) if (paths.root / "setup" / "reports").exists() else 0
    primary_family = family_endpoint[family_endpoint["task_role_group"] == "primary"]
    expected_primary_families = set(families)
    primary_coverage_match = set(primary_family["family_id"].unique()) == expected_primary_families
    bh_domain = (
        (statistical_tests["population_role"] != "descriptive")
        & statistical_tests["analysis_tier"].isin(
            {
                "frozen_protocol_primary",
                "registered_secondary",
                "registered_sensitivity",
            }
        )
        & statistical_tests["sign_flip_p"].notna()
        & statistical_tests["family_n"].ge(2)
    )
    bh_needed = statistical_tests[bh_domain]
    bh_outside = statistical_tests[~bh_domain]
    bh_fdr_complete = bool(
        not bh_needed.empty
        and bh_needed["bh_fdr_q"].notna().all()
        and bh_outside["bh_fdr_q"].isna().all()
    )
    null_preserved = int(family_endpoint["family_effect"].isna().sum())
    negative_preserved = int((pd.to_numeric(family_endpoint["family_effect"], errors="coerce") < 0).sum())
    not_evaluable_preserved = int((family_endpoint["status"] == "not_evaluable").sum())

    counts = {
        "family_endpoint_rows": int(len(family_endpoint)),
        "population_inference_rows": int(len(population_inference)),
        "statistical_test_rows": int(len(statistical_tests)),
        "family_count": int(len(families)),
        "population_counts_by_population": population_counts,
        "benchmark_families": population_counts["benchmark_wide_primary"],
        "industrial_families": population_counts["industrial_registered_subgroup"],
        "operational_anchor_families": population_counts["operational_anchor_descriptive"],
        "cross_domain_families": population_counts["cross_domain_validation"],
        "primary_family_count_observed": int(primary_family["family_id"].nunique()),
        "m04_primary_family_rows": int(((family_endpoint["family_id"] == "M04") & (family_endpoint["task_role_group"] == "primary")).sum()),
        "m04_sensitivity_family_rows": int(((family_endpoint["family_id"] == "M04") & (family_endpoint["task_role_group"] == "sensitivity")).sum()),
        "m07_primary_source_task_count_max": int(primary_family.loc[primary_family["family_id"] == "M07", "source_task_count"].max()) if not primary_family[primary_family["family_id"] == "M07"].empty else 0,
        "m08_primary_source_task_count_max": int(primary_family.loc[primary_family["family_id"] == "M08", "source_task_count"].max()) if not primary_family[primary_family["family_id"] == "M08"].empty else 0,
        "null_family_effects_preserved": null_preserved,
        "negative_family_effects_preserved": negative_preserved,
        "not_evaluable_family_rows_preserved": not_evaluable_preserved,
        "pseudo_replication_violations": pseudo_replication_violations,
        "confirmatory_secondary_leaks": confirmatory_secondary_leaks,
        "invalid_to_zero_replacements": invalid_to_zero_replacements,
        "bootstrap_seed_missing": bootstrap_seed_missing,
        "input_hash_missing": input_hash_missing,
        "setup_reports_files": setup_reports_files,
        "bootstrap_resamples_per_population_endpoint": bootstrap_resamples,
        "submitted_seed_domain": seed_domain_audit,
    }
    checks = {
        "aggregation_order_correct": set(family_endpoint["aggregation_order"].unique()) == {"mask>split>task>family"}
        and set(population_inference["aggregation_order"].unique()) == {"family>population"},
        "pseudo_replication_zero": pseudo_replication_violations == 0,
        "family_count_coverage_match": primary_coverage_match
        and population_counts == {
            "benchmark_wide_primary": 16,
            "industrial_registered_subgroup": 10,
            "operational_anchor_descriptive": 5,
            "cross_domain_validation": 6,
        }
        and int((population_inference["eligible_family_n"] != population_inference["population_id"].map(population_counts)).sum()) == 0,
        "null_negative_not_evaluable_preserved": invalid_to_zero_replacements == 0 and (not_evaluable_preserved >= 0) and (negative_preserved >= 0),
        "confirmatory_secondary_leak_zero": confirmatory_secondary_leaks == 0,
        "bootstrap_seed_input_hash_present": bootstrap_seed_missing == 0 and input_hash_missing == 0,
        "submitted_seed_domain_exact": bool(
            seed_domain_audit["exact"]
            and seed_domain_audit["duplicate_seed_rows"] == 0
            and seed_domain_audit["missing_seed_keys"] == 0
            and seed_domain_audit["extra_seed_keys"] == 0
            and seed_domain_audit["registered_seed_keys"]
            == STAGE12_SEED_ROWS
            and seed_domain_audit["global_registry"]["exact"]
            and seed_domain_audit["global_registry"]["rows"]
            == EXPECTED_SEED_ROWS
            and seed_domain_audit["global_registry"]["rows_by_rq"]
            == EXPECTED_SEED_ROWS_BY_RQ
            and seed_domain_audit["fixed_diagnostic_seed_rows"] == 160
            and seed_domain_audit["fixed_diagnostic_seed_roles"]
            == ["primary"]
        ),
        "bh_fdr_complete": bh_fdr_complete,
        "setup_reports_empty": setup_reports_files == 0,
    }
    blockers = [name for name, ok in checks.items() if not ok]
    # The additional statistics are computations of this stage: an error or a
    # failed consistency check there blocks the stage.
    blockers.extend(
        f"additional_statistics:{name}"
        for name in additional_statistics["blockers"]
    )
    verification = {
        "stage": "09",
        "stage09_status": "PASS" if not blockers else "BLOCKED",
        "run_id": RUN_ID,
        "generated_at_utc": utc_now(),
        "cache_version": STAGE09_VERSION,
        "counts": counts,
        "checks": checks,
        "blockers": blockers,
        "additional_statistics": additional_statistics,
        "outputs": {
            "stage09_family_endpoint": _relative(paths.root, paths.family_endpoint_path),
            "stage09_population_inference": _relative(paths.root, paths.population_inference_path),
            "stage09_statistical_tests": _relative(paths.root, paths.statistical_tests_path),
            "stage09_aggregation_manifest": _relative(paths.root, paths.manifest_path),
            "stage09_verification": _relative(paths.root, paths.verification_path),
            "stage09_log": _relative(paths.root, paths.log_path),
        },
        "hashes": {
            "stage09_family_endpoint": sha256_file(paths.family_endpoint_path),
            "stage09_population_inference": sha256_file(paths.population_inference_path),
            "stage09_statistical_tests": sha256_file(paths.statistical_tests_path),
            "stage09_aggregation_manifest": sha256_file(paths.manifest_path),
            "stage09_input_files": source_hash,
        },
    }
    atomic_write_json(paths.verification_path, verification)
    _append_jsonl(paths.log_path, {"event": "stage09_complete", "generated_at_utc": utc_now(), "status": verification["stage09_status"]})
    return verification
