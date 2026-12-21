"""Submitted-paper result projection and semantic reproduction gate.

The computation stages deliberately use analysis-friendly Parquet schemas.
This module projects those outputs into the compact schemas released with the
submitted paper, assigns the registered result identifiers by semantic key,
and compares every released field.  The reference archive supplies identifiers
and expected values; it is never used as a numerical input to a reproduced
effect, interval, test, status, or decision.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
import io
import json
import math
import zipfile

import numpy as np
import pandas as pd

from .config import ConfigError, load_yaml
from .hashing import sha256_file
from .io import atomic_write_json, atomic_write_parquet
from .statistical_seeds import (
    SEED_KEY_COLUMNS,
    STAGE14_SEED_RQS,
    seed_partition,
    validate_statistical_seed_registry,
)
from .stage09 import (
    _bh_fdr,
    _bootstrap_ci,
    _sign_flip_p,
    _stable_seed,
    _wilcoxon_p,
)
from .stage_layout import derived_stage_root
from .submitted_value_checks import (
    record_only,
    record_paper_results,
    record_row_coverage,
    temporary_result_id,
)

# Row-coverage differences met while result identifiers are attached.
# Filled only in record-only mode; verify_paper_results() writes them out.
_ROW_COVERAGE_DIFFERENCES: list[dict[str, Any]] = []


PAPER_RESULT_VERSION = "submitted-paper-result-projection-v1"
REFERENCE_FILES = (
    "03_rq1_distortion_results.csv",
    "04_rq2_decision_results.csv",
    "05_rq3_stability_results.csv",
    "06_rq4_results.csv",
    "08_end_to_end_results.csv",
)
PAPER_RESULT_ROWS = {
    "03_rq1_distortion_results.csv": 7_666,
    "04_rq2_decision_results.csv": 5_920,
    "05_rq3_stability_results.csv": 4_080,
    "06_rq4_results.csv": 4_000,
    "08_end_to_end_results.csv": 12_001,
}
RQ1_ENDPOINTS = frozenset(
    {
        "scarcity_absolute_distortion",
        "same_budget_excess_selection_distortion",
    }
)
RQ2_ENDPOINTS = frozenset(
    {
        "model_selection_regret_auprc_primary",
        "model_selection_regret_cost_utility_sensitivity",
        "selective_label_classification_threshold_regret",
        "selective_label_classification_threshold_regret_cost_ratio_1_sensitivity",
        "selective_label_classification_threshold_regret_cost_ratio_5_sensitivity",
        "selective_label_classification_threshold_regret_cost_ratio_20_sensitivity",
        "fixed_threshold_optimization_gap_diagnostic",
    }
)
RQ2_FULL_LABEL_COST_SENSITIVITY_ENDPOINTS = frozenset(
    {
        "model_selection_regret_cost_utility_sensitivity",
        "selective_label_classification_threshold_regret_cost_ratio_1_sensitivity",
        "selective_label_classification_threshold_regret_cost_ratio_5_sensitivity",
        "selective_label_classification_threshold_regret_cost_ratio_20_sensitivity",
    }
)
PRIMARY_CONFIRMATORY_ENDPOINTS = frozenset(
    {
        "scarcity_absolute_distortion",
        "same_budget_excess_selection_distortion",
        "model_selection_regret_auprc_primary",
        "selective_label_classification_threshold_regret",
    }
)
INFERENTIAL_TIERS = frozenset(
    {
        "frozen_protocol_primary",
        "registered_secondary",
        "registered_sensitivity",
    }
)
RQ3_ENDPOINT_COLUMNS = {
    "auprc_winner_stability_across_masks": (
        "winner_stability_across_masks",
        "across_masks",
    ),
    "auprc_winner_stability_across_splits": (
        "winner_stability_across_splits",
        "across_splits",
    ),
}
RQ3_POPULATIONS = {
    "benchmark_wide_primary": tuple(
        [f"A{i:02d}" for i in range(1, 7)]
        + [f"M{i:02d}" for i in range(1, 11)]
    ),
    "industrial_registered_subgroup": tuple(
        f"M{i:02d}" for i in range(1, 11)
    ),
    "cross_domain_validation": tuple(
        f"A{i:02d}" for i in range(1, 7)
    ),
}
SINGLE_SPLIT_FAMILIES = frozenset({"M01", "M02", "M08"})
PRIMARY_METRICS = ("auprc", "brier", "cost_utility_10", "recall")
CORRECTION_METHOD_ORDER = (
    "clipped_ipw_100",
    "clipped_ipw_20",
    "estimated_propensity",
    "hajek_snipw",
    "ipw_ht",
    "score_bin_expected_value",
    "observed_only",
)
POPULATION_ROLE = {
    "benchmark_wide_primary": "primary",
    "industrial_registered_subgroup": "registered_subgroup",
    "cross_domain_validation": "validation",
    "operational_anchor_descriptive": "descriptive",
}
EXACT_INTEGER_COLUMNS = frozenset(
    {
        "mask_repeat",
        "cost_ratio",
        "observed_label_count",
        "observed_positive_count",
        "observed_negative_count",
        "attempted_interval_rows",
        "valid_interval_rows",
    }
)
STATISTICAL_KEY_COLUMNS = (
    "rq",
    "population_id",
    "endpoint_id",
    "policy_id",
    "budget",
    "metric_id",
    "task_role_group",
)
STATISTICAL_RESULT_COLUMNS = (
    "sign_flip_p",
    "wilcoxon_p",
    "bh_fdr_q",
    "statistical_flag",
)


@dataclass(frozen=True)
class PaperResultPaths:
    root: Path
    package_root: Path
    reference_archive: Path
    output_root: Path
    mismatch_path: Path
    warning_path: Path
    report_path: Path
    manifest_path: Path


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def default_paper_result_paths(
    root: str | Path,
    package_root: str | Path,
) -> PaperResultPaths:
    run_root = Path(root).resolve()
    package = Path(package_root).resolve()
    output = run_root / "setup" / "run" / "paper_results"
    return PaperResultPaths(
        root=run_root,
        package_root=package,
        reference_archive=package
        / "reference"
        / "reference_results.zip",
        output_root=output,
        mismatch_path=output / "paper_result_mismatches.csv",
        warning_path=output / "paper_result_warnings.csv",
        report_path=run_root
        / "setup"
        / "run"
        / "verification"
        / "paper_reproduction.json",
        manifest_path=run_root
        / "setup"
        / "run"
        / "manifests"
        / "paper_result_manifest.parquet",
    )


def _load_reference_tables(archive_path: Path) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    with zipfile.ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        missing = sorted(set(REFERENCE_FILES) - names)
        if missing:
            raise ConfigError(
                f"Reference archive is missing submitted tables: {missing}"
            )
        for name in REFERENCE_FILES:
            tables[name] = pd.read_csv(
                io.BytesIO(archive.read(name))
            )
    return tables


def _empty_like(reference: pd.DataFrame, rows: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            column: pd.Series([None] * rows, dtype="object")
            for column in reference.columns
        }
    )


def _normalize_key_value(value: Any) -> Any:
    if value is None or pd.isna(value):
        return "<NULL>"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.12g}"
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value)


def _semantic_key(
    frame: pd.DataFrame,
    columns: Iterable[str],
) -> pd.Series:
    cols = list(columns)
    return frame[cols].apply(
        lambda row: "\x1f".join(
            str(_normalize_key_value(row[column])) for column in cols
        ),
        axis=1,
    )


def _attach_result_ids(
    candidate: pd.DataFrame,
    reference: pd.DataFrame,
    keys: list[str],
) -> pd.DataFrame:
    candidate = candidate.copy()
    reference = reference.copy()
    candidate["_semantic_key"] = _semantic_key(candidate, keys)
    reference["_semantic_key"] = _semantic_key(reference, keys)
    if candidate["_semantic_key"].duplicated().any():
        values = candidate.loc[
            candidate["_semantic_key"].duplicated(False),
            keys,
        ].head(5)
        raise ConfigError(
            "Candidate semantic keys are not unique: "
            f"{values.to_dict('records')}"
        )
    if reference["_semantic_key"].duplicated().any():
        raise ConfigError(
            f"Reference semantic keys are not unique for {keys}"
        )
    candidate_keys = set(candidate["_semantic_key"])
    reference_keys = set(reference["_semantic_key"])
    if candidate_keys != reference_keys:
        missing_keys = sorted(reference_keys - candidate_keys)
        extra_keys = sorted(candidate_keys - reference_keys)
        reference_by_key = reference.set_index("_semantic_key")
        candidate_by_key = candidate.set_index("_semantic_key")
        first_missing = (
            reference_by_key.loc[missing_keys[:3], keys]
            .reset_index(drop=True)
            .to_dict("records")
            if missing_keys
            else []
        )
        first_extra = (
            candidate_by_key.loc[extra_keys[:3], keys]
            .reset_index(drop=True)
            .to_dict("records")
            if extra_keys
            else []
        )
        if not record_only():
            raise ConfigError(
                "Semantic result coverage differs: "
                f"missing={len(missing_keys)}, extra={len(extra_keys)}, "
                f"keys={keys}, first_missing={first_missing}, "
                f"first_extra={first_extra}"
            )
        # Record-only mode: keep the full lists, compare the rows that match,
        # and give rows without a submitted counterpart a temporary id.
        _ROW_COVERAGE_DIFFERENCES.append(
            {
                "scope": "semantic_result_coverage",
                "keys": list(keys),
                "missing": [
                    {
                        "result_id": reference_by_key.loc[key, "result_id"],
                        "values": reference_by_key.loc[key, keys].to_dict(),
                    }
                    for key in missing_keys
                ],
                "extra": [
                    {
                        "result_id": temporary_result_id(key),
                        "values": candidate_by_key.loc[key, keys].to_dict(),
                    }
                    for key in extra_keys
                ],
            }
        )
    result_lookup = reference.set_index("_semantic_key")["result_id"]
    candidate["result_id"] = candidate["_semantic_key"].map(result_lookup)
    unmatched = candidate["result_id"].isna()
    if unmatched.any():
        candidate.loc[unmatched, "result_id"] = candidate.loc[
            unmatched, "_semantic_key"
        ].map(temporary_result_id)
    return candidate.drop(columns="_semantic_key")


def _submitted_rq1_family_projection(
    family_subset: pd.DataFrame,
) -> pd.DataFrame:
    """Project the auditable Stage 12 family domain to submitted RQ1 rows.

    Stage 12 intentionally preserves structurally non-evaluable family rows so
    that undefined selective-observation outcomes are visible and contribute
    to denominator audits.  The submitted RQ1 result table contains only
    measurable family effects; undefined effects are not numerical zeros and
    are not registered paper-result rows.  Exclude only rows carrying the
    strict Stage 12 not-evaluable markers.  Any other null remains a hard
    configuration error, and every remaining semantic key is still checked
    exactly against the submitted reference table.
    """

    source = family_subset.copy()
    undefined = source["family_effect"].isna()
    if not undefined.any():
        return source
    required = {"structurally_evaluable", "status"}
    missing = sorted(required.difference(source.columns))
    if missing:
        raise ConfigError(
            "RQ1 undefined-family projection is missing audit columns: "
            f"{missing}"
        )
    excluded = source.loc[undefined]
    invalid = excluded[
        excluded["structurally_evaluable"].astype(bool)
        | excluded["status"].astype(str).ne("not_evaluable")
    ]
    if not invalid.empty:
        raise ConfigError(
            "RQ1 null family effects lack strict not-evaluable provenance: "
            f"rows={len(invalid)}"
        )
    return source.loc[~undefined].copy()


def _family_support_rq1(row: pd.Series) -> str:
    effect = float(row["effect"])
    if abs(effect) <= 1.0e-12:
        return "sanity_check_zero"
    return "negative" if effect < 0.0 else "supported"


def _family_support_rq2(row: pd.Series) -> str:
    effect = row["effect"]
    if effect is None or pd.isna(effect):
        return "supported"
    return (
        "sanity_check_zero"
        if abs(float(effect)) <= 1.0e-12
        else "supported"
    )


def _rq2_full_label_not_evaluable_mask(frame: pd.DataFrame) -> pd.Series:
    """Return the registered RQ2 domain with no b=1 counterfactual."""

    return frame["budget"].eq(1.0) & frame["endpoint"].isin(
        RQ2_FULL_LABEL_COST_SENSITIVITY_ENDPOINTS
    )


def _analysis_fields(row: pd.Series) -> tuple[str, str, bool]:
    endpoint = str(row["endpoint_id"])
    population = str(row["population_id"])
    task_role = str(row["task_role_group"])
    role = POPULATION_ROLE[population]
    if endpoint == "fixed_threshold_optimization_gap_diagnostic":
        return "excluded_diagnostic", "secondary", False
    if role == "descriptive":
        if endpoint in RQ2_ENDPOINTS:
            tier = (
                "registered_sensitivity"
                if task_role == "sensitivity"
                else "registered_secondary"
            )
            return tier, "secondary", False
        tier = (
            "derived_diagnostic_sensitivity"
            if task_role == "sensitivity"
            else "derived_diagnostic"
        )
        return tier, "secondary", False
    if task_role == "sensitivity":
        return "registered_sensitivity", "secondary", False
    primary_endpoint = (
        endpoint in RQ1_ENDPOINTS
        or endpoint
        in {
            "model_selection_regret_auprc_primary",
            "selective_label_classification_threshold_regret",
        }
    )
    if role in {"primary", "registered_subgroup"} and primary_endpoint:
        return (
            "frozen_protocol_primary",
            "primary",
            population
            in {
                "benchmark_wide_primary",
                "industrial_registered_subgroup",
            },
        )
    return "registered_secondary", "secondary", False


def _combined_bh(
    population: pd.DataFrame,
    rq3_tests: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = population.copy()
    base["rq"] = np.where(
        base["endpoint_id"].isin(RQ1_ENDPOINTS),
        "RQ1",
        "RQ2",
    )
    fields = base.apply(_analysis_fields, axis=1)
    base["analysis_tier"] = [value[0] for value in fields]
    base["primary_or_secondary"] = [value[1] for value in fields]
    base["inferentially_eligible"] = (
        base["population_role"].ne("descriptive")
        & base["analysis_tier"].isin(INFERENTIAL_TIERS)
        & base["sign_flip_p"].notna()
        & base["family_n"].ge(2)
    )
    base["confirmatory_endpoint_family"] = base[
        "endpoint_id"
    ].where(
        base["endpoint_id"].isin(PRIMARY_CONFIRMATORY_ENDPOINTS),
        "registered_secondary_family",
    )
    rq3 = rq3_tests.copy()
    tests = pd.concat(
        [
            base[
                [
                    "rq",
                    "population_id",
                    "endpoint_id",
                    "policy_id",
                    "budget",
                    "metric_id",
                    "task_role_group",
                    "sign_flip_p",
                    "wilcoxon_p",
                    "inferentially_eligible",
                    "confirmatory_endpoint_family",
                ]
            ],
            rq3[
                [
                    "rq",
                    "population_id",
                    "endpoint_id",
                    "policy_id",
                    "budget",
                    "metric_id",
                    "task_role_group",
                    "sign_flip_p",
                    "wilcoxon_p",
                    "inferentially_eligible",
                    "confirmatory_endpoint_family",
                ]
            ],
        ],
        ignore_index=True,
    )
    tests["bh_fdr_q"] = np.nan
    eligible = tests[
        tests["inferentially_eligible"].astype(bool)
        & tests["sign_flip_p"].notna()
    ]
    for _, indexes in eligible.groupby(
        "confirmatory_endpoint_family",
        sort=True,
    ).groups.items():
        tests.loc[list(indexes), "bh_fdr_q"] = _bh_fdr(
            tests.loc[list(indexes), "sign_flip_p"]
        )
    tests["statistical_flag"] = (
        tests["bh_fdr_q"].le(0.05).fillna(False)
    )
    keys = [
        "rq",
        "population_id",
        "endpoint_id",
        "policy_id",
        "budget",
        "metric_id",
        "task_role_group",
    ]
    rq12_stats = tests[tests["rq"].isin(("RQ1", "RQ2"))][
        keys
        + [
            "sign_flip_p",
            "wilcoxon_p",
            "bh_fdr_q",
            "statistical_flag",
        ]
    ]
    rq3_stats = tests[tests["rq"].eq("RQ3")][
        keys
        + [
            "sign_flip_p",
            "wilcoxon_p",
            "bh_fdr_q",
            "statistical_flag",
        ]
    ]
    return rq12_stats, rq3_stats


def _merge_registered_statistics(
    population: pd.DataFrame,
    statistics: pd.DataFrame,
    *,
    context: str,
) -> pd.DataFrame:
    """Attach the registered statistical results by their full semantic key.

    Upstream population tables are allowed either to carry provisional
    statistical columns or to omit them.  In both cases the registered,
    combined-BH table is authoritative.  Normalizing the overlap before the
    merge avoids depending on pandas suffix creation while strict one-to-one
    key coverage prevents a silent partial join.
    """

    keys = list(STATISTICAL_KEY_COLUMNS)
    results = list(STATISTICAL_RESULT_COLUMNS)
    missing_population = sorted(set(keys).difference(population.columns))
    missing_statistics = sorted(
        set(keys + results).difference(statistics.columns)
    )
    if missing_population or missing_statistics:
        raise ConfigError(
            f"{context} statistical merge schema is incomplete: "
            f"population_missing={missing_population}, "
            f"statistics_missing={missing_statistics}"
        )
    if population.duplicated(keys).any():
        raise ConfigError(
            f"{context} population statistical keys are not unique"
        )
    if statistics.duplicated(keys).any():
        raise ConfigError(
            f"{context} registered statistical keys are not unique"
        )

    left = population.drop(
        columns=[column for column in results if column in population.columns]
    ).copy()
    left["_statistical_row_order"] = np.arange(len(left), dtype=np.int64)
    right = statistics[keys + results].copy()
    merged = left.merge(
        right,
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
        sort=False,
    )
    missing = int(merged["_merge"].eq("left_only").sum())
    extra = int(merged["_merge"].eq("right_only").sum())
    if missing or extra:
        raise ConfigError(
            f"{context} registered statistical key coverage differs: "
            f"missing={missing}, extra={extra}"
        )
    merged = merged.sort_values(
        "_statistical_row_order", kind="stable"
    ).drop(columns=["_statistical_row_order", "_merge"])
    merged["statistical_flag"] = (
        merged["statistical_flag"].fillna(False).astype(bool)
    )
    return merged.reset_index(drop=True)


def _rq3_seed_lookup(
    stability: pd.DataFrame,
    seeds: pd.DataFrame,
) -> dict[tuple[str, str, str, float, str], int]:
    rq3_seeds = seed_partition(seeds, STAGE14_SEED_RQS)
    duplicate_seed_rows = int(
        rq3_seeds.duplicated(list(SEED_KEY_COLUMNS)).sum()
    )
    policy_budget_domain = {
        (str(policy), float(budget))
        for policy, budget in stability[
            ["policy", "budget"]
        ].drop_duplicates().itertuples(index=False, name=None)
    }
    expected_seed_keys = {
        (
            "RQ3",
            population,
            endpoint,
            policy,
            budget,
            "auprc",
            "primary",
        )
        for population in RQ3_POPULATIONS
        for endpoint in RQ3_ENDPOINT_COLUMNS
        for policy, budget in policy_budget_domain
    }
    registered_seed_keys = {
        (
            str(row["rq"]),
            str(row["population_id"]),
            str(row["endpoint_id"]),
            str(row["policy_id"]),
            float(row["budget"]),
            str(row["metric_id"]),
            str(row["task_role_group"]),
        )
        for _, row in rq3_seeds.iterrows()
    }
    missing_seed_keys = sorted(
        expected_seed_keys.difference(registered_seed_keys)
    )
    extra_seed_keys = sorted(
        registered_seed_keys.difference(expected_seed_keys)
    )
    if duplicate_seed_rows or missing_seed_keys or extra_seed_keys:
        raise ConfigError(
            "Submitted RQ3 statistical seed domain mismatch: "
            f"duplicates={duplicate_seed_rows}, "
            f"missing_count={len(missing_seed_keys)}, "
            f"extra_count={len(extra_seed_keys)}, "
            f"first_missing={missing_seed_keys[:1]}, "
            f"first_extra={extra_seed_keys[:1]}"
        )
    return {
        (
            str(row["population_id"]),
            str(row["endpoint_id"]),
            str(row["policy_id"]),
            float(row["budget"]),
            str(row["metric_id"]),
        ): int(row["bootstrap_seed"])
        for _, row in rq3_seeds.iterrows()
    }


def _rq3_population(
    stability: pd.DataFrame,
    seeds: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {"metric", "policy", "budget", "family_id"}
    missing = sorted(required.difference(stability.columns))
    if missing:
        raise ConfigError(
            "RQ3 population input is missing required columns: "
            f"{missing}"
        )
    # The winner-stability estimands are AUPRC based, so only the AUPRC rows
    # enter this aggregation.  Stage 07 also contains variance rows for Brier
    # score, recall, and cost utility; those rows would change the family
    # weights and the registered inferential domain.
    stability = stability[
        stability["metric"].astype(str).eq("auprc")
    ].copy()
    if stability.empty:
        raise ConfigError("RQ3 population input has no AUPRC rows")
    duplicate_keys = ["family_id", "policy", "budget", "metric"]
    if stability.duplicated(duplicate_keys).any():
        raise ConfigError(
            "RQ3 AUPRC stability keys are not unique at family level"
        )
    seed_lookup = _rq3_seed_lookup(stability, seeds)
    rows: list[dict[str, Any]] = []
    tests: list[dict[str, Any]] = []
    for population, families in RQ3_POPULATIONS.items():
        for endpoint, (column, _) in RQ3_ENDPOINT_COLUMNS.items():
            eligible_families = list(families)
            if endpoint.endswith("across_splits"):
                eligible_families = [
                    value
                    for value in eligible_families
                    if value not in SINGLE_SPLIT_FAMILIES
                ]
            for (policy, budget), group0 in stability.groupby(
                ["policy", "budget"],
                dropna=False,
                sort=True,
            ):
                group = group0[
                    group0["family_id"].isin(eligible_families)
                ].copy()
                if endpoint.endswith("across_splits"):
                    group = group[
                        group["structurally_evaluable"].astype(bool)
                    ]
                values = pd.to_numeric(
                    group[column],
                    errors="coerce",
                ).dropna().to_numpy(dtype=np.float64)
                key = (
                    population,
                    endpoint,
                    str(policy),
                    float(budget),
                    "auprc",
                )
                if key not in seed_lookup:
                    raise ConfigError(
                        f"Missing RQ3 statistical seed: {key}"
                    )
                if (
                    endpoint.endswith("across_masks")
                    and math.isclose(float(budget), 1.0)
                ):
                    effect = low = high = 1.0
                else:
                    effect = (
                        float(values.mean()) if len(values) else None
                    )
                    low, high = _bootstrap_ci(
                        values,
                        seed_lookup[key],
                        5000,
                    )
                    effect = (
                        None
                        if effect is None
                        else float(np.clip(effect, 0.0, 1.0))
                    )
                    low = (
                        None
                        if low is None
                        else float(np.clip(low, 0.0, 1.0))
                    )
                    high = (
                        None
                        if high is None
                        else float(np.clip(high, 0.0, 1.0))
                    )
                centered = values - 0.5
                inferentially_eligible = len(values) >= 2
                sign_flip, _, _ = (
                    _sign_flip_p(
                        centered,
                        _stable_seed(
                            {
                                "rq": "RQ3",
                                "population": population,
                                "endpoint": endpoint,
                                "policy": str(policy),
                                "budget": float(budget),
                            }
                        ),
                        5000,
                    )
                    if inferentially_eligible
                    else (None, None, 0)
                )
                wilcoxon = (
                    _wilcoxon_p(centered)
                    if inferentially_eligible
                    else None
                )
                practical = bool(
                    effect is not None and effect >= 0.8
                )
                row = {
                    "rq": "RQ3",
                    "aggregation_level": "population",
                    "family_id": None,
                    "population": population,
                    "population_role": POPULATION_ROLE[population],
                    "policy_id": str(policy),
                    "budget": float(budget),
                    "metric_id": "auprc",
                    "task_role_group": "primary",
                    "endpoint": endpoint,
                    "stability_type": (
                        "across_masks"
                        if endpoint.endswith("across_masks")
                        else "across_splits"
                    ),
                    "effect": effect,
                    "ci_low": low,
                    "ci_high": high,
                    "practical_flag": practical,
                    "primary_or_secondary": (
                        "primary"
                        if population == "benchmark_wide_primary"
                        else "secondary"
                    ),
                    "analysis_tier": (
                        "frozen_protocol_primary"
                        if population == "benchmark_wide_primary"
                        else "registered_secondary"
                    ),
                    "main_eligible": (
                        population == "benchmark_wide_primary"
                    ),
                    "appendix_eligible": True,
                }
                rows.append(row)
                tests.append(
                    {
                        "rq": "RQ3",
                        "population_id": population,
                        "endpoint_id": endpoint,
                        "policy_id": str(policy),
                        "budget": float(budget),
                        "metric_id": "auprc",
                        "task_role_group": "primary",
                        "sign_flip_p": sign_flip,
                        "wilcoxon_p": wilcoxon,
                        "inferentially_eligible": inferentially_eligible,
                        "confirmatory_endpoint_family": (
                            "registered_secondary_family"
                        ),
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(tests)


def _project_rq1_rq2(
    family: pd.DataFrame,
    population: pd.DataFrame,
    rq12_stats: pd.DataFrame,
    references: dict[str, pd.DataFrame],
    result_semantics: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    population = population.copy()
    population["rq"] = np.where(
        population["endpoint_id"].isin(RQ1_ENDPOINTS),
        "RQ1",
        "RQ2",
    )
    population = _merge_registered_statistics(
        population,
        rq12_stats,
        context="RQ1/RQ2",
    )

    outputs: dict[str, pd.DataFrame] = {}
    for rq, endpoints, filename in (
        (
            "RQ1",
            RQ1_ENDPOINTS,
            "03_rq1_distortion_results.csv",
        ),
        (
            "RQ2",
            RQ2_ENDPOINTS,
            "04_rq2_decision_results.csv",
        ),
    ):
        reference = references[filename]
        family_subset = family[
            family["endpoint_id"].isin(endpoints)
        ].copy()
        if rq == "RQ1":
            family_subset = _submitted_rq1_family_projection(
                family_subset
            )
        else:
            family_subset = family_subset[
                family_subset["endpoint_id"].ne(
                    "fixed_threshold_optimization_gap_diagnostic"
                )
            ]
        family_out = _empty_like(reference, len(family_subset))
        family_out["rq"] = rq
        family_out["aggregation_level"] = "family"
        family_out["family_id"] = family_subset[
            "family_id"
        ].to_numpy()
        if rq == "RQ1":
            family_out["task_role"] = family_subset[
                "task_role_group"
            ].to_numpy()
        family_out["policy_id"] = family_subset[
            "policy_id"
        ].to_numpy()
        family_out["budget"] = family_subset["budget"].to_numpy()
        family_out["metric_id"] = family_subset[
            "metric_id"
        ].to_numpy()
        family_out["endpoint"] = family_subset[
            "endpoint_id"
        ].to_numpy()
        family_out["effect"] = family_subset[
            "family_effect"
        ].to_numpy()
        family_out["practical_flag"] = family_subset[
            "practical_flag"
        ].astype(bool).to_numpy()
        family_out["primary_or_secondary"] = "secondary"
        family_out["analysis_tier"] = (
            "family_detail_support_not_core_paper_number"
        )
        family_out["main_eligible"] = False
        family_out["appendix_eligible"] = True
        if rq == "RQ1":
            family_out["support_status"] = family_out.apply(
                _family_support_rq1,
                axis=1,
            )
        else:
            family_out["task_role_group"] = family_subset[
                "task_role_group"
            ].to_numpy()
            family_out["model_subset"] = (
                "all_9_models_or_source_defined"
            )
            family_out["cost_ratio"] = family_out["endpoint"].map(
                _rq2_cost_ratio
            )
            family_out["support_status"] = family_out.apply(
                _family_support_rq2,
                axis=1,
            )

        population_subset = population[
            population["endpoint_id"].isin(endpoints)
        ].copy()
        population_out = _empty_like(
            reference,
            len(population_subset),
        )
        population_out["rq"] = rq
        population_out["aggregation_level"] = "population"
        population_out["population"] = population_subset[
            "population_id"
        ].to_numpy()
        population_out["population_role"] = population_subset[
            "population_role"
        ].to_numpy()
        population_out["policy_id"] = population_subset[
            "policy_id"
        ].to_numpy()
        population_out["budget"] = population_subset[
            "budget"
        ].to_numpy()
        population_out["metric_id"] = population_subset[
            "metric_id"
        ].to_numpy()
        population_out["endpoint"] = population_subset[
            "endpoint_id"
        ].to_numpy()
        population_out["task_role_group"] = population_subset[
            "task_role_group"
        ].to_numpy()
        population_out["effect"] = population_subset["mean"].to_numpy()
        population_out["ci_low"] = population_subset[
            "ci_low"
        ].to_numpy()
        population_out["ci_high"] = population_subset[
            "ci_high"
        ].to_numpy()
        population_out["sign_flip_p"] = population_subset[
            "sign_flip_p"
        ].to_numpy()
        population_out["wilcoxon_p"] = population_subset[
            "wilcoxon_p"
        ].to_numpy()
        if "wilcoxon_defined" in population_out:
            population_out["wilcoxon_defined"] = population_subset[
                "wilcoxon_p"
            ].notna().to_numpy()
        population_out["bh_fdr_q"] = population_subset[
            "bh_fdr_q"
        ].to_numpy()
        population_out["practical_flag"] = population_subset[
            "practical_flag"
        ].astype(bool).to_numpy()
        population_out["statistical_flag"] = population_subset[
            "statistical_flag"
        ].fillna(False).astype(bool).to_numpy()
        population_out["support_status"] = population_subset[
            "support_status"
        ].to_numpy()
        analysis = population_subset.apply(_analysis_fields, axis=1)
        population_out["analysis_tier"] = [
            value[0] for value in analysis
        ]
        population_out["primary_or_secondary"] = [
            value[1] for value in analysis
        ]
        population_out["main_eligible"] = [
            value[2] for value in analysis
        ]
        population_out["appendix_eligible"] = True
        if rq == "RQ2":
            population_out["model_subset"] = (
                "all_9_models_or_source_defined"
            )
            population_out["cost_ratio"] = population_out[
                "endpoint"
            ].map(_rq2_cost_ratio)
            diagnostic = population_out["endpoint"].eq(
                "fixed_threshold_optimization_gap_diagnostic"
            )
            descriptive = population_out["population_role"].eq(
                "descriptive"
            )
            population_out.loc[
                diagnostic & descriptive,
                "support_status",
            ] = "practical_only"
            population_out.loc[
                diagnostic & ~descriptive,
                "support_status",
            ] = "supported"
            # At b=1 every label is observed.  The cost-utility sensitivity
            # contrasts therefore have no selective-label counterfactual
            # left to evaluate.  The submitted contract records these rows
            # as not_evaluable (rather than treating an arithmetic zero as
            # evidence of no effect).
            full_label_cost_sensitivity = (
                _rq2_full_label_not_evaluable_mask(population_out)
            )
            population_out.loc[
                full_label_cost_sensitivity,
                "support_status",
            ] = "not_evaluable"
        combined = pd.concat(
            [family_out, population_out],
            ignore_index=True,
        )
        id_reference = reference
        keys = (
            [
                "aggregation_level",
                "family_id",
                "task_role",
                "population",
                "analysis_tier",
                "policy_id",
                "budget",
                "metric_id",
                "endpoint",
            ]
            if rq == "RQ1"
            else [
                "aggregation_level",
                "family_id",
                "population",
                "analysis_tier",
                "task_role_group",
                "policy_id",
                "budget",
                "metric_id",
                "endpoint",
            ]
        )
        if rq == "RQ2":
            id_reference = reference.merge(
                result_semantics[
                    ["result_id", "task_role_group"]
                ],
                on="result_id",
                how="left",
                validate="one_to_one",
            )
            if id_reference["task_role_group"].isna().any():
                raise ConfigError(
                    "RQ2 result semantic registry is incomplete"
                )
        outputs[rq] = _attach_result_ids(
            combined,
            id_reference,
            keys,
        )[list(reference.columns)]
    return outputs["RQ1"], outputs["RQ2"]


def _rq2_cost_ratio(endpoint: Any) -> float | None:
    value = str(endpoint)
    if value == "model_selection_regret_auprc_primary":
        return None
    if value.endswith("cost_ratio_1_sensitivity"):
        return 1.0
    if value.endswith("cost_ratio_5_sensitivity"):
        return 5.0
    if value.endswith("cost_ratio_20_sensitivity"):
        return 20.0
    return 10.0


def _submitted_rq3_split_variance_fraction(
    within_mask_variance: Any,
    between_split_variance: Any,
) -> float | None:
    """Return the submitted RQ3 split-component share from its components."""

    within = _finite(within_mask_variance)
    between = _finite(between_split_variance)
    denominator = (
        None if within is None or between is None else within + between
    )
    if denominator is None or denominator <= 0.0:
        return None
    return float(between / denominator)


def _project_rq3(
    stability: pd.DataFrame,
    population: pd.DataFrame,
    stats: pd.DataFrame,
    reference: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for record in stability.to_dict("records"):
        family = str(record["family_id"])
        structural = not bool(record["structurally_evaluable"])
        within = _finite(record.get("within_mask_variance"))
        between = _finite(record.get("between_split_variance"))
        variance_effect = _submitted_rq3_split_variance_fraction(
            within,
            between,
        )
        rows.append(
            {
                "rq": "RQ3",
                "aggregation_level": "family",
                "family_id": family,
                "policy_id": record["policy"],
                "budget": float(record["budget"]),
                "metric_id": record["metric"],
                "endpoint": "variance_decomposition",
                "stability_type": "variance_decomposition",
                "effect": variance_effect,
                "within_mask_variance": within,
                "between_split_variance": between,
                "mask_variance_fraction": (
                    None
                    if variance_effect is None
                    else float(1.0 - variance_effect)
                ),
                "split_variance_fraction": variance_effect,
                "eligible_family_n": (
                    10.0 if family.startswith("M") else 16.0
                ),
                "structural_not_evaluable_n": float(structural),
                "support_status": (
                    "not_evaluable" if structural else "supported"
                ),
                "primary_or_secondary": "secondary",
                "analysis_tier": (
                    "approved_affected_stage_variance_detail"
                ),
                "main_eligible": False,
                "appendix_eligible": True,
            }
        )
        if str(record["metric"]) != "auprc":
            continue
        for endpoint, (column, stability_type) in (
            RQ3_ENDPOINT_COLUMNS.items()
        ):
            effect = _finite(record.get(column))
            rows.append(
                {
                    "rq": "RQ3",
                    "aggregation_level": "family",
                    "family_id": family,
                    "policy_id": record["policy"],
                    "budget": float(record["budget"]),
                    "metric_id": "auprc",
                    "endpoint": endpoint,
                    "stability_type": stability_type,
                    "effect": effect,
                    "structural_not_evaluable_n": float(structural),
                    "support_status": (
                        "not_evaluable"
                        if structural or effect is None
                        else "supported"
                    ),
                    "primary_or_secondary": "secondary",
                    "analysis_tier": "family_detail_support",
                    "main_eligible": False,
                    "appendix_eligible": True,
                }
            )
    family = pd.DataFrame(rows)
    population = population.copy()
    population["population_id"] = population["population"]
    population["endpoint_id"] = population["endpoint"]
    population = _merge_registered_statistics(
        population,
        stats,
        context="RQ3",
    )
    # The submitted RQ3 support label is based on the bootstrap interval for
    # winner stability, not on the separate combined-BH audit flag.  A row has
    # statistical support when its 95% lower bound is above chance (0.5), and
    # practical support when its registered effect threshold is met.  Keep the
    # BH result in ``statistical_flag`` as an independently reported field.
    interval_supported = pd.to_numeric(
        population["ci_low"], errors="coerce"
    ).gt(0.5)
    population["support_status"] = [
        (
            "supported"
            if practical and interval_support
            else "practical_only"
            if practical
            else "statistical_only"
            if interval_support
            else None
        )
        for practical, interval_support in zip(
            population["practical_flag"].astype(bool),
            interval_supported,
            strict=True,
        )
    ]
    all_rows = pd.concat([family, population], ignore_index=True)
    output = _empty_like(reference, len(all_rows))
    for column in reference.columns:
        if column in all_rows.columns:
            output[column] = all_rows[column].to_numpy()
    keys = [
        "aggregation_level",
        "family_id",
        "population",
        "policy_id",
        "budget",
        "metric_id",
        "endpoint",
    ]
    return _attach_result_ids(output, reference, keys)[
        list(reference.columns)
    ]


def _finite(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _trimmed_mean(values: np.ndarray) -> float | None:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return None
    if len(values) >= 10:
        low, high = np.quantile(values, [0.01, 0.99])
        values = values[(values >= low) & (values <= high)]
    return float(values.mean()) if len(values) else None


def _rq4_support_status(
    effect: float | None,
    practical: bool,
    statistical: bool,
) -> str | None:
    """Classify a submitted RQ4 correction effect.

    Values within the numerical identity tolerance of zero are neutral.  This
    prevents floating-point residue from being promoted to a directional
    scientific claim.
    """

    if effect is None or abs(effect) <= 1.0e-12:
        return None
    if effect < 0.0:
        return "negative"
    if practical and statistical:
        return "supported"
    if practical:
        return "practical_only"
    if statistical:
        return "statistical_only"
    return None


def _correction_method_identity(
    package_root: Path,
) -> tuple[dict[str, str], dict[str, str]]:
    """Load registered input, public-output, and RNG-order identities.

    One global bootstrap stream is consumed in sorted order of the registered
    RNG-order identity.  The public method name labels the output rows and
    does not enter that order; otherwise all subsequent bootstrap segments
    would move.  The mapping is protocol data, not a result-row exception.
    """

    data = load_yaml(
        package_root / "protocol" / "configs" / "corrections.yaml"
    )
    methods = data.get("methods")
    if not isinstance(methods, list) or not methods:
        raise ConfigError(
            "corrections.yaml must contain a non-empty methods list"
        )
    input_to_public: dict[str, str] = {}
    input_to_rng_order: dict[str, str] = {}
    public_ids: set[str] = set()
    for method in methods:
        if not isinstance(method, dict) or "id" not in method:
            raise ConfigError(
                "Each correction method must define an id"
            )
        public_id = str(method["id"])
        if public_id in public_ids:
            raise ConfigError(
                f"Duplicate public correction id: {public_id}"
            )
        public_ids.add(public_id)
        accepted = method.get("accepted_input_ids", [public_id])
        if not isinstance(accepted, list) or not accepted:
            raise ConfigError(
                f"Correction {public_id} accepted_input_ids must be a non-empty list"
            )
        rng_order_id = str(
            method.get("registered_rng_order_id", public_id)
        )
        for raw_id_value in accepted:
            raw_id = str(raw_id_value)
            if raw_id in input_to_public:
                raise ConfigError(
                    f"Correction input id is registered more than once: {raw_id}"
                )
            input_to_public[raw_id] = public_id
            input_to_rng_order[raw_id] = rng_order_id
    if public_ids != set(CORRECTION_METHOD_ORDER):
        raise ConfigError(
            "Correction protocol/public method domain mismatch: "
            f"protocol={sorted(public_ids)}, "
            f"paper_projection={sorted(CORRECTION_METHOD_ORDER)}"
        )
    return input_to_public, input_to_rng_order


def _correction_population(
    root: Path,
    package_root: Path,
    correction_manifest: pd.DataFrame,
    task_to_family: dict[str, str],
) -> pd.DataFrame:
    input_to_public, input_to_rng_order = (
        _correction_method_identity(package_root)
    )
    grouped: dict[
        tuple[str, str, float, str, str, str],
        list[np.ndarray],
    ] = {}
    columns = [
        "task_id",
        "policy_id",
        "budget",
        "metric_id",
        "correction_method_id",
        "error_delta",
    ]
    for item in correction_manifest.to_dict("records"):
        frame = pd.read_parquet(
            root / str(item["correction_path"]),
            columns=columns,
        )
        frame = frame[
            frame["metric_id"].isin(PRIMARY_METRICS)
            & frame["correction_method_id"].isin(
                input_to_public
            )
        ].copy()
        frame["public_method_id"] = frame[
            "correction_method_id"
        ].map(input_to_public)
        frame["registered_rng_order_id"] = frame[
            "correction_method_id"
        ].map(input_to_rng_order)
        frame["family_id"] = frame["task_id"].map(task_to_family)
        for key, group in frame.groupby(
            [
                "family_id",
                "policy_id",
                "budget",
                "metric_id",
                "public_method_id",
                "registered_rng_order_id",
            ],
            dropna=False,
            sort=False,
        ):
            values = pd.to_numeric(
                group["error_delta"],
                errors="coerce",
            ).dropna().to_numpy(dtype=np.float64)
            grouped.setdefault(
                (
                    str(key[0]),
                    str(key[1]),
                    float(key[2]),
                    str(key[3]),
                    str(key[4]),
                    str(key[5]),
                ),
                [],
            ).append(values)
    family_rows: list[dict[str, Any]] = []
    for key, arrays in grouped.items():
        values = (
            np.concatenate(arrays)
            if arrays
            else np.asarray([], dtype=np.float64)
        )
        family_rows.append(
            {
                "family_id": key[0],
                "policy_id": key[1],
                "budget": key[2],
                "metric_id": key[3],
                "correction_method_id": key[4],
                "registered_rng_order_id": key[5],
                "family_effect": _trimmed_mean(values),
            }
        )
    families = pd.DataFrame(family_rows)
    rng = np.random.default_rng(20260719)
    rows: list[dict[str, Any]] = []
    # The bootstrap stream follows a lexicographically sorted pandas groupby
    # over (policy, budget, metric, registered method identity).  Group only
    # existing cells and retain family occurrence order.  The public method
    # name is applied to output rows below.
    for group_key, subset in families.groupby(
        [
            "policy_id",
            "budget",
            "metric_id",
            "registered_rng_order_id",
        ],
        dropna=False,
        sort=True,
    ):
        policy, budget, metric, _ = group_key
        public_methods = subset[
            "correction_method_id"
        ].astype(str).unique()
        if len(public_methods) != 1:
            raise ConfigError(
                "A registered correction RNG identity must map to exactly "
                f"one public method: {group_key} -> {public_methods.tolist()}"
            )
        method = str(public_methods[0])
        for population in (
            "benchmark_wide_primary",
            "industrial_registered_subgroup",
            "cross_domain_validation",
        ):
            if population == "industrial_registered_subgroup":
                            selected = subset[
                                subset["family_id"].str.startswith("M")
                            ]
                            values = pd.to_numeric(
                                selected["family_effect"],
                                errors="coerce",
                            ).dropna().to_numpy(dtype=np.float64)
            elif population == "cross_domain_validation":
                            manufacturing = pd.to_numeric(
                                subset[
                                    subset["family_id"].str.startswith("M")
                                ]["family_effect"],
                                errors="coerce",
                            ).dropna()
                            cross_domain = pd.to_numeric(
                                subset[
                                    subset["family_id"].str.startswith("A")
                                ]["family_effect"],
                                errors="coerce",
                            ).dropna()
                            values = (
                                np.asarray(
                                    [
                                        float(manufacturing.mean())
                                        - float(cross_domain.mean())
                                    ]
                                )
                                if len(manufacturing)
                                and len(cross_domain)
                                else np.asarray([], dtype=np.float64)
                            )
            else:
                            values = pd.to_numeric(
                                subset["family_effect"],
                                errors="coerce",
                            ).dropna().to_numpy(dtype=np.float64)
            if len(values) == 0:
                            effect = low = high = None
            elif population == "cross_domain_validation":
                            effect = low = high = float(values[0])
            else:
                            boot = rng.choice(
                                values,
                                size=(5000, len(values)),
                                replace=True,
                            ).mean(axis=1)
                            effect = float(values.mean())
                            low, high = [
                                float(value)
                                for value in np.percentile(
                                    boot,
                                    [2.5, 97.5],
                                )
                            ]
            practical = bool(
                            effect is not None and abs(effect) >= 0.01
                        )
            statistical = bool(
                            low is not None
                            and high is not None
                            and (low > 0.0 or high < 0.0)
                        )
            support = _rq4_support_status(
                            effect,
                            practical,
                            statistical,
                        )
            primary = (
                            population
                            != "cross_domain_validation"
                        )
            rows.append(
                            {
                                "rq": "RQ4",
                                "result_type": "correction",
                                "aggregation_level": "population",
                                "population": population,
                                "population_role": POPULATION_ROLE[
                                    population
                                ],
                                "policy_id": policy,
                                "budget": float(budget),
                                "metric_id": metric,
                                "correction_method_id": method,
                                "endpoint": (
                                    "seven_method_correction_error_delta"
                                ),
                                "effect": effect,
                                "error_delta": effect,
                                "ci_low": low,
                                "ci_high": high,
                                "practical_flag": practical,
                                "statistical_flag": statistical,
                                "support_status": support,
                                "primary_or_secondary": (
                                    "primary" if primary else "secondary"
                                ),
                                "analysis_tier": (
                                    "frozen_protocol_primary"
                                    if primary
                                    else "registered_secondary"
                                ),
                                "main_eligible": primary,
                                "appendix_eligible": True,
                            }
                        )
    return pd.DataFrame(rows)


def _project_rq4(
    root: Path,
    package_root: Path,
    correction_manifest: pd.DataFrame,
    task_to_family: dict[str, str],
    empirical_coverage: pd.DataFrame,
    reference: pd.DataFrame,
) -> pd.DataFrame:
    correction = _correction_population(
        root,
        package_root,
        correction_manifest,
        task_to_family,
    )
    interval_rows: list[dict[str, Any]] = []
    for record in empirical_coverage.to_dict("records"):
        registered = (
            str(record["interval_method"])
            != "weighted_clipped_100"
        )
        interval_rows.append(
            {
                "rq": "RQ4",
                "result_type": "interval",
                "aggregation_level": "registered_interval_scope",
                "population": "registered_interval_scope",
                "population_role": "registered_aggregation_scope",
                "policy_id": record["policy_id"],
                "budget": float(record["budget"]),
                "metric_id": record["metric_id"],
                "interval_method": record["interval_method"],
                "confidence_level": int(
                    record["confidence_level"]
                ),
                "endpoint": (
                    "empirical_reference_interval_coverage"
                ),
                "effect": record["empirical_coverage"],
                "attempted_interval_rows": record[
                    "attempted_interval_rows"
                ],
                "valid_interval_rows": record["valid_interval_rows"],
                "valid_rate": record["valid_rate"],
                "invalid_rate": record["invalid_rate"],
                "empirical_coverage": record["empirical_coverage"],
                "nominal_coverage": record["nominal_coverage"],
                "coverage_gap": record["coverage_gap"],
                "interval_width": record["interval_width"],
                "support_status": "supported",
                "primary_or_secondary": (
                    "primary" if registered else "secondary"
                ),
                "analysis_tier": (
                    "frozen_protocol_primary"
                    if registered
                    else "derived_diagnostic"
                ),
                "main_eligible": registered,
                "appendix_eligible": True,
            }
        )
    all_rows = pd.concat(
        [correction, pd.DataFrame(interval_rows)],
        ignore_index=True,
    )
    output = _empty_like(reference, len(all_rows))
    for column in reference.columns:
        if column in all_rows.columns:
            output[column] = all_rows[column].to_numpy()
    keys = [
        "result_type",
        "population",
        "policy_id",
        "budget",
        "metric_id",
        "correction_method_id",
        "interval_method",
        "confidence_level",
    ]
    return _attach_result_ids(output, reference, keys)[
        list(reference.columns)
    ]


def _project_end_to_end(
    frame: pd.DataFrame,
    reference: pd.DataFrame,
) -> pd.DataFrame:
    output = frame.copy()
    missing = [
        column
        for column in reference.columns
        if column not in output.columns
    ]
    if missing:
        raise ConfigError(
            f"End-to-end output missing submitted columns: {missing}"
        )
    output = output[list(reference.columns)]
    if set(output["result_id"]) != set(reference["result_id"]):
        if not record_only():
            raise ConfigError(
                "End-to-end result identifiers do not match the submitted "
                "result set"
            )
        run_ids = set(output["result_id"])
        submitted_ids = set(reference["result_id"])
        _ROW_COVERAGE_DIFFERENCES.append(
            {
                "scope": "end_to_end_result_ids",
                "keys": ["result_id"],
                "missing": [
                    {"result_id": value, "values": {"result_id": value}}
                    for value in sorted(submitted_ids - run_ids, key=str)
                ],
                "extra": [
                    {"result_id": value, "values": {"result_id": value}}
                    for value in sorted(run_ids - submitted_ids, key=str)
                ],
            }
        )
    return output


def _load_full_inputs(paths: PaperResultPaths) -> dict[str, Any]:
    run = paths.root / "setup" / "run"
    required = {
        "family": derived_stage_root(paths.root, 9)
        / "family_endpoint"
        / "family_endpoint.parquet",
        "population": derived_stage_root(paths.root, 9)
        / "population_inference"
        / "population_inference.parquet",
        "stability": derived_stage_root(paths.root, 7)
        / "stability_cells"
        / "rq3_stability.parquet",
        "coverage": derived_stage_root(paths.root, 7)
        / "interval_cells"
        / "empirical_coverage.parquet",
        "correction_manifest": run
        / "manifests"
        / "stage06_correction_manifest.parquet",
        "dataset_index": run
        / "manifests"
        / "stage02_dataset_index.parquet",
        "end_to_end": derived_stage_root(paths.root, 8)
        / "end_to_end_action"
        / "end_to_end_action.parquet",
        "seeds": paths.package_root
        / "reference"
        / "statistical_seed_registry.parquet",
        "result_semantics": paths.package_root
        / "reference"
        / "result_semantic_registry.parquet",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise ConfigError(
            f"Paper reproduction inputs are missing: {missing}"
        )
    return {
        name: pd.read_parquet(path)
        for name, path in required.items()
    }


def build_paper_results(
    root: str | Path,
    package_root: str | Path,
) -> dict[str, pd.DataFrame]:
    paths = default_paper_result_paths(root, package_root)
    references = _load_reference_tables(paths.reference_archive)
    inputs = _load_full_inputs(paths)
    validate_statistical_seed_registry(inputs["seeds"])
    rq3_population, rq3_tests = _rq3_population(
        inputs["stability"],
        inputs["seeds"],
    )
    rq12_stats, rq3_stats = _combined_bh(
        inputs["population"],
        rq3_tests,
    )
    rq1, rq2 = _project_rq1_rq2(
        inputs["family"],
        inputs["population"],
        rq12_stats,
        references,
        inputs["result_semantics"],
    )
    rq3 = _project_rq3(
        inputs["stability"],
        rq3_population,
        rq3_stats,
        references["05_rq3_stability_results.csv"],
    )
    task_to_family = {
        str(row["task_id"]): str(row["family_id"])
        for _, row in inputs["dataset_index"].iterrows()
    }
    rq4 = _project_rq4(
        paths.root,
        paths.package_root,
        inputs["correction_manifest"],
        task_to_family,
        inputs["coverage"],
        references["06_rq4_results.csv"],
    )
    end_to_end = _project_end_to_end(
        inputs["end_to_end"],
        references["08_end_to_end_results.csv"],
    )
    return {
        "03_rq1_distortion_results.csv": rq1,
        "04_rq2_decision_results.csv": rq2,
        "05_rq3_stability_results.csv": rq3,
        "06_rq4_results.csv": rq4,
        "08_end_to_end_results.csv": end_to_end,
    }


def _comparison_tolerances(package_root: Path) -> dict[str, Any]:
    path = package_root / "configs" / "reproduction_tolerances.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    prediction_guard = json.loads(
        (package_root / "configs" / "prediction_guard.json").read_text(
            encoding="utf-8"
        )
    )
    warning_tolerance = float(
        prediction_guard["early_guard"][
            "warning_max_absolute_difference"
        ]
    )
    if not math.isfinite(warning_tolerance) or warning_tolerance <= 0.0:
        raise ConfigError(
            "prediction_guard warning_max_absolute_difference must be "
            "finite and positive"
        )
    return {
        "absolute": float(data["numeric"]["absolute"]),
        "relative": float(data["numeric"]["relative"]),
        "model_reduction_warning_max_absolute_difference": warning_tolerance,
    }


def _compare_table(
    filename: str,
    candidate: pd.DataFrame,
    reference: pd.DataFrame,
    *,
    absolute_tolerance: float,
    relative_tolerance: float,
    model_reduction_warning_tolerance: float | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    issues: list[dict[str, Any]] = []
    schema_exact = list(candidate.columns) == list(reference.columns)
    candidate_ids = set(candidate["result_id"])
    reference_ids = set(reference["result_id"])
    row_identity_exact = candidate_ids == reference_ids
    if schema_exact and not row_identity_exact and record_only():
        return _compare_common_rows(
            filename,
            candidate,
            reference,
            absolute_tolerance=absolute_tolerance,
            relative_tolerance=relative_tolerance,
            model_reduction_warning_tolerance=(
                model_reduction_warning_tolerance
            ),
        )
    if not schema_exact or not row_identity_exact:
        return (
            {
                "status": "FAIL",
                "schema_exact": schema_exact,
                "row_identity_exact": row_identity_exact,
                "candidate_rows": int(len(candidate)),
                "reference_rows": int(len(reference)),
                "missing_result_ids": int(
                    len(reference_ids - candidate_ids)
                ),
                "extra_result_ids": int(
                    len(candidate_ids - reference_ids)
                ),
                "mismatch_cells": None,
            },
            issues,
        )
    left = candidate.set_index("result_id").loc[
        reference["result_id"]
    ]
    right = reference.set_index("result_id")
    max_numeric_delta = 0.0
    null_mismatches = 0
    exact_mismatches = 0
    numeric_mismatches = 0
    numeric_warning_cells = 0
    strict_numeric_mismatches = 0
    for column in reference.columns:
        if column == "result_id":
            continue
        ref = right[column]
        cand = left[column]
        null_diff = ref.isna() != cand.isna()
        for result_id in ref.index[null_diff]:
            null_mismatches += 1
            issues.append(
                {
                    "severity": "FAILURE",
                    "table": filename,
                    "result_id": result_id,
                    "column": column,
                    "mismatch_type": "null_structure",
                    "reference": ref.loc[result_id],
                    "candidate": cand.loc[result_id],
                    "absolute_difference": None,
                    "allowed_tolerance": 0.0,
                    "rule": "exact_null_structure",
                }
            )
        valid = ~(ref.isna() | cand.isna())
        if not valid.any():
            continue
        numeric = (
            pd.api.types.is_numeric_dtype(ref)
            and not pd.api.types.is_bool_dtype(ref)
        )
        if numeric:
            ref_values = pd.to_numeric(ref[valid], errors="coerce")
            cand_values = pd.to_numeric(cand[valid], errors="coerce")
            differences = (cand_values - ref_values).abs()
            max_numeric_delta = max(
                max_numeric_delta,
                float(differences.max()) if len(differences) else 0.0,
            )
            if column in EXACT_INTEGER_COLUMNS:
                allowed = pd.Series(
                    0.0,
                    index=differences.index,
                )
            else:
                allowed = (
                    absolute_tolerance
                    + relative_tolerance * ref_values.abs()
                )
            failed = differences > allowed
            strict_numeric_mismatches += int(failed.sum())
            for result_id in differences.index[failed]:
                difference = float(differences.loc[result_id])
                is_registered_warning = (
                    column not in EXACT_INTEGER_COLUMNS
                    and model_reduction_warning_tolerance is not None
                    and difference
                    <= model_reduction_warning_tolerance
                )
                if is_registered_warning:
                    numeric_warning_cells += 1
                else:
                    numeric_mismatches += 1
                issues.append(
                    {
                        "severity": (
                            "WARNING"
                            if is_registered_warning
                            else "FAILURE"
                        ),
                        "table": filename,
                        "result_id": result_id,
                        "column": column,
                        "mismatch_type": "numeric",
                        "reference": ref.loc[result_id],
                        "candidate": cand.loc[result_id],
                        "absolute_difference": difference,
                        "allowed_tolerance": (
                            model_reduction_warning_tolerance
                            if is_registered_warning
                            else float(allowed.loc[result_id])
                        ),
                        "rule": (
                            "registered_model_reduction_warning"
                            if is_registered_warning
                            else "numeric_tolerance_exceeded"
                        ),
                    }
                )
        else:
            equal = (
                ref[valid].astype(str).to_numpy()
                == cand[valid].astype(str).to_numpy()
            )
            failed_ids = ref[valid].index[~equal]
            for result_id in failed_ids:
                exact_mismatches += 1
                issues.append(
                    {
                        "severity": "FAILURE",
                        "table": filename,
                        "result_id": result_id,
                        "column": column,
                        "mismatch_type": "exact",
                        "reference": ref.loc[result_id],
                        "candidate": cand.loc[result_id],
                        "absolute_difference": None,
                        "allowed_tolerance": 0.0,
                        "rule": "exact_value",
                    }
                )
    hard_mismatches = [
        issue for issue in issues if issue["severity"] == "FAILURE"
    ]
    status = "PASS" if not hard_mismatches else "FAIL"
    return (
        {
            "status": status,
            "schema_exact": schema_exact,
            "row_identity_exact": row_identity_exact,
            "candidate_rows": int(len(candidate)),
            "reference_rows": int(len(reference)),
            "missing_result_ids": 0,
            "extra_result_ids": 0,
            "null_structure_mismatches": null_mismatches,
            "exact_mismatches": exact_mismatches,
            "numeric_mismatches": numeric_mismatches,
            "strict_numeric_mismatches": strict_numeric_mismatches,
            "mismatch_cells": int(len(hard_mismatches)),
            "warning_cells": numeric_warning_cells,
            "null_structure_warning_cells": 0,
            "exact_warning_cells": 0,
            "numeric_warning_cells": numeric_warning_cells,
            "maximum_numeric_difference": max_numeric_delta,
        },
        issues,
    )


def _compare_common_rows(
    filename: str,
    candidate: pd.DataFrame,
    reference: pd.DataFrame,
    *,
    absolute_tolerance: float,
    relative_tolerance: float,
    model_reduction_warning_tolerance: float | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Record-only mode: compare the rows present on both sides.

    The table still fails (its row set differs from the submitted one), but
    every cell of the matching rows is compared and each missing or new row
    is listed as an issue.
    """

    candidate_ids = set(candidate["result_id"])
    reference_ids = set(reference["result_id"])
    common = candidate_ids & reference_ids
    report, issues = _compare_table(
        filename,
        candidate[candidate["result_id"].isin(common)],
        reference[reference["result_id"].isin(common)],
        absolute_tolerance=absolute_tolerance,
        relative_tolerance=relative_tolerance,
        model_reduction_warning_tolerance=model_reduction_warning_tolerance,
    )
    missing = sorted(reference_ids - candidate_ids, key=str)
    extra = sorted(candidate_ids - reference_ids, key=str)
    for result_id, mismatch_type in [
        *((value, "row_missing_from_run") for value in missing),
        *((value, "row_not_in_submitted_results") for value in extra),
    ]:
        issues.append(
            {
                "severity": "FAILURE",
                "table": filename,
                "result_id": result_id,
                "column": None,
                "mismatch_type": mismatch_type,
                "reference": None,
                "candidate": None,
                "absolute_difference": None,
                "allowed_tolerance": 0.0,
                "rule": "exact_result_identity",
            }
        )
    report.update(
        {
            "status": "FAIL",
            "row_identity_exact": False,
            "candidate_rows": int(len(candidate)),
            "reference_rows": int(len(reference)),
            "missing_result_ids": int(len(missing)),
            "extra_result_ids": int(len(extra)),
            "compared_common_rows": int(len(common)),
            "mismatch_cells": int(
                sum(issue["severity"] == "FAILURE" for issue in issues)
            ),
        }
    )
    return report, issues


def verify_paper_results(
    root: str | Path,
    package_root: str | Path,
) -> dict[str, Any]:
    paths = default_paper_result_paths(root, package_root)
    paths.output_root.mkdir(parents=True, exist_ok=True)
    _ROW_COVERAGE_DIFFERENCES.clear()
    references = _load_reference_tables(paths.reference_archive)
    candidates = build_paper_results(paths.root, paths.package_root)
    tolerances = _comparison_tolerances(paths.package_root)
    table_reports: dict[str, Any] = {}
    mismatch_rows: list[dict[str, Any]] = []
    warning_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    for filename in REFERENCE_FILES:
        candidate = candidates[filename]
        output_path = paths.output_root / filename
        candidate.to_csv(output_path, index=False, lineterminator="\n")
        atomic_write_parquet(
            output_path.with_suffix(".parquet"),
            candidate,
        )
        table_report, issues = _compare_table(
            filename,
            candidate,
            references[filename],
            absolute_tolerance=tolerances["absolute"],
            relative_tolerance=tolerances["relative"],
            model_reduction_warning_tolerance=tolerances[
                "model_reduction_warning_max_absolute_difference"
            ],
        )
        table_reports[filename] = table_report
        mismatch_rows.extend(
            issue for issue in issues if issue["severity"] == "FAILURE"
        )
        warning_rows.extend(
            issue for issue in issues if issue["severity"] == "WARNING"
        )
        manifest_rows.append(
            {
                "table": filename,
                "rows": int(len(candidate)),
                "columns": int(len(candidate.columns)),
                "csv_path": str(output_path.relative_to(paths.root)),
                "csv_sha256": sha256_file(output_path),
                "parquet_path": str(
                    output_path.with_suffix(".parquet").relative_to(
                        paths.root
                    )
                ),
                "parquet_sha256": sha256_file(
                    output_path.with_suffix(".parquet")
                ),
                "comparison_status": table_report["status"],
            }
        )
    issue_columns = [
        "severity",
        "table",
        "result_id",
        "column",
        "mismatch_type",
        "reference",
        "candidate",
        "absolute_difference",
        "allowed_tolerance",
        "rule",
    ]
    mismatch_frame = pd.DataFrame(
        mismatch_rows,
        columns=issue_columns,
    )
    warning_frame = pd.DataFrame(
        warning_rows,
        columns=issue_columns,
    )
    mismatch_frame.to_csv(
        paths.mismatch_path,
        index=False,
        lineterminator="\n",
    )
    warning_frame.to_csv(
        paths.warning_path,
        index=False,
        lineterminator="\n",
    )
    manifest = pd.DataFrame(manifest_rows)
    atomic_write_parquet(paths.manifest_path, manifest)
    expected_rows = all(
        len(candidates[name]) == PAPER_RESULT_ROWS[name]
        for name in REFERENCE_FILES
    )
    all_tables_pass = all(
        value["status"] == "PASS"
        for value in table_reports.values()
    )
    checks = {
        "submitted_row_counts_exact": expected_rows,
        "all_result_ids_exact": all(
            value["row_identity_exact"]
            for value in table_reports.values()
        ),
        "all_schemas_exact": all(
            value["schema_exact"]
            for value in table_reports.values()
        ),
        "null_structure_within_registered_tolerance": all(
            value.get("null_structure_mismatches", 1) == 0
            for value in table_reports.values()
        ),
        "finite_values_within_tolerance": all(
            value.get("numeric_mismatches", 1) == 0
            for value in table_reports.values()
        ),
        "status_eligibility_decisions_within_registered_tolerance": all(
            value.get("exact_mismatches", 1) == 0
            for value in table_reports.values()
        ),
        "all_tables_pass": all_tables_pass,
    }
    warning_count = int(len(warning_frame))
    report = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "paper_reproduction_status": (
            "PASS" if all(checks.values()) else "FAIL"
        ),
        "outcome": (
            "FAIL"
            if not all(checks.values())
            else "PASS_WITH_NUMERICAL_WARNINGS"
            if warning_count
            else "PASS"
        ),
        "generated_at_utc": _utc_now(),
        "cache_version": PAPER_RESULT_VERSION,
        "reference_archive": str(paths.reference_archive),
        "reference_archive_sha256": sha256_file(
            paths.reference_archive
        ),
        "comparison_key": "result_id",
        "tolerances": tolerances,
        "checks": checks,
        "counts": {
            "tables": len(REFERENCE_FILES),
            "candidate_rows": int(
                sum(len(value) for value in candidates.values())
            ),
            "reference_rows": int(
                sum(len(value) for value in references.values())
            ),
            "mismatch_cells": int(len(mismatch_frame)),
            "warning_cells": warning_count,
        },
        "warning_summary": {
            "status": "PRESENT" if warning_count else "NONE",
            "scope": (
                "Only finite numeric model-reduction differences above the "
                "strict identity tolerance and no greater than the registered "
                "warning boundary are warnings. Schema, result identity, "
                "null/non-finite structure, exact integers, statuses, "
                "eligibility, support, and decisions remain blocking."
            ),
        },
        "warnings": (
            [
                "stage14_registered_model_reduction_warning_cells="
                f"{warning_count}"
            ]
            if warning_count
            else []
        ),
        "tables": table_reports,
        "outputs": {
            "paper_results": str(paths.output_root),
            "mismatches": str(paths.mismatch_path),
            "warnings": str(paths.warning_path),
            "manifest": str(paths.manifest_path),
            "verification": str(paths.report_path),
        },
        "blockers": [
            name for name, passed in checks.items() if not passed
        ],
    }
    atomic_write_json(paths.report_path, report)
    if record_only():
        record_row_coverage(paths.root, list(_ROW_COVERAGE_DIFFERENCES))
        record_paper_results(paths.root, report)
    return report
