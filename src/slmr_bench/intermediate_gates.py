"""Early submitted-result numerical gates for Full reproduction.

These gates project completed scientific stages into the same semantic domains
that are later consumed by the submitted-paper comparison.  They never feed
reference values back into a scientific calculation; the reference archive is
used only after a stage has produced its outputs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import json

import numpy as np
import pandas as pd

from .config import ConfigError
from .hashing import sha256_file
from .io import atomic_write_json
from .paper_results import _correction_population, _load_reference_tables
from .registries import load_dataset_registry
from .stage_layout import derived_stage_root


from .submitted_value_checks import record_gate, record_only

INTERMEDIATE_GATE_VERSION = "submitted-intermediate-numerical-gates-v2"
RQ4_CORRECTION_ENDPOINT = "seven_method_correction_error_delta"
RQ4_KEYS = (
    "population",
    "policy_id",
    "budget",
    "metric_id",
    "correction_method_id",
    "endpoint",
)
RQ4_NUMERIC = ("effect", "error_delta", "ci_low", "ci_high")
RQ4_EXACT = (
    "practical_flag",
    "statistical_flag",
    "support_status",
    "primary_or_secondary",
    "analysis_tier",
    "main_eligible",
    "appendix_eligible",
)
RQ3_KEYS = ("family_id", "policy", "budget", "metric")
RQ3_NUMERIC = (
    "within_mask_variance",
    "between_split_variance",
    "variance_ratio",
    "winner_stability_across_masks",
    "winner_stability_across_splits",
)


def _json_scalar(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def _tolerances(package_root: Path) -> tuple[float, float]:
    contract = json.loads(
        (package_root / "configs" / "reproduction_tolerances.json").read_text(
            encoding="utf-8"
        )
    )
    numeric = contract["numeric"]
    return float(numeric["absolute"]), float(numeric["relative"])


def _model_reduction_warning_tolerance(package_root: Path) -> float:
    """Return the registered non-blocking model-reduction boundary.

    The cell-level prediction guard is the protocol-owned source for this
    boundary.  Downstream gates may downgrade *numeric-only* drift to a warning
    up to this value, but never downgrade key, schema, null, non-finite, or
    categorical/decision mismatches.
    """

    contract = json.loads(
        (package_root / "configs" / "prediction_guard.json").read_text(
            encoding="utf-8"
        )
    )
    value = float(
        contract["early_guard"]["warning_max_absolute_difference"]
    )
    if not np.isfinite(value) or value <= 0.0:
        raise ConfigError(
            "prediction_guard warning_max_absolute_difference must be "
            "finite and positive"
        )
    return value


def _compare_semantic_domain(
    actual: pd.DataFrame,
    expected: pd.DataFrame,
    *,
    keys: tuple[str, ...],
    numeric: tuple[str, ...],
    exact: tuple[str, ...] = (),
    absolute_tolerance: float,
    relative_tolerance: float,
    model_reduction_warning_tolerance: float | None = None,
) -> dict[str, Any]:
    required = set(keys) | set(numeric) | set(exact)
    missing_actual = sorted(required.difference(actual.columns))
    missing_expected = sorted(required.difference(expected.columns))
    if missing_actual or missing_expected:
        return {
            "status": "FAIL",
            "actual_rows": int(len(actual)),
            "expected_rows": int(len(expected)),
            "missing_actual_columns": missing_actual,
            "missing_expected_columns": missing_expected,
            "blockers": ["semantic_domain_schema_mismatch"],
        }

    key_columns = list(keys)
    left = actual.sort_values(key_columns, kind="mergesort").reset_index(drop=True)
    right = expected.sort_values(key_columns, kind="mergesort").reset_index(drop=True)
    left_keys = pd.MultiIndex.from_frame(left[key_columns])
    right_keys = pd.MultiIndex.from_frame(right[key_columns])
    duplicate_actual = int(left.duplicated(key_columns).sum())
    duplicate_expected = int(right.duplicated(key_columns).sum())
    missing_keys = int(len(right_keys.difference(left_keys)))
    extra_keys = int(len(left_keys.difference(right_keys)))
    report: dict[str, Any] = {
        "actual_rows": int(len(left)),
        "expected_rows": int(len(right)),
        "duplicate_actual_keys": duplicate_actual,
        "duplicate_expected_keys": duplicate_expected,
        "missing_keys": missing_keys,
        "extra_keys": extra_keys,
        "columns": {},
        "blockers": [],
        "warnings": [],
        "mismatch_examples": [],
    }
    keys_exact = (
        len(left) == len(right)
        and duplicate_actual == 0
        and duplicate_expected == 0
        and missing_keys == 0
        and extra_keys == 0
    )
    if not keys_exact:
        report["status"] = "FAIL"
        report["blockers"] = ["semantic_key_domain_mismatch"]
        return report

    merged = left.merge(
        right,
        on=key_columns,
        how="inner",
        suffixes=("_actual", "_expected"),
        validate="one_to_one",
        sort=False,
    )
    for column in numeric:
        actual_values = pd.to_numeric(
            merged[f"{column}_actual"], errors="coerce"
        ).to_numpy(np.float64)
        expected_values = pd.to_numeric(
            merged[f"{column}_expected"], errors="coerce"
        ).to_numpy(np.float64)
        actual_null = np.isnan(actual_values)
        expected_null = np.isnan(expected_values)
        null_mismatches = int(np.count_nonzero(actual_null != expected_null))
        actual_finite = np.isfinite(actual_values)
        expected_finite = np.isfinite(expected_values)
        nonfinite_structure_mismatches = int(
            np.count_nonzero(actual_finite != expected_finite)
        )
        finite = actual_finite & expected_finite
        differences = np.abs(actual_values[finite] - expected_values[finite])
        within = np.isclose(
            actual_values[finite],
            expected_values[finite],
            atol=absolute_tolerance,
            rtol=relative_tolerance,
        )
        outside_mask = ~within
        outside = int(np.count_nonzero(outside_mask))
        if model_reduction_warning_tolerance is None:
            warning_mask = np.zeros_like(outside_mask, dtype=bool)
            blocking_mask = outside_mask
        else:
            if (
                not np.isfinite(model_reduction_warning_tolerance)
                or model_reduction_warning_tolerance <= 0.0
            ):
                raise ValueError(
                    "model_reduction_warning_tolerance must be finite and "
                    "positive"
                )
            warning_mask = outside_mask & (
                differences <= model_reduction_warning_tolerance
            )
            blocking_mask = outside_mask & ~warning_mask
        warning_cells = int(np.count_nonzero(warning_mask))
        blocking_cells = int(np.count_nonzero(blocking_mask))
        report["columns"][column] = {
            "null_mismatches": null_mismatches,
            "nonfinite_structure_mismatches": (
                nonfinite_structure_mismatches
            ),
            "finite_outside_registered_tolerance": outside,
            "finite_model_reduction_warning_cells": warning_cells,
            "finite_blocking_cells": blocking_cells,
            "finite_different_cells": int(np.count_nonzero(differences != 0.0)),
            "max_abs_diff": float(differences.max(initial=0.0)),
        }
        if null_mismatches:
            report["blockers"].append(f"{column}:null_mismatch={null_mismatches}")
        if nonfinite_structure_mismatches:
            report["blockers"].append(
                f"{column}:nonfinite_structure_mismatch="
                f"{nonfinite_structure_mismatches}"
            )
        if warning_cells:
            report["warnings"].append(
                f"{column}:model_reduction_warning={warning_cells}"
            )
        if blocking_cells:
            report["blockers"].append(
                f"{column}:outside_model_reduction_warning_tolerance="
                f"{blocking_cells}"
            )
        finite_indices = np.flatnonzero(finite)
        outside_indices = finite_indices[np.flatnonzero(outside_mask)]
        for row_index in outside_indices:
            if len(report["mismatch_examples"]) >= 20:
                break
            example = {
                key: _json_scalar(merged.iloc[int(row_index)][key])
                for key in key_columns
            }
            example.update(
                {
                    "column": column,
                    "actual": float(actual_values[int(row_index)]),
                    "expected": float(expected_values[int(row_index)]),
                    "absolute_difference": float(
                        abs(
                            actual_values[int(row_index)]
                            - expected_values[int(row_index)]
                        )
                    ),
                    "severity": (
                        "WARNING"
                        if model_reduction_warning_tolerance is not None
                        and abs(
                            actual_values[int(row_index)]
                            - expected_values[int(row_index)]
                        )
                        <= model_reduction_warning_tolerance
                        else "FAILURE"
                    ),
                }
            )
            report["mismatch_examples"].append(example)

    for column in exact:
        actual_values = merged[f"{column}_actual"].astype("string").fillna("<NULL>")
        expected_values = merged[f"{column}_expected"].astype("string").fillna("<NULL>")
        mismatches = int(actual_values.ne(expected_values).sum())
        report["columns"][column] = {"exact_mismatches": mismatches}
        if mismatches:
            report["blockers"].append(f"{column}:exact_mismatch={mismatches}")

    report["strict_numeric_identity"] = not any(
        detail.get("finite_outside_registered_tolerance", 0)
        for detail in report["columns"].values()
        if isinstance(detail, dict)
    )
    report["outcome"] = (
        "FAIL"
        if report["blockers"]
        else "PASS_WITH_NUMERICAL_WARNINGS"
        if report["warnings"]
        else "PASS"
    )
    report["status"] = "PASS" if not report["blockers"] else "FAIL"
    return report


def _rq4_correction_reference(reference: pd.DataFrame) -> pd.DataFrame:
    frame = reference[
        reference["endpoint"].astype(str).eq(RQ4_CORRECTION_ENDPOINT)
    ].copy()
    frame["correction_method_id"] = frame["correction_method_id"].replace(
        {"multiple_imputation_k5": "score_bin_expected_value"}
    )
    return frame


def _rq3_family_reference(
    reference: pd.DataFrame,
    candidate: pd.DataFrame,
) -> pd.DataFrame:
    family = reference[
        reference["aggregation_level"].astype(str).eq("family")
    ].copy()
    result = candidate[list(RQ3_KEYS)].drop_duplicates().copy()
    variance = family[family["endpoint"].eq("variance_decomposition")][
        [
            "family_id",
            "policy_id",
            "budget",
            "metric_id",
            "within_mask_variance",
            "between_split_variance",
            "effect",
        ]
    ].rename(
        columns={
            "policy_id": "policy",
            "metric_id": "metric",
            "effect": "variance_ratio",
        }
    )
    result = result.merge(
        variance,
        on=list(RQ3_KEYS),
        how="left",
        validate="one_to_one",
    )
    for endpoint, output in (
        (
            "auprc_winner_stability_across_masks",
            "winner_stability_across_masks",
        ),
        (
            "auprc_winner_stability_across_splits",
            "winner_stability_across_splits",
        ),
    ):
        values = family[family["endpoint"].eq(endpoint)][
            ["family_id", "policy_id", "budget", "metric_id", "effect"]
        ].rename(
            columns={
                "policy_id": "policy",
                "metric_id": "metric",
                "effect": output,
            }
        )
        result = result.merge(
            values,
            on=list(RQ3_KEYS),
            how="left",
            validate="one_to_one",
        )
    return result


def _gate_report(
    *,
    root_path: Path,
    stage_number: int,
    comparison: dict[str, Any],
    reference_archive: Path,
    output_path: Path,
    absolute_tolerance: float,
    relative_tolerance: float,
    model_reduction_warning_tolerance: float,
) -> dict[str, Any]:
    status = str(comparison["status"])
    report = {
        "status": status,
        "stage": f"{stage_number:02d}",
        "gate_version": INTERMEDIATE_GATE_VERSION,
        "purpose": "early_submitted_result_numerical_comparison",
        "registered_tolerances": {
            "strict_numeric_identity": {
                "absolute": absolute_tolerance,
                "relative": relative_tolerance,
            },
            "model_reduction_warning_max_absolute_difference": (
                model_reduction_warning_tolerance
            ),
        },
        "comparison": comparison,
        "checks": {
            "semantic_key_domain_exact": (
                comparison.get("missing_keys", 1) == 0
                and comparison.get("extra_keys", 1) == 0
                and comparison.get("duplicate_actual_keys", 1) == 0
                and comparison.get("duplicate_expected_keys", 1) == 0
            ),
            "submitted_values_within_registered_tolerance": status == "PASS",
            "strict_numeric_identity": bool(
                comparison.get("strict_numeric_identity", False)
            ),
        },
        "blockers": list(comparison.get("blockers", [])),
        "warnings": list(comparison.get("warnings", [])),
        "outcome": comparison.get("outcome", status),
        "counts": {
            "candidate_rows": int(comparison.get("actual_rows", 0)),
            "reference_rows": int(comparison.get("expected_rows", 0)),
        },
        "outputs": {
            "numerical_gate": str(output_path.relative_to(root_path))
        },
        "hashes": {"reference_archive": sha256_file(reference_archive)},
    }
    atomic_write_json(output_path, report)
    return report


def verify_stage09_submitted_values(
    root: str | Path,
    package_root: str | Path,
) -> dict[str, Any]:
    root_path = Path(root).resolve()
    package = Path(package_root).resolve()
    reference_archive = package / "reference" / "reference_results.zip"
    references = _load_reference_tables(reference_archive)
    manifest_path = (
        root_path
        / "setup"
        / "run"
        / "manifests"
        / "stage06_correction_manifest.parquet"
    )
    if not manifest_path.is_file():
        raise ConfigError(f"Stage 9 numerical gate input is missing: {manifest_path}")
    correction_manifest = pd.read_parquet(manifest_path)
    task_to_family = {
        spec.task_id: spec.family_id
        for spec in load_dataset_registry(package / "protocol")
    }
    candidate = _correction_population(
        root_path,
        package,
        correction_manifest,
        task_to_family,
    )
    expected = _rq4_correction_reference(references["06_rq4_results.csv"])
    absolute, relative = _tolerances(package)
    warning_tolerance = _model_reduction_warning_tolerance(package)
    comparison = _compare_semantic_domain(
        candidate,
        expected,
        keys=RQ4_KEYS,
        numeric=RQ4_NUMERIC,
        exact=RQ4_EXACT,
        absolute_tolerance=absolute,
        relative_tolerance=relative,
        model_reduction_warning_tolerance=warning_tolerance,
    )
    if record_only():
        record_gate(
            root_path,
            stage_number=9,
            candidate=candidate,
            expected=expected,
            keys=RQ4_KEYS,
            numeric=RQ4_NUMERIC,
            exact=RQ4_EXACT,
            comparison=comparison,
        )
    output_path = (
        root_path
        / "setup"
        / "run"
        / "verification"
        / "stage09_submitted_values.json"
    )
    return _gate_report(
        root_path=root_path,
        stage_number=9,
        comparison=comparison,
        reference_archive=reference_archive,
        output_path=output_path,
        absolute_tolerance=absolute,
        relative_tolerance=relative,
        model_reduction_warning_tolerance=warning_tolerance,
    )


def verify_stage10_submitted_values(
    root: str | Path,
    package_root: str | Path,
) -> dict[str, Any]:
    root_path = Path(root).resolve()
    package = Path(package_root).resolve()
    reference_archive = package / "reference" / "reference_results.zip"
    references = _load_reference_tables(reference_archive)
    stability_path = (
        derived_stage_root(root_path, 7)
        / "stability_cells"
        / "rq3_stability.parquet"
    )
    if not stability_path.is_file():
        raise ConfigError(f"Stage 10 numerical gate input is missing: {stability_path}")
    candidate = pd.read_parquet(stability_path)
    expected = _rq3_family_reference(
        references["05_rq3_stability_results.csv"],
        candidate,
    )
    absolute, relative = _tolerances(package)
    warning_tolerance = _model_reduction_warning_tolerance(package)
    comparison = _compare_semantic_domain(
        candidate,
        expected,
        keys=RQ3_KEYS,
        numeric=RQ3_NUMERIC,
        absolute_tolerance=absolute,
        relative_tolerance=relative,
        model_reduction_warning_tolerance=warning_tolerance,
    )
    if record_only():
        record_gate(
            root_path,
            stage_number=10,
            candidate=candidate,
            expected=expected,
            keys=RQ3_KEYS,
            numeric=RQ3_NUMERIC,
            comparison=comparison,
        )
    output_path = (
        root_path
        / "setup"
        / "run"
        / "verification"
        / "stage10_submitted_values.json"
    )
    return _gate_report(
        root_path=root_path,
        stage_number=10,
        comparison=comparison,
        reference_archive=reference_archive,
        output_path=output_path,
        absolute_tolerance=absolute,
        relative_tolerance=relative,
        model_reduction_warning_tolerance=warning_tolerance,
    )
