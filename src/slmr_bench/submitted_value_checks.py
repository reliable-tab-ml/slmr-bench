"""Switch and record for the checks that compare a run with the submitted values.

In enforce mode a Full run stops at the first check whose result differs from
the submitted values.  On other hardware, or with a changed input
configuration, that makes it impossible to see how far the differences reach.

The switch is read from the environment variable
``SLMR_SUBMITTED_VALUE_CHECKS``:

``enforce`` (default)
    The first failed check stops the run.  Nothing in this module writes a
    file.
``record``
    The four early submitted-value checks (prediction guard, the Stage 9 and
    Stage 10 numerical gates, and result-row coverage) do not stop the run.
    Their full comparison detail is written under
    ``setup/run/verification/submitted_value_checks/`` and summarised in
    ``setup/run/verification/submitted_value_check_record.json``.

Structural and environment checks are not affected by the switch.  The final
Stage 14 comparison still decides the status of the run; it already writes
every mismatching cell.  The switch does not enter the prediction cache key.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
import hashlib
import itertools
import json
import os

import numpy as np
import pandas as pd

from .config import ConfigError
from .edition import EDITION
from .io import atomic_write_json, atomic_write_parquet

ENVIRONMENT_VARIABLE = "SLMR_SUBMITTED_VALUE_CHECKS"
ENFORCE = "enforce"
RECORD = "record"
MODES = (ENFORCE, RECORD)
RECORD_VERSION = "submitted-value-check-record-v1"

# Checks covered by the switch, in execution order.  ``stage`` is the public
# Full-track stage number shown in the progress output.
CHECKS = (
    ("prediction_guard", 6, "models_and_predictions"),
    ("stage09_submitted_values", 9, "corrections"),
    ("stage10_submitted_values", 10, "intervals_and_stability"),
    ("result_row_coverage", 14, "submitted_paper_reproduction"),
    ("paper_results", 14, "submitted_paper_reproduction"),
)
_SEQUENCE = itertools.count()


def mode() -> str:
    """Return the configured mode; an unknown value is a configuration error."""

    value = os.environ.get(ENVIRONMENT_VARIABLE, ENFORCE).strip().lower()
    if value == "":
        return ENFORCE
    if value not in MODES:
        raise ConfigError(
            f"{ENVIRONMENT_VARIABLE} must be one of {list(MODES)}; "
            f"got {value!r}"
        )
    return value


def record_only() -> bool:
    return mode() == RECORD


def record_root(root: str | Path) -> Path:
    return (
        Path(root)
        / "setup"
        / "run"
        / "verification"
        / "submitted_value_checks"
    )


def record_path(root: str | Path) -> Path:
    return (
        Path(root)
        / "setup"
        / "run"
        / "verification"
        / "submitted_value_check_record.json"
    )


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def _json_scalar(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _safe_name(*parts: str) -> str:
    text = "__".join(str(part) for part in parts)
    return "".join(
        character if character.isalnum() or character in "-_." else "_"
        for character in text
    )


def _write_event(root: str | Path, check: str, payload: dict[str, Any]) -> Path:
    """Write one record file; names sort in the order the events happened."""

    stamp = _utc_now()
    directory = record_root(root) / "events"
    directory.mkdir(parents=True, exist_ok=True)
    name = (
        f"{stamp.replace(':', '').replace('-', '')}"
        f"-{os.getpid():08d}-{next(_SEQUENCE):06d}-{check}.json"
    )
    path = directory / name
    atomic_write_json(
        path,
        {
            "record_version": RECORD_VERSION,
            "check": check,
            "generated_at_utc": stamp,
            **payload,
        },
    )
    return path


# ------------------------------------------------------------------ A1
def record_prediction_cell(
    root: str | Path,
    *,
    task_id: str,
    split_id: str,
    model_id: str,
    source: str,
    guard: dict[str, Any],
) -> None:
    """Keep the whole prediction-guard comparison of one model cell.

    Enforce mode computes these values and does not keep them.  They are the
    direct measurement of a hardware (or input) difference at the prediction
    level.
    """

    directory = record_root(root) / "prediction_cells"
    directory.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        directory / (_safe_name(task_id, split_id, model_id) + ".json"),
        {
            "record_version": RECORD_VERSION,
            "check": "prediction_guard",
            "generated_at_utc": _utc_now(),
            "task_id": task_id,
            "split_id": split_id,
            "model_id": model_id,
            "source": source,
            "status": guard.get("status"),
            "would_stop_in_enforce_mode": bool(guard.get("fatal")),
            "max_absolute_difference": _json_scalar(
                guard.get("max_absolute_difference")
            ),
            "deployment_threshold": _json_scalar(
                guard.get("deployment_threshold")
            ),
            "expected_deployment_threshold": _json_scalar(
                guard.get("expected_deployment_threshold")
            ),
            "deployment_threshold_absolute_difference": _json_scalar(
                guard.get("deployment_threshold_absolute_difference")
            ),
            "warnings": list(guard.get("warnings", [])),
            "failures": list(guard.get("failures", [])),
            "metric_comparisons": [
                {key: _json_scalar(value) for key, value in row.items()}
                for row in guard.get("metric_comparisons", [])
            ],
        },
    )


def _prediction_cell_tables(
    root: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    directory = record_root(root) / "prediction_cells"
    cells: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    if directory.is_dir():
        for path in sorted(directory.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            identity = {
                "task_id": data["task_id"],
                "split_id": data["split_id"],
                "model_id": data["model_id"],
            }
            cells.append(
                {
                    **identity,
                    "source": data.get("source"),
                    "status": data.get("status"),
                    "would_stop_in_enforce_mode": bool(
                        data.get("would_stop_in_enforce_mode")
                    ),
                    "max_absolute_difference": data.get(
                        "max_absolute_difference"
                    ),
                    "deployment_threshold": data.get("deployment_threshold"),
                    "expected_deployment_threshold": data.get(
                        "expected_deployment_threshold"
                    ),
                    "deployment_threshold_absolute_difference": data.get(
                        "deployment_threshold_absolute_difference"
                    ),
                    "warning_count": len(data.get("warnings", [])),
                    "failure_count": len(data.get("failures", [])),
                    "first_failure": (data.get("failures") or [None])[0],
                    "generated_at_utc": data.get("generated_at_utc"),
                }
            )
            for row in data.get("metric_comparisons", []):
                metrics.append({**identity, **row})
    cell_frame = pd.DataFrame(
        cells,
        columns=[
            "task_id",
            "split_id",
            "model_id",
            "source",
            "status",
            "would_stop_in_enforce_mode",
            "max_absolute_difference",
            "deployment_threshold",
            "expected_deployment_threshold",
            "deployment_threshold_absolute_difference",
            "warning_count",
            "failure_count",
            "first_failure",
            "generated_at_utc",
        ],
    )
    metric_frame = pd.DataFrame(
        metrics,
        columns=[
            "task_id",
            "split_id",
            "model_id",
            "metric_id",
            "expected",
            "actual",
            "absolute_difference",
            "within_final_paper_tolerance",
        ],
    )
    return cell_frame, metric_frame


# ------------------------------------------------------------- A2, A3
def record_gate(
    root: str | Path,
    *,
    stage_number: int,
    candidate: pd.DataFrame,
    expected: pd.DataFrame,
    keys: Iterable[str],
    numeric: Iterable[str],
    exact: Iterable[str] = (),
    comparison: dict[str, Any],
) -> None:
    """Write every compared row of an intermediate numerical gate.

    The gate report itself keeps at most 20 examples.
    """

    key_columns = list(keys)
    value_columns = [
        column
        for column in [*numeric, *exact]
        if column in candidate.columns and column in expected.columns
    ]
    check = f"stage{stage_number:02d}_submitted_values"
    detail_path = record_root(root) / f"{check}_rows.parquet"
    detail_rows = 0
    detail_error = None
    try:
        left = candidate[key_columns + value_columns].copy()
        right = expected[key_columns + value_columns].copy()
        merged = left.merge(
            right,
            on=key_columns,
            how="outer",
            suffixes=("_actual", "_expected"),
            indicator="row_presence",
        )
        merged["row_presence"] = merged["row_presence"].astype(str).replace(
            {
                "both": "both",
                "left_only": "actual_only",
                "right_only": "expected_only",
            }
        )
        for column in numeric:
            if column not in value_columns:
                continue
            actual = pd.to_numeric(
                merged[f"{column}_actual"], errors="coerce"
            )
            reference = pd.to_numeric(
                merged[f"{column}_expected"], errors="coerce"
            )
            merged[f"{column}_absolute_difference"] = (
                actual - reference
            ).abs()
        for column in exact:
            if column not in value_columns:
                continue
            merged[f"{column}_actual"] = merged[f"{column}_actual"].astype(
                "string"
            )
            merged[f"{column}_expected"] = merged[
                f"{column}_expected"
            ].astype("string")
        detail_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_parquet(detail_path, merged)
        detail_rows = int(len(merged))
    except Exception as exc:  # the record must never stop the run
        detail_error = f"{type(exc).__name__}: {exc}"
    column_report = comparison.get("columns", {})
    maximum = max(
        (
            float(detail.get("max_abs_diff", 0.0))
            for detail in column_report.values()
            if isinstance(detail, dict)
        ),
        default=0.0,
    )
    _write_event(
        root,
        check,
        {
            "stage": stage_number,
            "status": comparison.get("status"),
            "outcome": comparison.get("outcome", comparison.get("status")),
            "would_stop_in_enforce_mode": comparison.get("status") != "PASS",
            "blockers": list(comparison.get("blockers", [])),
            "warnings": list(comparison.get("warnings", [])),
            "actual_rows": comparison.get("actual_rows"),
            "expected_rows": comparison.get("expected_rows"),
            "missing_keys": comparison.get("missing_keys"),
            "extra_keys": comparison.get("extra_keys"),
            "columns": column_report,
            "max_absolute_difference": maximum,
            "detail_table": (
                detail_path.relative_to(Path(root)).as_posix()
                if detail_error is None
                else None
            ),
            "detail_rows": detail_rows,
            "detail_error": detail_error,
        },
    )


# ------------------------------------------------------------------ A4
def record_row_coverage(
    root: str | Path,
    differences: list[dict[str, Any]],
) -> None:
    """Write the full list of result rows that are missing or new."""

    if not differences:
        return
    rows: list[dict[str, Any]] = []
    for index, difference in enumerate(differences):
        for presence in ("missing", "extra"):
            for item in difference.get(presence, []):
                rows.append(
                    {
                        "comparison_index": index,
                        "scope": difference.get("scope"),
                        "presence": (
                            "submitted_only"
                            if presence == "missing"
                            else "run_only"
                        ),
                        "result_id": item.get("result_id"),
                        "key_columns": json.dumps(
                            difference.get("keys", []), ensure_ascii=False
                        ),
                        "key_values": json.dumps(
                            {
                                key: _json_scalar(value)
                                for key, value in item.get(
                                    "values", {}
                                ).items()
                            },
                            ensure_ascii=False,
                            default=str,
                        ),
                    }
                )
    detail_path = record_root(root) / "result_row_coverage.parquet"
    detail_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(
        detail_path,
        pd.DataFrame(
            rows,
            columns=[
                "comparison_index",
                "scope",
                "presence",
                "result_id",
                "key_columns",
                "key_values",
            ],
        ),
    )
    _write_event(
        root,
        "result_row_coverage",
        {
            "stage": 14,
            "status": "FAIL",
            "would_stop_in_enforce_mode": True,
            "comparisons_with_differences": len(differences),
            "submitted_only_rows": sum(
                len(item.get("missing", [])) for item in differences
            ),
            "run_only_rows": sum(
                len(item.get("extra", [])) for item in differences
            ),
            "detail_table": detail_path.relative_to(Path(root)).as_posix(),
        },
    )


def temporary_result_id(semantic_key: str) -> str:
    """Identifier for a computed row that has no submitted counterpart."""

    digest = hashlib.sha256(semantic_key.encode("utf-8")).hexdigest()[:16]
    return f"UNMATCHED-{digest}"


# ------------------------------------------------------------------ A5
def record_paper_results(root: str | Path, report: dict[str, Any]) -> None:
    counts = report.get("counts", {})
    tables = report.get("tables", {})
    _write_event(
        root,
        "paper_results",
        {
            "stage": 14,
            "status": report.get("status"),
            "outcome": report.get("outcome"),
            "would_stop_in_enforce_mode": report.get("status") != "PASS",
            "mismatch_cells": counts.get("mismatch_cells"),
            "warning_cells": counts.get("warning_cells"),
            "blockers": list(report.get("blockers", [])),
            "tables": {
                name: {
                    "status": detail.get("status"),
                    "row_identity_exact": detail.get("row_identity_exact"),
                    "missing_result_ids": detail.get("missing_result_ids"),
                    "extra_result_ids": detail.get("extra_result_ids"),
                    "mismatch_cells": detail.get("mismatch_cells"),
                    "maximum_numeric_difference": detail.get(
                        "maximum_numeric_difference"
                    ),
                }
                for name, detail in tables.items()
            },
            "detail_table": report.get("outputs", {}).get("mismatches"),
        },
    )


# ------------------------------------------------------------- summary
def _verdict(would_stop: bool, warnings: int) -> str:
    return "STOP" if would_stop else "WARNING" if warnings else "PASS"


def summarize(root: str | Path) -> dict[str, Any]:
    """Collect everything recorded so far into one summary file.

    ``reference_verdict`` says what the same result means in enforce mode:
    PASS, WARNING, or STOP.  ``first_stop`` is the first check, in execution
    order, at which enforce mode would have stopped.
    """

    root_path = Path(root)
    summary: dict[str, Any] = {
        "schema_version": "1.0",
        "record_version": RECORD_VERSION,
        "edition": EDITION,
        "environment_variable": ENVIRONMENT_VARIABLE,
        "mode": mode(),
        "generated_at_utc": _utc_now(),
        "checks": [],
        "first_stop": None,
        "recorded_failures": 0,
        "outputs": {},
    }
    if not record_only():
        return summary

    checks: list[dict[str, Any]] = []
    cell_frame, metric_frame = _prediction_cell_tables(root_path)
    if not cell_frame.empty:
        base = record_root(root_path)
        cells_path = base / "prediction_guard_cells.parquet"
        metrics_path = base / "prediction_guard_metrics.parquet"
        atomic_write_parquet(cells_path, cell_frame)
        atomic_write_parquet(metrics_path, metric_frame)
        failed = cell_frame[cell_frame["would_stop_in_enforce_mode"]]
        warned = cell_frame[cell_frame["status"].eq("WARNING")]
        differences = pd.to_numeric(
            cell_frame["max_absolute_difference"], errors="coerce"
        )
        first = (
            failed.sort_values("generated_at_utc", kind="mergesort").iloc[0]
            if not failed.empty
            else None
        )
        checks.append(
            {
                "check": "prediction_guard",
                "stage": 6,
                "stage_name": "models_and_predictions",
                "reference_verdict": _verdict(
                    not failed.empty, int(len(warned))
                ),
                "compared": int(len(cell_frame)),
                "mismatches": int(len(failed)),
                "warnings": int(len(warned)),
                "max_absolute_difference": (
                    float(differences.max())
                    if differences.notna().any()
                    else None
                ),
                "first_mismatch": (
                    None
                    if first is None
                    else {
                        "task_id": str(first["task_id"]),
                        "split_id": str(first["split_id"]),
                        "model_id": str(first["model_id"]),
                        "detail": first["first_failure"],
                    }
                ),
                "detail_tables": [
                    cells_path.relative_to(root_path).as_posix(),
                    metrics_path.relative_to(root_path).as_posix(),
                ],
            }
        )

    events_root = record_root(root_path) / "events"
    latest: dict[str, dict[str, Any]] = {}
    if events_root.is_dir():
        for path in sorted(events_root.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            latest[str(data.get("check"))] = data
    for check, stage, stage_name in CHECKS:
        data = latest.get(check)
        if data is None:
            continue
        would_stop = bool(data.get("would_stop_in_enforce_mode"))
        if check == "paper_results":
            mismatches = data.get("mismatch_cells")
            warnings = data.get("warning_cells") or 0
        elif check == "result_row_coverage":
            mismatches = int(data.get("submitted_only_rows", 0)) + int(
                data.get("run_only_rows", 0)
            )
            warnings = 0
        else:
            mismatches = len(data.get("blockers", []))
            warnings = len(data.get("warnings", []))
        checks.append(
            {
                "check": check,
                "stage": stage,
                "stage_name": stage_name,
                "reference_verdict": _verdict(would_stop, int(warnings)),
                "compared": data.get("actual_rows"),
                "mismatches": mismatches,
                "warnings": int(warnings),
                "max_absolute_difference": data.get(
                    "max_absolute_difference"
                ),
                "first_mismatch": (
                    {"detail": (data.get("blockers") or [None])[0]}
                    if would_stop
                    else None
                ),
                "detail_tables": [
                    item for item in [data.get("detail_table")] if item
                ],
            }
        )

    order = {name: index for index, (name, _, _) in enumerate(CHECKS)}
    checks.sort(key=lambda item: order[item["check"]])
    summary["checks"] = checks
    stops = [item for item in checks if item["reference_verdict"] == "STOP"]
    # The final comparison is not an early stop: it decides the run status in
    # both modes.  ``recorded_failures`` counts only what enforce mode would
    # not have run past.
    early = [item for item in stops if item["check"] != "paper_results"]
    summary["recorded_failures"] = len(early)
    if stops:
        first = stops[0]
        summary["first_stop"] = {
            "check": first["check"],
            "stage": first["stage"],
            "stage_name": first["stage_name"],
            "where": first["first_mismatch"],
            "meaning": (
                "Enforce mode would have stopped here; "
                "later stages would not have run."
                if first["check"] != "paper_results"
                else "Only the final comparison differs; enforce mode reports "
                "the same failure at the same place."
            ),
        }
    summary["outputs"] = {
        "record": record_path(root_path).relative_to(root_path).as_posix(),
        "detail_root": record_root(root_path).relative_to(root_path).as_posix(),
    }
    record_path(root_path).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(record_path(root_path), summary)
    return summary


def summary_lines(summary: dict[str, Any]) -> list[str]:
    """Human-readable lines for the end of a run in record mode."""

    if summary.get("mode") != RECORD:
        return []
    lines = [
        "Submitted-value checks ran in record-only mode "
        f"({ENVIRONMENT_VARIABLE}={RECORD}); differences did not stop the run."
    ]
    failures = int(summary.get("recorded_failures", 0))
    first = summary.get("first_stop")
    if failures:
        lines.append(
            f"Recorded early failures: {failures} check(s). This run is NOT "
            "a pass against the submitted values."
        )
    else:
        lines.append("Recorded early failures: 0.")
    if first:
        lines.append(
            "First stop in enforce mode: stage "
            f"{first['stage']} {first['stage_name']} / {first['check']}."
        )
    record = summary.get("outputs", {}).get("record")
    if record:
        lines.append(f"Record: {record}")
    return lines
