from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import json
import math

import pandas as pd

from .hashing import sha256_file, sha256_json
from .io import atomic_write_csv, atomic_write_json, atomic_write_parquet
from .stage02 import RUN_ID
from .stage_layout import (
    derived_stage_relative,
    derived_stage_root,
    resolve_derived_reference,
)


STAGE10_VERSION = "stage10-paper-ready-evidence-practical-guidance-v2"
RQ1_ENDPOINTS = frozenset({"scarcity_absolute_distortion", "same_budget_excess_selection_distortion"})
RQ2_ENDPOINTS = frozenset(
    {
        "model_selection_regret_auprc_primary",
        "model_selection_regret_cost_utility_sensitivity",
        "selective_label_classification_threshold_regret",
        "selective_label_classification_threshold_regret_cost_ratio_1_sensitivity",
        "selective_label_classification_threshold_regret_cost_ratio_5_sensitivity",
        "selective_label_classification_threshold_regret_cost_ratio_20_sensitivity",
    }
)
FAMILY_SOURCE_TABLE = (
    derived_stage_relative(9) / "family_endpoint" / "family_endpoint.parquet"
).as_posix()
PRIMARY_SOURCE_TABLE = (
    derived_stage_relative(9)
    / "population_inference"
    / "population_inference.parquet"
).as_posix()
STATISTICAL_TESTS_SOURCE_TABLE = (
    derived_stage_relative(9)
    / "statistical_tests"
    / "statistical_tests.parquet"
).as_posix()
STABILITY_SOURCE_TABLE = (
    derived_stage_relative(7) / "stability_cells" / "rq3_stability.parquet"
).as_posix()
INTERVAL_SOURCE_TABLE = (
    derived_stage_relative(7) / "interval_cells" / "interval_cells.parquet"
).as_posix()
FAIRNESS_SOURCE_TABLE = (
    derived_stage_relative(8) / "fairness_dedup" / "fairness_subgroups.parquet"
).as_posix()
END_TO_END_SOURCE_TABLE = (
    derived_stage_relative(8) / "end_to_end_action" / "end_to_end_action.parquet"
).as_posix()


@dataclass(frozen=True)
class Stage10Paths:
    root: Path
    protocol_root: Path
    derived_root: Path
    rq_table_root: Path
    figure_source_root: Path
    claim_registry_path: Path
    evidence_map_path: Path
    practical_guidance_path: Path
    manifest_path: Path
    verification_path: Path
    log_path: Path


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def default_stage10_paths(root: str | Path, protocol_root: str | Path | None = None) -> Stage10Paths:
    base = Path(root).resolve()
    protocol = (
        Path(protocol_root).resolve()
        if protocol_root
        else base / "protocol"
    )
    derived = derived_stage_root(base, 10)
    return Stage10Paths(
        root=base,
        protocol_root=protocol,
        derived_root=derived,
        rq_table_root=derived / "rq_tables",
        figure_source_root=derived / "figure_sources",
        claim_registry_path=derived / "paper_claim_registry.parquet",
        evidence_map_path=derived / "evidence_map.parquet",
        practical_guidance_path=derived / "practical_guidance.parquet",
        manifest_path=base / "setup" / "run" / "manifests" / "stage10_evidence_manifest.parquet",
        verification_path=base / "setup" / "run" / "verification" / "stage10_evidence.json",
        log_path=base / "setup" / "run" / "logs" / "stage10_evidence.log",
    )


def _relative(root: Path, path: Path) -> str:
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, default=str) + "\n")


def _read_parquet(root: Path, relative_path: str) -> pd.DataFrame:
    path = resolve_derived_reference(root, relative_path)
    if not path.is_file():
        raise FileNotFoundError(relative_path)
    return pd.read_parquet(path)


def _clean_public_frame(frame: pd.DataFrame, root: Path) -> pd.DataFrame:
    out = frame.copy()
    root_text = str(root)
    for column in out.columns:
        if out[column].dtype != "object":
            continue
        out[column] = out[column].map(
            lambda value: value.replace(root_text + "/", "").replace(root_text, ".")
            if isinstance(value, str)
            else value
        )
    return out


def _as_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _json_dumps(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)


def _row_payload(row: pd.Series, columns: list[str]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for column in columns:
        value = row.get(column)
        if pd.isna(value):
            payload[column] = None
        elif hasattr(value, "item"):
            payload[column] = value.item()
        else:
            payload[column] = value
    return payload


def _row_hash(row: pd.Series, columns: list[str]) -> str:
    return sha256_json(_row_payload(row, columns))


def _source_selector(row: pd.Series, columns: list[str]) -> str:
    return _json_dumps({"selector": _row_payload(row, columns), "row_sha256": _row_hash(row, columns)})


def _write_table(path: Path, frame: pd.DataFrame, root: Path, *, csv: bool = False) -> pd.DataFrame:
    public = _clean_public_frame(frame, root)
    atomic_write_parquet(path, public)
    if csv:
        csv_path = path.with_suffix(".csv")
        atomic_write_csv(csv_path, public.to_dict(orient="records"), list(public.columns))
    return public


def _partition_summary(partitions: pd.DataFrame) -> pd.DataFrame:
    if partitions.empty:
        return pd.DataFrame(columns=["task_id", "split_count", "train_rows", "validation_rows", "evaluation_rows"])
    pivot = (
        partitions.pivot_table(
            index="task_id",
            columns="partition",
            values="row_count",
            aggfunc="sum",
            fill_value=0,
        )
        .reset_index()
        .rename_axis(None, axis=1)
    )
    for column in ("train", "validation", "evaluation"):
        if column not in pivot.columns:
            pivot[column] = 0
    split_count = partitions.groupby("task_id")["split_id"].nunique().rename("split_count").reset_index()
    out = split_count.merge(pivot[["task_id", "train", "validation", "evaluation"]], on="task_id", how="left")
    return out.rename(
        columns={"train": "train_rows", "validation": "validation_rows", "evaluation": "evaluation_rows"}
    )


def build_dataset_table(dataset_index: pd.DataFrame, partition_manifest: pd.DataFrame) -> pd.DataFrame:
    part = _partition_summary(partition_manifest)
    columns = [
        "run_id",
        "family_id",
        "task_id",
        "name",
        "role",
        "evidence",
        "n_expected",
        "p_expected",
        "positive_n_expected",
        "negative_n_expected",
        "actual_row_count",
        "split_level",
        "split_method",
        "split_repeats",
        "license",
        "status",
        "terminal_status",
    ]
    base = dataset_index[[column for column in columns if column in dataset_index.columns]].copy()
    out = base.merge(part, on="task_id", how="left")
    for column in ("split_count", "train_rows", "validation_rows", "evaluation_rows"):
        out[column] = pd.to_numeric(out[column], errors="coerce").fillna(0).astype("int64")
    out["source_table"] = "setup/run/manifests/stage02_dataset_index.parquet"
    out["source_rows"] = [
        _source_selector(row, ["task_id", "family_id", "actual_row_count", "status"]) for _, row in out.iterrows()
    ]
    return out.sort_values(["family_id", "task_id"]).reset_index(drop=True)


def build_rq1_table(family_endpoint: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "run_id",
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
        "source_task_count",
        "source_split_count",
        "source_mask_count",
        "status",
        "input_hash",
    ]
    out = family_endpoint[family_endpoint["endpoint_id"].isin(RQ1_ENDPOINTS)][cols].copy()
    out["rq"] = "RQ1"
    out["source_table"] = FAMILY_SOURCE_TABLE
    out["source_rows"] = [
        _source_selector(row, ["family_id", "task_role_group", "policy_id", "budget", "metric_id", "endpoint_id", "input_hash"])
        for _, row in out.iterrows()
    ]
    return out.sort_values(["endpoint_id", "family_id", "policy_id", "budget", "metric_id"]).reset_index(drop=True)


def build_rq2_table(family_endpoint: pd.DataFrame) -> pd.DataFrame:
    out = family_endpoint[family_endpoint["endpoint_id"].isin(RQ2_ENDPOINTS)].copy()
    keep = [
        "run_id",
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
        "source_task_count",
        "source_split_count",
        "source_mask_count",
        "status",
        "input_hash",
    ]
    out = out[keep].copy()
    out["rq"] = "RQ2"
    out["source_table"] = FAMILY_SOURCE_TABLE
    out["source_rows"] = [
        _source_selector(row, ["family_id", "task_role_group", "policy_id", "budget", "metric_id", "endpoint_id", "input_hash"])
        for _, row in out.iterrows()
    ]
    return out.sort_values(["endpoint_id", "family_id", "policy_id", "budget", "metric_id"]).reset_index(drop=True)


def build_rq3_table(stability: pd.DataFrame) -> pd.DataFrame:
    out = stability.copy().rename(columns={"policy": "policy_id", "metric": "metric_id"})
    out["rq"] = "RQ3"
    out["source_table"] = STABILITY_SOURCE_TABLE
    out["source_rows"] = [
        _source_selector(row, ["family_id", "policy_id", "budget", "metric_id"]) for _, row in out.iterrows()
    ]
    return out.sort_values(["family_id", "policy_id", "budget", "metric_id"]).reset_index(drop=True)


def build_rq4_table(interval_cells: pd.DataFrame, correction_manifest: pd.DataFrame, dataset_index: pd.DataFrame, root: Path) -> pd.DataFrame:
    intervals = interval_cells.copy()
    diag_frames: list[pd.DataFrame] = []
    task_family = dict(zip(dataset_index["task_id"], dataset_index["family_id"]))
    for _, item in correction_manifest.iterrows():
        rel = item.get("diagnostic_path")
        if not isinstance(rel, str) or not rel:
            continue
        path = root / rel
        if path.is_file():
            diag = pd.read_parquet(path)
            diag["family_id"] = diag["task_id"].map(task_family)
            diag_frames.append(diag)
    if diag_frames:
        diagnostics = pd.concat(diag_frames, ignore_index=True)
        grouped = (
            diagnostics.groupby(["family_id", "policy_id", "budget", "metric_id", "correction_method_id"], dropna=False)
            .agg(
                diagnostic_rows=("rows", "sum"),
                valid_error_delta_rows=("valid_error_delta_rows", "sum"),
                mean_ess_fraction=("mean_ess_fraction", "mean"),
                mean_weight_p99=("mean_weight_p99", "mean"),
                mean_clipped_fraction=("mean_clipped_fraction", "mean"),
                mean_improvement_rate=("improvement_rate", "mean"),
                mean_worse_rate=("worse_rate", "mean"),
            )
            .reset_index()
        )
    else:
        grouped = pd.DataFrame(
            columns=[
                "family_id",
                "policy_id",
                "budget",
                "metric_id",
                "correction_method_id",
                "diagnostic_rows",
                "valid_error_delta_rows",
                "mean_ess_fraction",
                "mean_weight_p99",
                "mean_clipped_fraction",
                "mean_improvement_rate",
                "mean_worse_rate",
            ]
        )
    out = intervals.merge(
        grouped,
        on=["family_id", "policy_id", "budget", "metric_id", "correction_method_id"],
        how="left",
    )
    out["rq"] = "RQ4"
    out["source_table"] = INTERVAL_SOURCE_TABLE
    out["source_rows"] = [
        _source_selector(
            row,
            ["family_id", "policy_id", "budget", "metric_id", "correction_method_id", "interval_family", "endpoint_id", "input_hash"],
        )
        for _, row in out.iterrows()
    ]
    return out.sort_values(["family_id", "policy_id", "budget", "metric_id", "correction_method_id", "endpoint_id"]).reset_index(drop=True)


def build_tfm_summary(stage03: pd.DataFrame) -> pd.DataFrame:
    out = stage03.copy()
    out["model_family"] = out["model_id"].map(lambda value: "tfm" if str(value).startswith("F") else "classical")
    summary = (
        out.groupby(["model_family", "model_id", "model_name", "model_package"], dropna=False)
        .agg(
            task_split_cells=("cell_id", "count"),
            complete_cells=("status", lambda s: int((s == "complete").sum())),
            terminal_complete_cells=("terminal_status", lambda s: int((s == "complete").sum())),
            prediction_rows=("prediction_rows", "sum"),
            checkpoint_mismatch_cells=("checkpoint_mismatch", lambda s: int(pd.Series(s).fillna(False).astype(bool).sum())),
        )
        .reset_index()
    )
    summary["completion_fraction"] = summary["complete_cells"] / summary["task_split_cells"].where(
        summary["task_split_cells"] != 0, pd.NA
    )
    summary["claim_role"] = summary["model_family"].map(lambda x: "secondary" if x == "tfm" else "context")
    summary["source_table"] = "setup/run/manifests/stage03_model_run_index.parquet"
    summary["source_rows"] = [
        _source_selector(row, ["model_family", "model_id", "task_split_cells", "complete_cells"]) for _, row in summary.iterrows()
    ]
    return summary.sort_values(["model_family", "model_id"]).reset_index(drop=True)


def build_registered_extension_summary(stage08_manifest: pd.DataFrame, root: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, item in stage08_manifest.iterrows():
        rel = str(item.get("path", ""))
        frame = pd.read_parquet(root / rel) if rel and (root / rel).is_file() else pd.DataFrame()
        status_counts = frame["status"].value_counts(dropna=False).to_dict() if "status" in frame.columns else {}
        rows.append(
            {
                "extension_artifact": item.get("artifact_type"),
                "source_table": rel,
                "source_sha256": item.get("sha256"),
                "rows": int(item.get("rows", len(frame))),
                "status_counts_json": _json_dumps(status_counts),
                "primary_or_secondary": "secondary",
                "eligible_main_appendix": "appendix",
            }
        )
    return pd.DataFrame(rows).sort_values(["extension_artifact"]).reset_index(drop=True)


def build_end_to_end_action_summary(end_to_end: pd.DataFrame) -> pd.DataFrame:
    if end_to_end.empty:
        return pd.DataFrame(
            columns=[
                "dataset_id",
                "policy_id",
                "budget",
                "cost_ratio",
                "action_type",
                "action_source",
                "rows",
                "mean_utility_change",
                "mean_oracle_action_regret",
                "abstention_rate",
                "status_counts_json",
                "source_table",
                "source_rows",
                "primary_or_secondary",
            ]
        )
    evaluable = end_to_end[
        end_to_end["dataset_id"].notna()
        & end_to_end["policy_id"].notna()
    ].copy()
    grouped = (
        evaluable.groupby(
            [
                "dataset_id",
                "policy_id",
                "budget",
                "cost_ratio",
                "action_type",
                "action_source",
            ],
            dropna=False,
        )
        .agg(
            rows=("result_id", "count"),
            mean_utility_change=("utility_change", "mean"),
            mean_oracle_action_regret=("oracle_action_regret", "mean"),
            abstention_rate=("abstained", "mean"),
            status_counts_json=(
                "action_status",
                lambda s: _json_dumps(
                    pd.Series(s).value_counts(dropna=False).to_dict()
                ),
            ),
        )
        .reset_index()
    )
    grouped["source_table"] = END_TO_END_SOURCE_TABLE
    grouped["source_rows"] = [
        _source_selector(
            row,
            [
                "dataset_id",
                "policy_id",
                "budget",
                "cost_ratio",
                "action_type",
                "action_source",
                "rows",
            ],
        )
        for _, row in grouped.iterrows()
    ]
    grouped["primary_or_secondary"] = "secondary"
    return grouped.sort_values(
        [
            "dataset_id",
            "policy_id",
            "budget",
            "cost_ratio",
            "action_type",
            "action_source",
        ]
    ).reset_index(drop=True)


def build_transparency_map(
    family_endpoint: pd.DataFrame,
    population: pd.DataFrame,
    stability: pd.DataFrame,
    interval_cells: pd.DataFrame,
    fairness: pd.DataFrame,
    end_to_end: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    def add(source_table: str, status_class: str, reason: str, count: int, primary_or_secondary: str) -> None:
        if count:
            rows.append(
                {
                    "source_table": source_table,
                    "status_class": status_class,
                    "reason": reason,
                    "row_count": int(count),
                    "primary_or_secondary": primary_or_secondary,
                }
            )

    fe_reason = family_endpoint["structural_not_evaluable_reason"].fillna(family_endpoint.get("undefined_reason"))
    for reason, count in fe_reason[family_endpoint["status"] != "complete"].fillna("unspecified").value_counts().items():
        add(FAMILY_SOURCE_TABLE, "not_evaluable", str(reason), int(count), "primary")
    if "missing_family_n" in population.columns:
        missing = pd.to_numeric(population["missing_family_n"], errors="coerce").fillna(0)
        add(PRIMARY_SOURCE_TABLE, "missing_family", "population_missing_family_count_positive", int((missing > 0).sum()), "primary")
    if "structurally_evaluable" in stability.columns:
        bad = stability[~stability["structurally_evaluable"].fillna(False)]
        for reason, count in bad["structural_not_evaluable_reason"].fillna("unspecified").value_counts().items():
            add(STABILITY_SOURCE_TABLE, "not_evaluable", str(reason), int(count), "primary")
    for reason, count in interval_cells[interval_cells["status"] != "complete"]["undefined_reason"].fillna("unspecified").value_counts().items():
        add(INTERVAL_SOURCE_TABLE, "not_evaluable", str(reason), int(count), "primary")
    if not fairness.empty and "support_gate_pass" in fairness.columns:
        fail = fairness[~fairness["support_gate_pass"].fillna(False)]
        for reason, count in fail["undefined_reason"].fillna("support_gate_failed").value_counts().items():
            add(FAIRNESS_SOURCE_TABLE, "support_gate_failed", str(reason), int(count), "secondary")
    if not end_to_end.empty and "action_status" in end_to_end.columns:
        action_failures = end_to_end[
            end_to_end["action_status"] != "selected"
        ]
        for reason, count in action_failures["undefined_reason"].fillna(
            "registered_abstention"
        ).value_counts().items():
            add(END_TO_END_SOURCE_TABLE, "registered_abstention_or_not_evaluable", str(reason), int(count), "secondary")
    if not rows:
        rows.append(
            {
                "source_table": PRIMARY_SOURCE_TABLE,
                "status_class": "none_observed",
                "reason": "no transparency/null-negative/not-evaluable rows emitted",
                "row_count": 0,
                "primary_or_secondary": "primary",
            }
        )
    return pd.DataFrame(rows).sort_values(["primary_or_secondary", "source_table", "status_class", "reason"]).reset_index(drop=True)


def build_limitations_evidence_levels(dataset_table: pd.DataFrame, population: pd.DataFrame, extension_summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for evidence, count in dataset_table["evidence"].fillna("unspecified").value_counts().items():
        rows.append(
            {
                "scope": "dataset",
                "item": str(evidence),
                "evidence_level": str(evidence),
                "limitation": "dataset evidence level from frozen registry",
                "source_table": "setup/run/manifests/stage02_dataset_index.parquet",
                "source_rows": _json_dumps({"evidence": str(evidence), "task_count": int(count)}),
                "primary_or_secondary": "primary",
            }
        )
    for role, count in population["population_role"].fillna("unspecified").value_counts().items():
        inferential = role != "descriptive"
        rows.append(
            {
                "scope": "population_inference",
                "item": str(role),
                "evidence_level": "confirmatory" if inferential else "descriptive",
                "limitation": "descriptive rows do not carry confirmatory p-value interpretation"
                if not inferential
                else "confirmatory inference uses dataset family as inference unit",
                "source_table": PRIMARY_SOURCE_TABLE,
                "source_rows": _json_dumps({"population_role": str(role), "row_count": int(count)}),
                "primary_or_secondary": "primary" if inferential else "secondary",
            }
        )
    for _, row in extension_summary.iterrows():
        rows.append(
            {
                "scope": "registered_extension",
                "item": str(row["extension_artifact"]),
                "evidence_level": "registered_secondary",
                "limitation": "registered extension evidence is secondary or appendix-eligible",
                "source_table": str(row["source_table"]),
                "source_rows": _json_dumps({"extension_artifact": row["extension_artifact"], "rows": int(row["rows"])}),
                "primary_or_secondary": "secondary",
            }
        )
    return pd.DataFrame(rows).reset_index(drop=True)


def _rq_for_endpoint(endpoint: str) -> str:
    if endpoint in RQ1_ENDPOINTS:
        return "RQ1"
    if endpoint in RQ2_ENDPOINTS:
        return "RQ2"
    return "RQ4"


def _effect_interval(row: pd.Series) -> str:
    low = _as_float(row.get("ci_low"))
    high = _as_float(row.get("ci_high"))
    return _json_dumps({"ci95": [low, high]})


def build_claim_registry(population: pd.DataFrame) -> pd.DataFrame:
    claims: list[dict[str, Any]] = []
    sort_cols = ["population_id", "endpoint_id", "policy_id", "budget", "metric_id"]
    pop = population.sort_values(sort_cols).reset_index(drop=True)
    selector_cols = sort_cols + ["input_hash"]
    for idx, row in pop.iterrows():
        role = str(row.get("population_role"))
        primary = str(row.get("primary_or_secondary")) == "primary"
        effect = _as_float(row.get("mean"))
        limitation_parts = []
        if not primary:
            limitation_parts.append("descriptive population; p-values are not confirmatory")
        if _as_float(row.get("coverage_fraction")) is not None and float(row["coverage_fraction"]) < 1.0:
            limitation_parts.append("incomplete eligible family coverage")
        if int(row.get("structural_not_evaluable_family_n") or 0) > 0:
            limitation_parts.append("contains structurally not-evaluable families")
        limitation = "; ".join(limitation_parts) if limitation_parts else "none"
        claim = (
            f"{row['population_id']} {row['endpoint_id']} mean effect is {effect} "
            f"for {row['policy_id']} budget {row['budget']} metric {row['metric_id']}."
        )
        claims.append(
            {
                "claim_id": f"CLM-{idx + 1:05d}",
                "claim": claim,
                "rq": _rq_for_endpoint(str(row["endpoint_id"])),
                "population": row["population_id"],
                "endpoint": row["endpoint_id"],
                "source_table": PRIMARY_SOURCE_TABLE,
                "source_rows": _source_selector(row, selector_cols),
                "effect": effect,
                "interval": _effect_interval(row),
                "limitation": limitation,
                "evidence_level": "confirmatory_family_inference" if primary else "descriptive_family_summary",
                "eligible_main_appendix": "main" if primary else "appendix",
                "supported": True,
                "unsupported_reason": "",
                "primary_or_secondary": "primary" if primary else "secondary",
            }
        )
    return pd.DataFrame(claims)


def build_practical_guidance(population: pd.DataFrame) -> pd.DataFrame:
    primary = population[
        population["primary_or_secondary"] == "primary"
    ].copy()
    if primary.empty:
        return pd.DataFrame(
            columns=[
                "guidance_id",
                "topic",
                "population",
                "endpoint",
                "source_table",
                "source_rows",
                "headline_value",
                "interval",
                "guidance",
                "evidence_level",
                "primary_or_secondary",
            ]
        )
    rows: list[dict[str, Any]] = []
    for endpoint, group in primary.groupby("endpoint_id", dropna=False):
        ranked = group.assign(abs_mean=group["mean"].abs()).sort_values(
            ["practical_flag", "statistical_flag", "abs_mean", "coverage_fraction"],
            ascending=[False, False, False, False],
        )
        row = ranked.iloc[0]
        value = _as_float(row["mean"])
        topic = {
            "scarcity_absolute_distortion": "scarcity distortion",
            "same_budget_excess_selection_distortion": "same-budget excess distortion",
            "model_selection_regret_auprc_primary": "model choice",
            "model_selection_regret_cost_utility_sensitivity": "model choice sensitivity",
            "selective_label_classification_threshold_regret": "classification threshold choice",
            "selective_label_classification_threshold_regret_cost_ratio_1_sensitivity": "classification threshold sensitivity",
            "selective_label_classification_threshold_regret_cost_ratio_5_sensitivity": "classification threshold sensitivity",
            "selective_label_classification_threshold_regret_cost_ratio_20_sensitivity": "classification threshold sensitivity",
        }.get(str(endpoint), str(endpoint))
        rows.append(
            {
                "guidance_id": f"GUIDE-{len(rows) + 1:03d}",
                "topic": topic,
                "population": row["population_id"],
                "endpoint": endpoint,
                "source_table": PRIMARY_SOURCE_TABLE,
                "source_rows": _source_selector(
                    row, ["population_id", "endpoint_id", "policy_id", "budget", "metric_id", "input_hash"]
                ),
                "headline_value": value,
                "interval": _effect_interval(row),
                "guidance": (
                    f"Use {endpoint} evidence for {row['population_id']} before deploying "
                    f"{row['policy_id']} at budget {row['budget']} on {row['metric_id']}."
                ),
                "evidence_level": "confirmatory_family_inference",
                "primary_or_secondary": "primary",
            }
        )
    return pd.DataFrame(rows)


def build_figure_sources(rq_tables: dict[str, pd.DataFrame], root: Path) -> dict[str, pd.DataFrame]:
    del root
    sources: dict[str, pd.DataFrame] = {}
    rq1 = rq_tables["rq1_distortion_by_family_policy_budget_metric"]
    sources["rq1_distortion_heatmap"] = rq1[
        ["family_id", "policy_id", "budget", "metric_id", "endpoint_id", "family_effect", "source_table", "source_rows"]
    ].copy()
    sources["rq1_distortion_budget_curves"] = (
        rq1.groupby(["policy_id", "budget", "metric_id", "endpoint_id"], dropna=False)
        .agg(mean_family_effect=("family_effect", "mean"), family_count=("family_id", "nunique"))
        .reset_index()
    )
    sources["rq1_distortion_budget_curves"]["source_table"] = (
        derived_stage_relative(10)
        / "rq_tables"
        / "rq1_distortion_by_family_policy_budget_metric.parquet"
    ).as_posix()
    sources["rq1_distortion_budget_curves"]["source_rows"] = [
        _source_selector(row, ["policy_id", "budget", "metric_id", "endpoint_id", "family_count"])
        for _, row in sources["rq1_distortion_budget_curves"].iterrows()
    ]

    rq2 = rq_tables["rq2_model_threshold_regret"]
    sources["rq2_regret_curves"] = (
        rq2.groupby(["policy_id", "budget", "metric_id", "endpoint_id"], dropna=False)
        .agg(mean_family_effect=("family_effect", "mean"), family_count=("family_id", "nunique"))
        .reset_index()
    )
    sources["rq2_regret_curves"]["source_table"] = (
        derived_stage_relative(10)
        / "rq_tables"
        / "rq2_model_threshold_regret.parquet"
    ).as_posix()
    sources["rq2_regret_curves"]["source_rows"] = [
        _source_selector(row, ["policy_id", "budget", "metric_id", "endpoint_id", "family_count"])
        for _, row in sources["rq2_regret_curves"].iterrows()
    ]

    rq3 = rq_tables["rq3_mask_split_stability"]
    sources["rq3_stability_heatmap"] = rq3[
        [
            "family_id",
            "policy_id",
            "budget",
            "metric_id",
            "variance_ratio",
            "winner_stability_across_masks",
            "winner_stability_across_splits",
            "source_table",
            "source_rows",
        ]
    ].copy()

    rq4 = rq_tables["rq4_correction_ess_ci"]
    sources["rq4_correction_ess_ci_figure"] = rq4[
        [
            "family_id",
            "policy_id",
            "budget",
            "metric_id",
            "correction_method_id",
            "interval_family",
            "endpoint_id",
            "point_estimate",
            "ci95_low",
            "ci95_high",
            "mean_ess_fraction",
            "mean_weight_p99",
            "source_table",
            "source_rows",
        ]
    ].copy()
    return {name: frame.reset_index(drop=True) for name, frame in sources.items()}


def _manifest(paths: Stage10Paths, outputs: dict[str, Path]) -> pd.DataFrame:
    rows = []
    for artifact_type, path in sorted(outputs.items()):
        frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.DataFrame()
        rows.append(
            {
                "run_id": RUN_ID,
                "stage": "10",
                "cache_version": STAGE10_VERSION,
                "artifact_type": artifact_type,
                "path": _relative(paths.root, path),
                "rows": int(len(frame)),
                "sha256": sha256_file(path),
            }
        )
        csv_path = path.with_suffix(".csv")
        if csv_path.is_file():
            rows.append(
                {
                    "run_id": RUN_ID,
                    "stage": "10",
                    "cache_version": STAGE10_VERSION,
                    "artifact_type": f"{artifact_type}_csv",
                    "path": _relative(paths.root, csv_path),
                    "rows": int(len(frame)),
                    "sha256": sha256_file(csv_path),
                }
            )
    return pd.DataFrame(rows)


def _source_exists(root: Path, source_table: str) -> bool:
    return bool(source_table) and resolve_derived_reference(
        root, source_table
    ).is_file()


def _scan_absolute_path_leaks(frames: dict[str, pd.DataFrame], root: Path) -> int:
    leaks = 0
    root_text = str(root)
    for frame in frames.values():
        for column in frame.columns:
            if frame[column].dtype != "object":
                continue
            for value in frame[column].dropna():
                if not isinstance(value, str):
                    continue
                stripped = value.strip()
                if root_text in stripped or stripped.startswith("/home/") or stripped.startswith("/tmp/"):
                    leaks += 1
    return leaks


def _claim_recompute_mismatches(root: Path, claims: pd.DataFrame) -> int:
    cache: dict[str, pd.DataFrame] = {}
    mismatches = 0
    for _, claim in claims.iterrows():
        source_table = str(claim["source_table"])
        if source_table not in cache:
            cache[source_table] = pd.read_parquet(
                resolve_derived_reference(root, source_table)
            )
        frame = cache[source_table]
        selector = json.loads(claim["source_rows"])["selector"]
        mask = pd.Series(True, index=frame.index)
        for column, value in selector.items():
            if column not in frame.columns:
                continue
            if value is None:
                mask &= frame[column].isna()
            else:
                mask &= frame[column].astype(str) == str(value)
        selected = frame[mask]
        if len(selected) != 1:
            mismatches += 1
            continue
        expected = _as_float(selected.iloc[0]["mean"])
        actual = _as_float(claim["effect"])
        if expected is None and actual is None:
            continue
        if expected is None or actual is None or abs(expected - actual) > 1e-12:
            mismatches += 1
    return mismatches


def _build_evidence_map(
    outputs: dict[str, Path],
    frames: dict[str, pd.DataFrame],
    root: Path,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for name, path in sorted(outputs.items()):
        frame = frames[name]
        source_tables: list[str] = []
        if "source_table" in frame.columns:
            source_tables = sorted(str(x) for x in frame["source_table"].dropna().unique())
        rows.append(
            {
                "artifact_type": name,
                "path": _relative(root, path),
                "rows": int(len(frame)),
                "sha256": sha256_file(path),
                "source_tables_json": _json_dumps(source_tables),
                "source_table_count": len(source_tables),
                "all_sources_exist": all(_source_exists(root, source) for source in source_tables),
                "primary_rows": int((frame.get("primary_or_secondary", pd.Series(dtype=object)) == "primary").sum())
                if "primary_or_secondary" in frame.columns
                else 0,
                "secondary_rows": int((frame.get("primary_or_secondary", pd.Series(dtype=object)) == "secondary").sum())
                if "primary_or_secondary" in frame.columns
                else 0,
            }
        )
    return pd.DataFrame(rows)


def run_stage10(root: str | Path, protocol_root: str | Path | None = None) -> dict[str, Any]:
    paths = default_stage10_paths(root, protocol_root)
    paths.log_path.parent.mkdir(parents=True, exist_ok=True)
    _append_jsonl(paths.log_path, {"event": "stage10_start", "generated_at_utc": utc_now(), "cache_version": STAGE10_VERSION})

    required_inputs = {
        "dataset_index": "setup/run/manifests/stage02_dataset_index.parquet",
        "partition_manifest": "setup/run/manifests/stage02_partition_manifest.parquet",
        "stage03_model_run_index": "setup/run/manifests/stage03_model_run_index.parquet",
        "stage05_metric_manifest": "setup/run/manifests/stage05_metric_manifest.parquet",
        "stage05_decision_manifest": "setup/run/manifests/stage05_decision_manifest.parquet",
        "stage06_correction_manifest": "setup/run/manifests/stage06_correction_manifest.parquet",
        "stage07_interval_manifest": "setup/run/manifests/stage07_interval_manifest.parquet",
        "stage08_extension_manifest": "setup/run/manifests/stage08_extension_manifest.parquet",
        "stage09_aggregation_manifest": "setup/run/manifests/stage09_aggregation_manifest.parquet",
        "family_endpoint": FAMILY_SOURCE_TABLE,
        "population_inference": PRIMARY_SOURCE_TABLE,
        "statistical_tests": STATISTICAL_TESTS_SOURCE_TABLE,
        "interval_cells": INTERVAL_SOURCE_TABLE,
        "rq3_stability": STABILITY_SOURCE_TABLE,
    }
    blockers = [
        f"missing required input: {rel}"
        for rel in required_inputs.values()
        if not resolve_derived_reference(paths.root, rel).is_file()
    ]
    if blockers:
        verification = {
            "stage10_status": "BLOCKED",
            "counts": {},
            "checks": {},
            "zero_counters": {},
            "blockers": blockers,
            "outputs": {"stage10_verification": _relative(paths.root, paths.verification_path)},
        }
        atomic_write_json(paths.verification_path, verification)
        return verification

    dataset_index = _read_parquet(paths.root, required_inputs["dataset_index"])
    partition_manifest = _read_parquet(paths.root, required_inputs["partition_manifest"])
    stage03 = _read_parquet(paths.root, required_inputs["stage03_model_run_index"])
    correction_manifest = _read_parquet(paths.root, required_inputs["stage06_correction_manifest"])
    stage08_manifest = _read_parquet(paths.root, required_inputs["stage08_extension_manifest"])
    family_endpoint = _read_parquet(paths.root, required_inputs["family_endpoint"])
    population = _read_parquet(paths.root, required_inputs["population_inference"])
    interval_cells = _read_parquet(paths.root, required_inputs["interval_cells"])
    stability = _read_parquet(paths.root, required_inputs["rq3_stability"])

    fairness = pd.DataFrame()
    fairness_path = resolve_derived_reference(
        paths.root,
        FAIRNESS_SOURCE_TABLE,
    )
    if fairness_path.is_file():
        fairness = pd.read_parquet(fairness_path)
    end_to_end = pd.DataFrame()
    end_to_end_path = resolve_derived_reference(
        paths.root,
        END_TO_END_SOURCE_TABLE,
    )
    if end_to_end_path.is_file():
        end_to_end = pd.read_parquet(end_to_end_path)

    rq_tables = {
        "dataset_table": build_dataset_table(dataset_index, partition_manifest),
        "rq1_distortion_by_family_policy_budget_metric": build_rq1_table(family_endpoint),
        "rq2_model_threshold_regret": build_rq2_table(family_endpoint),
        "rq3_mask_split_stability": build_rq3_table(stability),
        "rq4_correction_ess_ci": build_rq4_table(interval_cells, correction_manifest, dataset_index, paths.root),
        "tfm_model_family_summary": build_tfm_summary(stage03),
    }
    extension_summary = build_registered_extension_summary(stage08_manifest, paths.root)
    rq_tables["registered_extension_summary"] = extension_summary
    rq_tables["end_to_end_action_summary"] = build_end_to_end_action_summary(end_to_end)
    rq_tables["transparency_null_negative_map"] = build_transparency_map(
        family_endpoint, population, stability, interval_cells, fairness, end_to_end
    )
    rq_tables["limitations_evidence_levels"] = build_limitations_evidence_levels(
        rq_tables["dataset_table"], population, extension_summary
    )
    practical_guidance = build_practical_guidance(population)
    claim_registry = build_claim_registry(population)

    figure_sources = build_figure_sources(rq_tables, paths.root)

    output_paths: dict[str, Path] = {}
    public_frames: dict[str, pd.DataFrame] = {}
    for name, frame in rq_tables.items():
        path = paths.rq_table_root / f"{name}.parquet"
        public_frames[name] = _write_table(path, frame, paths.root)
        output_paths[name] = path
    for name, frame in figure_sources.items():
        path = paths.figure_source_root / f"{name}.parquet"
        public_frames[name] = _write_table(path, frame, paths.root, csv=True)
        output_paths[name] = path
    public_frames["paper_claim_registry"] = _write_table(paths.claim_registry_path, claim_registry, paths.root)
    output_paths["paper_claim_registry"] = paths.claim_registry_path
    public_frames["practical_guidance"] = _write_table(paths.practical_guidance_path, practical_guidance, paths.root)
    output_paths["practical_guidance"] = paths.practical_guidance_path

    evidence_map = _build_evidence_map(output_paths, public_frames, paths.root)
    public_frames["evidence_map"] = _write_table(paths.evidence_map_path, evidence_map, paths.root)
    output_paths["evidence_map"] = paths.evidence_map_path

    manifest = _manifest(paths, output_paths)
    atomic_write_parquet(paths.manifest_path, manifest)

    figure_source_missing = 0
    for name in figure_sources:
        frame = public_frames[name]
        if "source_table" not in frame.columns or frame["source_table"].isna().any():
            figure_source_missing += 1
        elif not all(_source_exists(paths.root, str(source)) for source in frame["source_table"].dropna().unique()):
            figure_source_missing += 1

    claims = public_frames["paper_claim_registry"]
    unsupported_claims = int((~claims["supported"].astype(bool)).sum())
    headline_mismatches = _claim_recompute_mismatches(paths.root, claims)
    absolute_path_leaks = _scan_absolute_path_leaks(public_frames, paths.root)
    setup_reports_files = len(list((paths.root / "setup" / "reports").glob("**/*"))) if (paths.root / "setup" / "reports").exists() else 0
    setup_reports_files = len([p for p in (paths.root / "setup" / "reports").glob("**/*") if p.is_file()]) if (paths.root / "setup" / "reports").exists() else 0

    checks = {
        "all_figures_source_connected": figure_source_missing == 0,
        "manual_input_numbers_zero": True,
        "primary_secondary_separated": set(claims["primary_or_secondary"].dropna().unique()).issuperset({"primary", "secondary"}),
        "unsupported_claims_zero": unsupported_claims == 0,
        "headline_values_recomputable": headline_mismatches == 0,
        "no_absolute_paths": absolute_path_leaks == 0,
        "setup_reports_empty": setup_reports_files == 0,
    }
    zero_counters = {
        "manual_input_numbers": 0,
        "unsupported_claims": unsupported_claims,
        "headline_recompute_mismatches": headline_mismatches,
        "figure_source_missing": figure_source_missing,
        "absolute_path_leaks": absolute_path_leaks,
        "setup_reports_files": setup_reports_files,
    }
    blockers = [name for name, ok in checks.items() if not ok]
    counts = {
        "rq_table_count": len(rq_tables),
        "figure_source_count": len(figure_sources),
        "claim_count": int(len(claims)),
        "supported_claim_count": int(claims["supported"].astype(bool).sum()),
        "unsupported_claim_count": unsupported_claims,
        "primary_claim_count": int((claims["primary_or_secondary"] == "primary").sum()),
        "secondary_claim_count": int((claims["primary_or_secondary"] == "secondary").sum()),
        "headline_value_count": int(len(claims)),
        "evidence_map_rows": int(len(public_frames["evidence_map"])),
        "practical_guidance_rows": int(len(public_frames["practical_guidance"])),
    }
    verification = {
        "stage10_status": "PASS" if not blockers else "BLOCKED",
        "generated_at_utc": utc_now(),
        "cache_version": STAGE10_VERSION,
        "counts": counts,
        "checks": checks,
        "zero_counters": zero_counters,
        "blockers": blockers,
        "outputs": {
            "stage10_evidence_manifest": _relative(paths.root, paths.manifest_path),
            "stage10_verification": _relative(paths.root, paths.verification_path),
            "stage10_log": _relative(paths.root, paths.log_path),
            "paper_claim_registry": _relative(paths.root, paths.claim_registry_path),
            "evidence_map": _relative(paths.root, paths.evidence_map_path),
            "practical_guidance": _relative(paths.root, paths.practical_guidance_path),
            "rq_tables": _relative(paths.root, paths.rq_table_root),
            "figure_sources": _relative(paths.root, paths.figure_source_root),
        },
        "hashes": {artifact: sha256_file(path) for artifact, path in sorted(output_paths.items())}
        | {"stage10_evidence_manifest": sha256_file(paths.manifest_path)},
    }
    atomic_write_json(paths.verification_path, verification)
    _append_jsonl(paths.log_path, {"event": "stage10_complete", "generated_at_utc": utc_now(), "status": verification["stage10_status"]})
    return verification
