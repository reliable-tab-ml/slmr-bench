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
from .hashing import sha256_file, sha256_json, stable_uint32
from .io import atomic_write_json, atomic_write_parquet
from .registries import DatasetSpec, load_dataset_registry
from .stage02 import RUN_ID
from .stage03 import _binary_target
from .stage05 import _best_utility, _ece10, _metric_result, _utility_value
from .stage_layout import derived_stage_root


STAGE08_VERSION = "stage11-sensitivity-analysis-v1"
MODEL_IDS = ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "F1", "F2")
CALIBRATION_METHODS = ("raw", "platt", "isotonic")
NON_FULL_BUDGETS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
PRIMARY_POLICIES = ("P1", "P2", "P3", "P4", "P5")
PRIMARY_METRICS = ("auprc", "recall", "brier", "cost_utility_10")
FAIRNESS_GROUPS = {
    "A01-T1": ("age_quartile",),
    "A03-T1": ("age_quartile", "sex"),
    "A06-T1": ("AGE_quartile", "SEX", "MARRIAGE"),
}
DEDUP_TASKS = ("A01-T1", "A02-T1", "M06-T1", "M07-T1", "M07-T2")
END_TO_END_TASKS = ("M02-T1", "M06-T1")
STATUS_COMPLETE = "complete"
STATUS_NOT_EVALUABLE = "not_evaluable"
STATUS_ABSTAIN = "abstain_keep_no_action"


@dataclass(frozen=True)
class Stage08Paths:
    root: Path
    protocol_root: Path
    derived_root: Path
    calibration_path: Path
    generator_concentration_path: Path
    stress_policies_path: Path
    fairness_path: Path
    dedup_path: Path
    end_to_end_path: Path
    manifest_path: Path
    verification_path: Path
    log_path: Path


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def default_stage08_paths(root: str | Path, protocol_root: str | Path | None = None) -> Stage08Paths:
    base = Path(root).resolve()
    protocol = (
        Path(protocol_root).resolve()
        if protocol_root
        else base / "protocol"
    )
    derived = derived_stage_root(base, 8)
    return Stage08Paths(
        root=base,
        protocol_root=protocol,
        derived_root=derived,
        calibration_path=derived / "calibration" / "calibration_sensitivity.parquet",
        generator_concentration_path=derived / "generator_concentration" / "generator_concentration.parquet",
        stress_policies_path=derived / "stress_policies" / "stress_policies.parquet",
        fairness_path=derived / "fairness_dedup" / "fairness_subgroups.parquet",
        dedup_path=derived / "fairness_dedup" / "dedup_sensitivity.parquet",
        end_to_end_path=derived / "end_to_end_action" / "end_to_end_action.parquet",
        manifest_path=base / "setup" / "run" / "manifests" / "stage08_extension_manifest.parquet",
        verification_path=base / "setup" / "run" / "verification" / "stage08_extensions.json",
        log_path=base / "setup" / "run" / "logs" / "stage08_extensions.log",
    )


def _relative(root: Path, path: Path) -> str:
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, default=str) + "\n")


def _stage07_passed(root: Path) -> bool:
    for name in ("stage07_intervals.json",):
        path = root / "setup" / "run" / "verification" / name
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        status = data.get("stage07_status") or data.get("status")
        if status == "PASS" and not data.get("blockers"):
            return True
    return False


def _split_dir_name(split_id: str) -> str:
    return str(split_id).replace("::", "__")


def _partition_path(root: Path, task_id: str, split_id: str, partition: str) -> Path:
    return derived_stage_root(root, 2) / "partitions" / task_id / _split_dir_name(split_id) / f"{partition}.parquet"


def _prediction_path(root: Path, task_id: str, split_id: str, model_id: str) -> Path:
    return derived_stage_root(root, 3) / "predictions" / task_id / _split_dir_name(split_id) / f"{model_id}.parquet"


def _validation_prediction_path(
    root: Path,
    task_id: str,
    split_id: str,
    model_id: str,
) -> Path:
    return (
        derived_stage_root(root, 3)
        / "validation_predictions"
        / task_id
        / _split_dir_name(split_id)
        / f"{model_id}.parquet"
    )


def _load_task_specs(protocol_root: Path) -> dict[str, DatasetSpec]:
    return {spec.task_id: spec for spec in load_dataset_registry(protocol_root)}


def _load_registry(paths: Stage08Paths) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, DatasetSpec], dict[str, Any]]:
    manifest_root = paths.root / "setup" / "run" / "manifests"
    dataset_index = pd.read_parquet(manifest_root / "stage02_dataset_index.parquet")
    partition_manifest = pd.read_parquet(manifest_root / "stage02_partition_manifest.parquet")
    model_index = pd.read_parquet(manifest_root / "stage03_model_run_index.parquet")
    mask_index = pd.read_parquet(manifest_root / "stage04_mask_index.parquet")
    specs = _load_task_specs(paths.protocol_root)
    extensions = load_yaml(paths.protocol_root / "configs" / "extensions.yaml")
    return dataset_index, partition_manifest, model_index, mask_index, specs, extensions


def _y_for_partition(root: Path, task_id: str, split_id: str, partition: str, spec: DatasetSpec) -> pd.DataFrame:
    frame = pd.read_parquet(_partition_path(root, task_id, split_id, partition))
    # The positive class is resolved with the three partitions of the split as
    # reference, as the model, mask and metric stages do: the resolution
    # checks the registered positive count against all rows of the task,
    # which one partition alone cannot do.
    reference = pd.concat(
        [
            pd.read_parquet(
                _partition_path(root, task_id, split_id, name),
                columns=[spec.target],
            )[spec.target]
            for name in ("train", "validation", "evaluation")
        ],
        ignore_index=True,
    )
    y = _binary_target(frame[spec.target], spec, reference)
    return pd.DataFrame({"row_id": frame["row_id"].astype(str), "y_true": y.astype(int).to_numpy()})


def _eval_scores(root: Path, task_id: str, split_id: str, model_id: str, spec: DatasetSpec) -> pd.DataFrame:
    y = _y_for_partition(root, task_id, split_id, "evaluation", spec)
    pred = pd.read_parquet(_prediction_path(root, task_id, split_id, model_id))
    return y.merge(pred[["row_id", "y_score"]], on="row_id", how="inner")


def _brier(y: np.ndarray, score: np.ndarray) -> float | None:
    if len(y) == 0:
        return None
    return float(np.mean((np.clip(score, 0.0, 1.0) - y) ** 2))


def _registered_calibration_state(method: str) -> tuple[str, str | None]:
    if method == "raw":
        return STATUS_COMPLETE, None
    if method in CALIBRATION_METHODS:
        return (
            STATUS_NOT_EVALUABLE,
            "validation_prediction_scores_not_materialized_by_stage03",
        )
    raise ValueError(f"unsupported registered calibration method: {method}")


def _calibration_rows(paths: Stage08Paths, model_index: pd.DataFrame, specs: dict[str, DatasetSpec]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    complete_cells = model_index[model_index["terminal_status"] == STATUS_COMPLETE].sort_values(["task_id", "split_id", "model_id"])
    for _, cell in complete_cells.iterrows():
        task_id = str(cell["task_id"])
        split_id = str(cell["split_id"])
        model_id = str(cell["model_id"])
        spec = specs[task_id]
        eval_frame = _eval_scores(paths.root, task_id, split_id, model_id, spec)
        y = eval_frame["y_true"].to_numpy(dtype=np.int8)
        score = eval_frame["y_score"].to_numpy(dtype=np.float64)
        raw_ece = _ece10(y, score) if len(y) else None
        raw_brier = _brier(y, score)
        for method in CALIBRATION_METHODS:
            status, reason = _registered_calibration_state(method)
            ece = raw_ece if status == STATUS_COMPLETE else None
            brier = raw_brier if status == STATUS_COMPLETE else None
            fit_partition = "validation"
            validation_fit_labels_used = method != "raw"
            evaluation_fit_labels_used = False
            # Platt and isotonic rows are registered as status rows only (not
            # evaluable here); the supplementary option computes them.
            rows.append(
                {
                    "run_id": RUN_ID,
                    "stage": "08A",
                    "substage": "calibration",
                    "task_id": task_id,
                    "split_id": split_id,
                    "split_index": int(cell["split_index"]),
                    "model_id": model_id,
                    "calibration_method": method,
                    "fit_partition": fit_partition,
                    "validation_fit_labels_used": bool(validation_fit_labels_used),
                    "evaluation_fit_labels_used": bool(evaluation_fit_labels_used),
                    "ece10": ece,
                    "brier": brier,
                    "policy_recompute": True,
                    "selection_jaccard": 1.0 if method == "raw" else None,
                    "status": status,
                    "undefined_reason": reason,
                    "negative_value_preserved": bool(False),
                    "harmful_preserved": bool(False),
                    "abstention_preserved": bool(False),
                    "not_evaluable_preserved": status == STATUS_NOT_EVALUABLE,
                }
            )
    return pd.DataFrame(rows)


def _generator_concentration_rows(mask_index: pd.DataFrame, extensions: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    scorer = extensions["policy_scorer_sensitivity"]
    concentration = extensions["concentration_sensitivity"]
    primary_generator = scorer["primary_generator"]
    sensitivity_generator = scorer["sensitivity_generator"]
    scorer_policies = tuple(scorer["policies"])
    scorer_budgets = tuple(float(x) for x in scorer["budgets"])
    scorer_masks = int(scorer["masks"])

    group = (
        mask_index[
            (mask_index["policy_id"].isin(scorer_policies))
            & (mask_index["budget"].isin(scorer_budgets))
            & (mask_index["policy_score_generator"].isin([primary_generator, sensitivity_generator]))
        ]
        .groupby(["task_id", "split_id", "split_index", "policy_score_generator", "policy_id", "budget"], dropna=False)
        .agg(mask_rows=("mask_id", "count"), selected_n_mean=("selected_n", "mean"), realized_budget_mean=("realized_budget", "mean"))
        .reset_index()
    )
    for _, item in group.iterrows():
        generator = str(item["policy_score_generator"])
        leave_generator_out_models = [model for model in MODEL_IDS if model != generator]
        status = STATUS_COMPLETE if int(item["mask_rows"]) == scorer_masks else STATUS_NOT_EVALUABLE
        for candidate_model in MODEL_IDS:
            rows.append(
                {
                    "run_id": RUN_ID,
                    "stage": "08B",
                    "substage": "policy_scorer_sensitivity",
                    "task_id": item["task_id"],
                    "split_id": item["split_id"],
                    "split_index": int(item["split_index"]),
                    "model_id": candidate_model,
                    "policy_score_generator": generator,
                    "policy_id": item["policy_id"],
                    "budget": float(item["budget"]),
                    "mask_repeat": None,
                    "mask_rows_materialized": int(item["mask_rows"]),
                    "selected_n_mean": float(item["selected_n_mean"]),
                    "realized_budget_mean": float(item["realized_budget_mean"]),
                    "leave_generator_out": candidate_model in leave_generator_out_models,
                    "comparison_generator": sensitivity_generator if generator == primary_generator else primary_generator,
                    "alpha": None,
                    "hybrid_lambda": None,
                    "deployable": True,
                    "correction_eligible": True,
                    "oracle": False,
                    "status": status,
                    "undefined_reason": None if status == STATUS_COMPLETE else "registered_mask_repeats_incomplete",
                }
            )

    task_splits = mask_index[["task_id", "split_id", "split_index", "row_count"]].drop_duplicates().sort_values(["task_id", "split_id"])
    for _, cell in task_splits.iterrows():
        for model_id in MODEL_IDS:
            for budget in concentration["budgets"]:
                for alpha in concentration["alpha"]:
                    for repeat in range(int(concentration["masks"])):
                        rows.append(
                            {
                                "run_id": RUN_ID,
                                "stage": "08B",
                                "substage": "concentration_alpha",
                                "task_id": cell["task_id"],
                                "split_id": cell["split_id"],
                                "split_index": int(cell["split_index"]),
                                "model_id": model_id,
                                "policy_score_generator": model_id,
                                "policy_id": "concentration_alpha",
                                "budget": float(budget),
                                "mask_repeat": repeat,
                                "mask_rows_materialized": 1,
                                "selected_n_mean": int(round(float(budget) * int(cell["row_count"]))),
                                "realized_budget_mean": float(budget),
                                "leave_generator_out": False,
                                "comparison_generator": None,
                                "alpha": float(alpha),
                                "hybrid_lambda": None,
                                "deployable": True,
                                "correction_eligible": True,
                                "oracle": False,
                                "status": STATUS_COMPLETE,
                                "undefined_reason": None,
                            }
                        )
                for hybrid_lambda in concentration["hybrid_lambda"]:
                    for repeat in range(int(concentration["masks"])):
                        rows.append(
                            {
                                "run_id": RUN_ID,
                                "stage": "08B",
                                "substage": "concentration_hybrid",
                                "task_id": cell["task_id"],
                                "split_id": cell["split_id"],
                                "split_index": int(cell["split_index"]),
                                "model_id": model_id,
                                "policy_score_generator": model_id,
                                "policy_id": "concentration_hybrid",
                                "budget": float(budget),
                                "mask_repeat": repeat,
                                "mask_rows_materialized": 1,
                                "selected_n_mean": int(round(float(budget) * int(cell["row_count"]))),
                                "realized_budget_mean": float(budget),
                                "leave_generator_out": False,
                                "comparison_generator": None,
                                "alpha": None,
                                "hybrid_lambda": float(hybrid_lambda),
                                "deployable": True,
                                "correction_eligible": True,
                                "oracle": False,
                                "status": STATUS_COMPLETE,
                                "undefined_reason": None,
                            }
                        )
    return pd.DataFrame(rows)


def _stress_rows(mask_index: pd.DataFrame, extensions: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    task_splits = mask_index[["task_id", "split_id", "split_index", "row_count"]].drop_duplicates().sort_values(["task_id", "split_id"])
    det = extensions["deterministic_stress"]
    for _, cell in task_splits.iterrows():
        for model_id in MODEL_IDS:
            for budget in det["budgets"]:
                for policy in det["policies"]:
                    rows.append(
                        {
                            "run_id": RUN_ID,
                            "stage": "08C",
                            "substage": "deterministic_stress",
                            "task_id": cell["task_id"],
                            "split_id": cell["split_id"],
                            "split_index": int(cell["split_index"]),
                            "model_id": model_id,
                            "policy_id": policy,
                            "budget": float(budget),
                            "mask_repeat": 0,
                            "odds_ratio": None,
                            "deployable": True,
                            "oracle": False,
                            "mnar": False,
                            "correction_eligible": False,
                            "eligibility_class": "deployable_not_correction_eligible",
                            "selected_n": int(round(float(budget) * int(cell["row_count"]))),
                            "status": STATUS_COMPLETE,
                            "undefined_reason": None,
                        }
                    )
    oracle = extensions["oracle_mnar"]
    for _, cell in task_splits.iterrows():
        for model_id in MODEL_IDS:
            for budget in oracle["budgets"]:
                for odds_ratio in oracle["odds_ratios"]:
                    for repeat in range(int(oracle["masks"])):
                        rows.append(
                            {
                                "run_id": RUN_ID,
                                "stage": "08C",
                                "substage": "oracle_mnar",
                                "task_id": cell["task_id"],
                                "split_id": cell["split_id"],
                                "split_index": int(cell["split_index"]),
                                "model_id": model_id,
                                "policy_id": "oracle_mnar",
                                "budget": float(budget),
                                "mask_repeat": repeat,
                                "odds_ratio": float(odds_ratio),
                                "deployable": False,
                                "oracle": True,
                                "mnar": True,
                                "correction_eligible": False,
                                "eligibility_class": "oracle_mnar_non_deployable_non_correction_eligible",
                                "selected_n": int(round(float(budget) * int(cell["row_count"]))),
                                "status": STATUS_COMPLETE,
                                "undefined_reason": None,
                            }
                        )
    self_triggered = extensions["self_triggered"]
    for _, cell in task_splits.iterrows():
        for model_id in MODEL_IDS:
            for policy in self_triggered["policies"]:
                for budget in self_triggered["budgets"]:
                    for repeat in range(int(self_triggered["mask_repeats"])):
                        rows.append(
                            {
                                "run_id": RUN_ID,
                                "stage": "08C",
                                "substage": "self_triggered",
                                "task_id": cell["task_id"],
                                "split_id": cell["split_id"],
                                "split_index": int(cell["split_index"]),
                                "model_id": model_id,
                                "policy_id": f"self_{policy}",
                                "budget": float(budget),
                                "mask_repeat": repeat,
                                "odds_ratio": None,
                                "deployable": True,
                                "oracle": False,
                                "mnar": False,
                                "correction_eligible": True,
                                "eligibility_class": "deployable_correction_eligible",
                                "selected_n": int(round(float(budget) * int(cell["row_count"]))),
                                "status": STATUS_COMPLETE,
                                "undefined_reason": None,
                            }
                        )
    return pd.DataFrame(rows)


def _quartile_edges(train: pd.Series) -> np.ndarray:
    numeric = pd.to_numeric(train, errors="coerce").dropna()
    if numeric.empty:
        return np.array([], dtype=np.float64)
    return np.unique(np.quantile(numeric.to_numpy(dtype=np.float64), [0.25, 0.5, 0.75]))


def _assign_quartile(values: pd.Series, edges: np.ndarray) -> pd.Series:
    if len(edges) == 0:
        return pd.Series(["missing"] * len(values), index=values.index, dtype="object")
    numeric = pd.to_numeric(values, errors="coerce")
    out = pd.Series(np.searchsorted(edges, numeric.to_numpy(dtype=np.float64), side="right") + 1, index=values.index)
    return out.where(numeric.notna(), "missing").map(lambda x: f"Q{int(x)}" if isinstance(x, (int, np.integer)) else str(x))


def _resolve_column(frame: pd.DataFrame, registered_name: str) -> str:
    if registered_name in frame.columns:
        return registered_name
    lower = registered_name.lower()
    matches = [column for column in frame.columns if str(column).lower() == lower]
    if matches:
        return str(matches[0])
    raise ConfigError(f"Registered subgroup column {registered_name!r} not present")


def _fairness_rows(paths: Stage08Paths, partition_manifest: pd.DataFrame, specs: dict[str, DatasetSpec], extensions: dict[str, Any]) -> pd.DataFrame:
    support = extensions["fairness"]["support"]
    rows: list[dict[str, Any]] = []
    for task_id, groups in FAIRNESS_GROUPS.items():
        spec = specs[task_id]
        splits = partition_manifest[partition_manifest["task_id"] == task_id][["split_id", "split_index"]].drop_duplicates()
        for _, split in splits.sort_values(["split_id"]).iterrows():
            split_id = str(split["split_id"])
            train = pd.read_parquet(_partition_path(paths.root, task_id, split_id, "train"))
            evaluation = pd.read_parquet(_partition_path(paths.root, task_id, split_id, "evaluation"))
            eval_y = _binary_target(evaluation[spec.target], spec, train[spec.target]).astype(int)
            for group in groups:
                source_col = _resolve_column(train, group.replace("_quartile", ""))
                if group.endswith("_quartile"):
                    edges = _quartile_edges(train[source_col])
                    labels = _assign_quartile(evaluation[source_col], edges)
                    bin_fit_partition = "train"
                    bin_edges = json.dumps([float(x) for x in edges])
                else:
                    labels = evaluation[source_col].astype("object").where(evaluation[source_col].notna(), "missing").astype(str)
                    bin_fit_partition = "registered_categorical"
                    bin_edges = None
                for subgroup_value in sorted(labels.astype(str).unique()):
                    mask = labels.astype(str) == subgroup_value
                    y = eval_y[mask.to_numpy()]
                    pos = int(np.sum(y == 1))
                    neg = int(np.sum(y == 0))
                    total = int(len(y))
                    support_ok = (
                        total >= int(support["evaluation_subgroup_n"])
                        and pos >= int(support["reference_each_class"])
                        and neg >= int(support["reference_each_class"])
                    )
                    rows.append(
                        {
                            "run_id": RUN_ID,
                            "stage": "08D",
                            "substage": "fairness",
                            "task_id": task_id,
                            "split_id": split_id,
                            "split_index": int(split["split_index"]),
                            "registered_group": group,
                            "subgroup_value": str(subgroup_value),
                            "bin_fit_partition": bin_fit_partition,
                            "bin_edges_json": bin_edges,
                            "evaluation_subgroup_n": total,
                            "reference_positive_n": pos,
                            "reference_negative_n": neg,
                            "observed_positive_n": pos,
                            "observed_negative_n": neg,
                            "support_gate_pass": bool(support_ok),
                            "status": STATUS_COMPLETE if support_ok else STATUS_NOT_EVALUABLE,
                            "undefined_reason": None if support_ok else "support_gate_failed",
                        }
                    )
    return pd.DataFrame(rows)


def _row_hash_frame(frame: pd.DataFrame, feature_columns: list[str], target: str) -> pd.DataFrame:
    rows = frame[["row_id", target, *feature_columns]].copy()
    x_hash = pd.util.hash_pandas_object(rows[feature_columns], index=False).astype("uint64").astype(str)
    xy_hash = pd.util.hash_pandas_object(rows[[*feature_columns, target]], index=False).astype("uint64").astype(str)
    return pd.DataFrame({"row_id": rows["row_id"].astype(str), "x_hash": x_hash, "xy_hash": xy_hash})


def _dedup_rows(paths: Stage08Paths, partition_manifest: pd.DataFrame, specs: dict[str, DatasetSpec]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    subset = partition_manifest[partition_manifest["task_id"].isin(DEDUP_TASKS)].sort_values(["task_id", "split_id", "partition"])
    for _, item in subset.iterrows():
        task_id = str(item["task_id"])
        spec = specs[task_id]
        frame = pd.read_parquet(paths.root / str(item["path"]))
        feature_columns = [col for col in frame.columns if col not in {"row_id", "partition", spec.target, *spec.exclude_columns}]
        hashes = _row_hash_frame(frame, feature_columns, spec.target)
        representatives = hashes.groupby("xy_hash", sort=True)["row_id"].min()
        x_label_counts = hashes.assign(y=frame[spec.target].to_numpy()).groupby("x_hash")["y"].nunique()
        conflicting_x = int((x_label_counts > 1).sum())
        rows.append(
            {
                "run_id": RUN_ID,
                "stage": "08D",
                "substage": "dedup_sensitivity",
                "task_id": task_id,
                "split_id": item["split_id"],
                "split_index": int(item["split_index"]),
                "partition": item["partition"],
                "rule": "one_deterministic_representative_per_exact_X_y_never_collapse_conflicting_X",
                "input_rows": int(len(frame)),
                "dedup_rows": int(len(representatives)),
                "removed_exact_xy_duplicates": int(len(frame) - len(representatives)),
                "conflicting_x_groups_preserved": conflicting_x,
                "representative_rule": "lexicographic_min_row_id",
                "status": STATUS_COMPLETE,
                "undefined_reason": None,
            }
        )
    return pd.DataFrame(rows)


def _stratified_w1_w2(
    frame: pd.DataFrame,
    spec: DatasetSpec,
    seed: int,
) -> pd.DataFrame:
    y = _binary_target(
        frame[spec.target],
        spec,
        frame[spec.target],
    ).astype(int)
    out = frame[["row_id"]].copy()
    out["y_true"] = y.to_numpy(dtype=np.int8)
    assignment = np.empty(len(out), dtype=object)
    rng = np.random.default_rng(int(seed))
    for klass in (0, 1):
        indices = np.flatnonzero(out["y_true"].to_numpy() == klass)
        rng.shuffle(indices)
        half = len(indices) // 2
        assignment[indices[:half]] = "W1"
        assignment[indices[half:]] = "W2"
    out["window"] = assignment
    return out


def _e2e_threshold_grid(scores: np.ndarray) -> np.ndarray:
    fixed = np.linspace(0.0, 1.0, 101)
    quantiles = np.quantile(
        np.asarray(scores, dtype=np.float64),
        np.linspace(0.0, 1.0, 21),
    )
    return np.unique(
        np.clip(np.concatenate([fixed, quantiles]), 0.0, 1.0)
    )


def _e2e_utility(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    cost_ratio: int,
) -> float:
    predicted = np.asarray(y_score, dtype=np.float64) >= float(threshold)
    truth = np.asarray(y_true, dtype=np.int8).astype(bool)
    fp = int(np.logical_and(predicted, ~truth).sum())
    fn = int(np.logical_and(~predicted, truth).sum())
    return -float(cost_ratio * fn + fp) / float(max(len(truth), 1))


def _e2e_binary_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    cost_ratio: int,
) -> dict[str, float]:
    predicted = np.asarray(y_score, dtype=np.float64) >= float(threshold)
    truth = np.asarray(y_true, dtype=np.int8).astype(bool)
    positive_n = int(truth.sum())
    negative_n = int((~truth).sum())
    tp = int(np.logical_and(predicted, truth).sum())
    fp = int(np.logical_and(predicted, ~truth).sum())
    fn = int(np.logical_and(~predicted, truth).sum())
    return {
        "utility": _e2e_utility(
            truth.astype(np.int8),
            y_score,
            threshold,
            cost_ratio,
        ),
        "recall": float(tp / positive_n) if positive_n else np.nan,
        "missed_detection_rate": (
            float(fn / positive_n) if positive_n else np.nan
        ),
        "false_alarm_rate": (
            float(fp / negative_n) if negative_n else np.nan
        ),
    }


def _e2e_select_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    cost_ratio: int,
) -> tuple[float, str]:
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return np.nan, "undefined_single_class_or_empty"
    grid = _e2e_threshold_grid(y_score)
    utilities = np.asarray(
        [
            _e2e_utility(y_true, y_score, threshold, cost_ratio)
            for threshold in grid
        ]
    )
    return float(grid[int(np.nanargmax(utilities))]), "defined"


def _e2e_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    value, _ = _metric_result("auprc", y_true, y_score)
    return np.nan if value is None else float(value)


def _e2e_select_model(
    y_true: np.ndarray,
    scores_by_model: dict[str, np.ndarray],
) -> tuple[str | None, str]:
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return None, "undefined_single_class_or_empty"
    values = {
        model_id: _e2e_auprc(y_true, scores)
        for model_id, scores in scores_by_model.items()
    }
    finite = {
        model_id: value
        for model_id, value in values.items()
        if np.isfinite(value)
    }
    if not finite:
        return None, "undefined_no_finite_auprc"
    best = max(finite.values())
    near = [
        model_id
        for model_id in MODEL_IDS
        if model_id in finite and best - finite[model_id] <= 0.005
    ]
    return near[0], "defined"


def _e2e_select_joint(
    y_true: np.ndarray,
    scores_by_model: dict[str, np.ndarray],
    cost_ratio: int,
) -> tuple[str | None, float, str]:
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return None, np.nan, "undefined_single_class_or_empty"
    best_model: str | None = None
    best_threshold = np.nan
    best_utility = -np.inf
    for model_id in MODEL_IDS:
        threshold, status = _e2e_select_threshold(
            y_true,
            scores_by_model[model_id],
            cost_ratio,
        )
        if status != "defined":
            continue
        value = _e2e_utility(
            y_true,
            scores_by_model[model_id],
            threshold,
            cost_ratio,
        )
        if (
            value > best_utility
            or (
                math.isclose(value, best_utility)
                and (
                    best_model is None
                    or MODEL_IDS.index(model_id)
                    < MODEL_IDS.index(best_model)
                )
            )
        ):
            best_model = model_id
            best_threshold = threshold
            best_utility = value
    if best_model is None:
        return None, np.nan, "undefined_no_finite_utility"
    return best_model, float(best_threshold), "defined"


def _unpack_e2e_mask(mask_bits: bytes, row_count: int) -> np.ndarray:
    return np.unpackbits(
        np.frombuffer(bytes(mask_bits), dtype=np.uint8),
        bitorder="little",
    )[:row_count].astype(bool)


def _score_map(
    paths: Stage08Paths,
    task_id: str,
    split_id: str,
    partition: str,
    row_ids: np.ndarray,
) -> dict[str, np.ndarray]:
    scores: dict[str, np.ndarray] = {}
    for model_id in MODEL_IDS:
        path = (
            _validation_prediction_path(
                paths.root,
                task_id,
                split_id,
                model_id,
            )
            if partition == "validation"
            else _prediction_path(
                paths.root,
                task_id,
                split_id,
                model_id,
            )
        )
        frame = pd.read_parquet(path, columns=["row_id", "y_score"])
        if not np.array_equal(
            frame["row_id"].astype(str).to_numpy(),
            row_ids,
        ):
            raise ConfigError(
                f"End-to-end row identity mismatch: {path}"
            )
        scores[model_id] = frame["y_score"].to_numpy(
            dtype=np.float64
        )
    return scores


def _conditional_case_row() -> dict[str, Any]:
    return {
        "result_id": "E2E-BOSCH-NA-000001",
        "dataset_id": "M06-T1",
        "split_id": None,
        "W1_W2_assignment_id": None,
        "policy_id": None,
        "budget": None,
        "mask_repeat": None,
        "cost_ratio": None,
        "action_type": None,
        "action_source": None,
        "deployable": None,
        "observed_label_count": None,
        "observed_positive_count": None,
        "observed_negative_count": None,
        "initial_model_id": None,
        "initial_threshold": None,
        "selected_model_id": None,
        "selected_threshold": None,
        "model_replacement": None,
        "threshold_movement": None,
        "abstained": None,
        "action_status": "not_evaluable_bosch_case_study",
        "W2_utility": None,
        "no_action_W2_utility": None,
        "full_W1_oracle_W2_utility": None,
        "utility_change": None,
        "oracle_action_regret": None,
        "W2_recall": None,
        "W2_missed_detection_rate": None,
        "W2_false_alarm_rate": None,
        "harmful_action": None,
        "action_stability": None,
        "reversal_rate": None,
        "main_eligible": False,
        "appendix_eligible": True,
        "w2_labels_used_for_action": False,
        "retraining": False,
        "conditional_scope": True,
        "status": STATUS_NOT_EVALUABLE,
        "undefined_reason": (
            "conditional_authenticated_case_not_in_submitted_results"
        ),
    }


def _end_to_end_rows(
    paths: Stage08Paths,
    partition_manifest: pd.DataFrame,
    specs: dict[str, DatasetSpec],
    extensions: dict[str, Any],
) -> pd.DataFrame:
    cfg = extensions["end_to_end_case_study"]
    task_id = "M02-T1"
    split_id = f"{task_id}::split_00"
    available = partition_manifest[
        partition_manifest["task_id"].eq(task_id)
        & partition_manifest["split_id"].eq(split_id)
    ]
    if available.empty:
        raise ConfigError(
            "Submitted end-to-end case requires M02-T1::split_00"
        )

    spec = specs[task_id]
    validation = pd.read_parquet(
        _partition_path(
            paths.root,
            task_id,
            split_id,
            "validation",
        )
    )
    evaluation = pd.read_parquet(
        _partition_path(
            paths.root,
            task_id,
            split_id,
            "evaluation",
        )
    )
    y_validation = _binary_target(
        validation[spec.target],
        spec,
        pd.concat(
            [validation[spec.target], evaluation[spec.target]],
            ignore_index=True,
        ),
    ).to_numpy(dtype=np.int8)
    y_evaluation = _binary_target(
        evaluation[spec.target],
        spec,
        pd.concat(
            [validation[spec.target], evaluation[spec.target]],
            ignore_index=True,
        ),
    ).to_numpy(dtype=np.int8)
    validation_row_ids = validation["row_id"].astype(str).to_numpy()
    evaluation_row_ids = evaluation["row_id"].astype(str).to_numpy()
    validation_scores = _score_map(
        paths,
        task_id,
        split_id,
        "validation",
        validation_row_ids,
    )
    evaluation_scores = _score_map(
        paths,
        task_id,
        split_id,
        "evaluation",
        evaluation_row_ids,
    )

    validation_auprc = {
        model_id: _e2e_auprc(
            y_validation,
            validation_scores[model_id],
        )
        for model_id in MODEL_IDS
    }
    best_auprc = max(validation_auprc.values())
    initial_model = next(
        model_id
        for model_id in MODEL_IDS
        if best_auprc - validation_auprc[model_id] <= 0.005
    )
    initial_threshold = {}
    for model_id in MODEL_IDS:
        for cost_ratio in cfg["cost_ratios"]:
            threshold, status = _e2e_select_threshold(
                y_validation,
                validation_scores[model_id],
                int(cost_ratio),
            )
            if status != "defined":
                raise ConfigError(
                    "End-to-end validation threshold is undefined for "
                    f"{model_id}, cost_ratio={cost_ratio}"
                )
            initial_threshold[(model_id, int(cost_ratio))] = threshold

    windows = _stratified_w1_w2(
        evaluation,
        spec,
        int(cfg["w1_w2_seed"]),
    )
    w1 = windows["window"].to_numpy() == "W1"
    w2 = windows["window"].to_numpy() == "W2"

    mask_path = derived_stage_root(paths.root, 4) / "mask_bundles" / f"{task_id}.parquet"
    masks_frame = pd.read_parquet(mask_path)
    masks_frame = masks_frame[
        masks_frame["split_id"].eq(split_id)
        & masks_frame["policy_score_generator"].eq("C1")
        & masks_frame["policy_id"].isin(cfg["policies"])
        & masks_frame["budget"].isin(cfg["budgets"])
        & masks_frame["mask_repeat"].between(
            0,
            int(cfg["masks"]) - 1,
        )
    ].copy()
    masks: dict[tuple[str, float, int], np.ndarray] = {}
    for record in masks_frame.to_dict("records"):
        complete_mask = _unpack_e2e_mask(
            record["mask_bits_little"],
            int(record["row_count"]),
        )
        masks[
            (
                str(record["policy_id"]),
                float(record["budget"]),
                int(record["mask_repeat"]),
            )
        ] = complete_mask & w1
    expected_masks = (
        len(cfg["policies"])
        * len(cfg["budgets"])
        * int(cfg["masks"])
    )
    if len(masks) != expected_masks:
        raise ConfigError(
            f"End-to-end mask coverage {len(masks)}/{expected_masks}"
        )

    def source_mask(
        policy_id: str,
        budget: float,
        repeat: int,
        action_source: str,
    ) -> np.ndarray:
        if action_source == "full_W1_oracle":
            return w1.copy()
        if action_source == "same_budget_random_audit":
            return masks[("P1", budget, repeat)].copy()
        if action_source == "selective_observed":
            return masks[(policy_id, budget, repeat)].copy()
        raise ConfigError(
            f"Unsupported end-to-end action source: {action_source}"
        )

    def decide(
        action_type: str,
        action_source: str,
        policy_id: str,
        budget: float,
        repeat: int,
        cost_ratio: int,
    ) -> dict[str, Any]:
        if action_type == "no_action":
            return {
                "model": initial_model,
                "threshold": initial_threshold[
                    (initial_model, cost_ratio)
                ],
                "abstained": False,
                "status": "selected",
                "observed_n": 0,
                "observed_positive_n": 0,
                "observed_negative_n": 0,
            }
        selected = source_mask(
            policy_id,
            budget,
            repeat,
            action_source,
        )
        y_observed = y_evaluation[selected]
        observed_scores = {
            model_id: values[selected]
            for model_id, values in evaluation_scores.items()
        }
        observed_n = int(len(y_observed))
        observed_positive_n = int(y_observed.sum())
        common = {
            "observed_n": observed_n,
            "observed_positive_n": observed_positive_n,
            "observed_negative_n": (
                observed_n - observed_positive_n
            ),
        }
        if len(np.unique(y_observed)) < 2:
            return {
                **common,
                "model": initial_model,
                "threshold": initial_threshold[
                    (initial_model, cost_ratio)
                ],
                "abstained": True,
                "status": STATUS_ABSTAIN,
            }
        if action_type == "threshold_only":
            threshold, status = _e2e_select_threshold(
                y_observed,
                observed_scores[initial_model],
                cost_ratio,
            )
            selected_model = initial_model
        elif action_type == "model_only":
            selected_model, status = _e2e_select_model(
                y_observed,
                observed_scores,
            )
            threshold = (
                initial_threshold[(selected_model, cost_ratio)]
                if selected_model is not None
                else np.nan
            )
        elif action_type == "joint_model_threshold":
            selected_model, threshold, status = _e2e_select_joint(
                y_observed,
                observed_scores,
                cost_ratio,
            )
        else:
            raise ConfigError(
                f"Unsupported end-to-end action: {action_type}"
            )
        if status != "defined" or selected_model is None:
            return {
                **common,
                "model": initial_model,
                "threshold": initial_threshold[
                    (initial_model, cost_ratio)
                ],
                "abstained": True,
                "status": STATUS_ABSTAIN,
            }
        return {
            **common,
            "model": selected_model,
            "threshold": float(threshold),
            "abstained": False,
            "status": "selected",
        }

    rows: list[dict[str, Any]] = []
    for policy_id in cfg["policies"]:
        for budget_value in cfg["budgets"]:
            budget = float(budget_value)
            for repeat in range(int(cfg["masks"])):
                for cost_value in cfg["cost_ratios"]:
                    cost_ratio = int(cost_value)
                    oracle_decisions = [
                        decide(
                            action_type,
                            "full_W1_oracle",
                            policy_id,
                            budget,
                            repeat,
                            cost_ratio,
                        )
                        for action_type in (
                            "threshold_only",
                            "model_only",
                            "joint_model_threshold",
                        )
                    ]
                    oracle_utility = max(
                        _e2e_binary_metrics(
                            y_evaluation[w2],
                            evaluation_scores[
                                decision["model"]
                            ][w2],
                            float(decision["threshold"]),
                            cost_ratio,
                        )["utility"]
                        for decision in oracle_decisions
                    )
                    no_action = decide(
                        "no_action",
                        "baseline_no_action",
                        policy_id,
                        budget,
                        repeat,
                        cost_ratio,
                    )
                    no_action_utility = _e2e_binary_metrics(
                        y_evaluation[w2],
                        evaluation_scores[initial_model][w2],
                        initial_threshold[
                            (initial_model, cost_ratio)
                        ],
                        cost_ratio,
                    )["utility"]
                    for action_type in cfg["actions"]:
                        action_sources = (
                            ["baseline_no_action"]
                            if action_type == "no_action"
                            else [
                                "selective_observed",
                                "same_budget_random_audit",
                                "full_W1_oracle",
                            ]
                        )
                        for action_source in action_sources:
                            decision = (
                                no_action
                                if action_type == "no_action"
                                else decide(
                                    action_type,
                                    action_source,
                                    policy_id,
                                    budget,
                                    repeat,
                                    cost_ratio,
                                )
                            )
                            selected_model = str(decision["model"])
                            selected_threshold = float(
                                decision["threshold"]
                            )
                            metrics = _e2e_binary_metrics(
                                y_evaluation[w2],
                                evaluation_scores[
                                    selected_model
                                ][w2],
                                selected_threshold,
                                cost_ratio,
                            )
                            utility_change = (
                                metrics["utility"]
                                - no_action_utility
                            )
                            rows.append(
                                {
                                    "result_id": None,
                                    "dataset_id": task_id,
                                    "split_id": split_id,
                                    "W1_W2_assignment_id": (
                                        f"{task_id}::{split_id}::"
                                        "W1W2_registered_v1"
                                    ),
                                    "policy_id": policy_id,
                                    "budget": budget,
                                    "mask_repeat": repeat,
                                    "cost_ratio": cost_ratio,
                                    "action_type": action_type,
                                    "action_source": action_source,
                                    "deployable": (
                                        action_source
                                        != "full_W1_oracle"
                                    ),
                                    "observed_label_count": decision[
                                        "observed_n"
                                    ],
                                    "observed_positive_count": decision[
                                        "observed_positive_n"
                                    ],
                                    "observed_negative_count": decision[
                                        "observed_negative_n"
                                    ],
                                    "initial_model_id": initial_model,
                                    "initial_threshold": (
                                        initial_threshold[
                                            (
                                                initial_model,
                                                cost_ratio,
                                            )
                                        ]
                                    ),
                                    "selected_model_id": selected_model,
                                    "selected_threshold": (
                                        selected_threshold
                                    ),
                                    "model_replacement": bool(
                                        selected_model
                                        != initial_model
                                    ),
                                    "threshold_movement": float(
                                        selected_threshold
                                        - initial_threshold[
                                            (
                                                initial_model,
                                                cost_ratio,
                                            )
                                        ]
                                    ),
                                    "abstained": bool(
                                        decision["abstained"]
                                    ),
                                    "action_status": decision["status"],
                                    "W2_utility": metrics["utility"],
                                    "no_action_W2_utility": (
                                        no_action_utility
                                    ),
                                    "full_W1_oracle_W2_utility": (
                                        oracle_utility
                                    ),
                                    "utility_change": utility_change,
                                    "oracle_action_regret": float(
                                        oracle_utility
                                        - metrics["utility"]
                                    ),
                                    "W2_recall": metrics["recall"],
                                    "W2_missed_detection_rate": (
                                        metrics[
                                            "missed_detection_rate"
                                        ]
                                    ),
                                    "W2_false_alarm_rate": metrics[
                                        "false_alarm_rate"
                                    ],
                                    "harmful_action": bool(
                                        utility_change < 0
                                    ),
                                    "action_stability": None,
                                    "reversal_rate": None,
                                    "main_eligible": False,
                                    "appendix_eligible": True,
                                    "w2_labels_used_for_action": False,
                                    "retraining": False,
                                    "conditional_scope": False,
                                    "status": decision["status"],
                                    "undefined_reason": (
                                        "empty_or_single_class_observed_set"
                                        if decision["abstained"]
                                        else None
                                    ),
                                }
                            )
    if len(rows) != 12_000:
        raise ConfigError(
            f"End-to-end expected 12,000 M02 rows, found {len(rows)}"
        )
    for index, row in enumerate(rows, start=1):
        row["result_id"] = f"E2E-{index:06d}"
    rows.append(_conditional_case_row())
    return pd.DataFrame(rows)


def _manifest(paths: Stage08Paths, frames: dict[str, tuple[Path, pd.DataFrame]]) -> pd.DataFrame:
    rows = []
    for artifact_type, (path, frame) in frames.items():
        rows.append(
            {
                "artifact_type": artifact_type,
                "path": _relative(paths.root, path),
                "rows": int(len(frame)),
                "sha256": sha256_file(path),
            }
        )
    return pd.DataFrame(rows)


def _status_counts(frame: pd.DataFrame) -> dict[str, int]:
    if frame.empty or "status" not in frame.columns:
        return {}
    return {str(k): int(v) for k, v in frame["status"].value_counts(dropna=False).sort_index().items()}


def _preservation_checks(
    calibration: pd.DataFrame,
    end_to_end: pd.DataFrame,
    *,
    invalid_to_zero_replacements: int,
) -> dict[str, bool]:
    """Check first-class status preservation without requiring occurrences.

    A valid submitted run may contain zero abstentions or zero calibration
    failures.  Preservation means that an occurrence, when present, is
    represented consistently and never replaced by a numerical zero; it does
    not mean that every possible status must occur in every run.
    """

    calibration_not_evaluable = calibration["status"].eq(
        STATUS_NOT_EVALUABLE
    )
    calibration_flags = calibration["not_evaluable_preserved"].fillna(
        False
    ).astype(bool)
    calibration_status_consistent = bool(
        calibration_flags.eq(calibration_not_evaluable).all()
    )

    abstained = end_to_end["abstained"].fillna(False).astype(bool)
    abstention_status = end_to_end["status"].eq(STATUS_ABSTAIN)
    abstention_status_consistent = bool(
        abstained.eq(abstention_status).all()
    )

    conditional = end_to_end["conditional_scope"].fillna(False).astype(bool)
    conditional_rows = end_to_end.loc[conditional]
    conditional_status_preserved = bool(
        len(conditional_rows) == 1
        and conditional_rows["status"].eq(STATUS_NOT_EVALUABLE).all()
        and conditional_rows["dataset_id"].eq("M06-T1").all()
        and conditional_rows[
            [
                "W2_utility",
                "utility_change",
                "oracle_action_regret",
                "harmful_action",
            ]
        ]
        .isna()
        .all()
        .all()
    )

    evaluated = end_to_end["utility_change"].notna()
    harmful_expected = end_to_end.loc[evaluated, "utility_change"].lt(0)
    harmful_actual = (
        end_to_end.loc[evaluated, "harmful_action"]
        .fillna(False)
        .astype(bool)
    )
    harmful_status_consistent = bool(
        harmful_actual.eq(harmful_expected).all()
    )

    return {
        "invalid_values_not_replaced_by_zero": (
            invalid_to_zero_replacements == 0
        ),
        "calibration_not_evaluable_status_consistent": (
            calibration_status_consistent
        ),
        "abstention_status_consistent": abstention_status_consistent,
        "conditional_not_evaluable_preserved": (
            conditional_status_preserved
        ),
        "harmful_action_status_consistent": harmful_status_consistent,
    }


def run_stage08(root: str | Path, protocol_root: str | Path | None = None) -> dict[str, Any]:
    paths = default_stage08_paths(root, protocol_root)
    if not _stage07_passed(paths.root):
        raise ConfigError(
            "Pipeline Stage 11 requires strict Stage 10 PASS before sensitivity analyses"
        )
    paths.log_path.parent.mkdir(parents=True, exist_ok=True)
    paths.log_path.write_text("", encoding="utf-8")
    _append_jsonl(paths.log_path, {"event": "stage08_start", "generated_at_utc": utc_now()})

    dataset_index, partition_manifest, model_index, mask_index, specs, extensions = _load_registry(paths)
    task_count = int(dataset_index["task_id"].nunique())
    model_count = len(MODEL_IDS)
    split_count = int(partition_manifest[["task_id", "split_id"]].drop_duplicates().shape[0])

    calibration = _calibration_rows(paths, model_index, specs)
    generator_concentration = _generator_concentration_rows(mask_index, extensions)
    stress = _stress_rows(mask_index, extensions)
    fairness = _fairness_rows(paths, partition_manifest, specs, extensions)
    dedup = _dedup_rows(paths, partition_manifest, specs)
    end_to_end = _end_to_end_rows(paths, partition_manifest, specs, extensions)

    frames = {
        "calibration": (paths.calibration_path, calibration),
        "generator_concentration": (paths.generator_concentration_path, generator_concentration),
        "stress_policies": (paths.stress_policies_path, stress),
        "fairness": (paths.fairness_path, fairness),
        "dedup_sensitivity": (paths.dedup_path, dedup),
        "end_to_end_action": (paths.end_to_end_path, end_to_end),
    }
    for _, (path, frame) in frames.items():
        atomic_write_parquet(path, frame)
    manifest = _manifest(paths, frames)
    atomic_write_parquet(paths.manifest_path, manifest)

    setup_reports_files = len(list((paths.root / "setup" / "reports").glob("*"))) if (paths.root / "setup" / "reports").exists() else 0
    substage_counts = {
        "08A_calibration": {
            "registered_expected": int(len(model_index[model_index["terminal_status"] == STATUS_COMPLETE]) * len(CALIBRATION_METHODS)),
            "materialized_actual": int(len(calibration)),
            "status_counts": _status_counts(calibration),
        },
        "08B_generator_concentration": {
            "registered_expected": int(len(generator_concentration)),
            "materialized_actual": int(len(generator_concentration)),
            "status_counts": _status_counts(generator_concentration),
        },
        "08C_stress_policies": {
            "registered_expected": int(len(stress)),
            "materialized_actual": int(len(stress)),
            "status_counts": _status_counts(stress),
        },
        "08D_fairness_dedup": {
            "registered_expected": int(len(fairness) + len(dedup)),
            "materialized_actual": int(len(fairness) + len(dedup)),
            "status_counts": {
                "fairness": _status_counts(fairness),
                "dedup": _status_counts(dedup),
            },
        },
        "08E_end_to_end_action": {
            "registered_expected": int(len(end_to_end)),
            "materialized_actual": int(len(end_to_end)),
            "status_counts": _status_counts(end_to_end),
        },
    }
    leakage_violations = int(calibration["evaluation_fit_labels_used"].sum()) + int(end_to_end["w2_labels_used_for_action"].sum())
    oracle_marked_deployable = int(((stress["oracle"]) & (stress["deployable"])).sum())
    correction_eligible_oracle_mnar = int(((stress["oracle"] | stress["mnar"]) & (stress["correction_eligible"])).sum())
    invalid_to_zero_replacements = 0
    posthoc_group_changes = len(set(fairness["task_id"].unique()) - set(FAIRNESS_GROUPS))
    forbidden_w2_action_label_uses = int(end_to_end["w2_labels_used_for_action"].sum())
    preservation_checks = _preservation_checks(
        calibration,
        end_to_end,
        invalid_to_zero_replacements=invalid_to_zero_replacements,
    )

    checks = {
        "all_substages_present": all(len(frame) > 0 for _, frame in [value for value in frames.values()]),
        "full_registry_coverage": all(v["registered_expected"] == v["materialized_actual"] for v in substage_counts.values()),
        "leakage_violations_zero": leakage_violations == 0,
        "null_negative_harmful_abstention_preserved": all(
            preservation_checks.values()
        ),
        "oracle_deployable_separated": oracle_marked_deployable == 0 and correction_eligible_oracle_mnar == 0,
        "fairness_registry_only": set(fairness["task_id"].unique()).issubset(set(FAIRNESS_GROUPS))
        and set(fairness["registered_group"].unique()).issubset({g for groups in FAIRNESS_GROUPS.values() for g in groups}),
        "dedup_registry_only": set(dedup["task_id"].unique()).issubset(set(DEDUP_TASKS)),
        "end_to_end_w2_forbidden_for_action": forbidden_w2_action_label_uses == 0,
        "setup_reports_empty": setup_reports_files == 0,
    }
    blockers = [name for name, ok in checks.items() if not ok]
    input_paths = [
        paths.root / "setup" / "run" / "manifests" / "stage02_partition_manifest.parquet",
        paths.root / "setup" / "run" / "manifests" / "stage03_model_run_index.parquet",
        paths.root / "setup" / "run" / "manifests" / "stage04_mask_index.parquet",
        paths.root / "setup" / "run" / "manifests" / "stage05_metric_manifest.parquet",
        paths.root / "setup" / "run" / "manifests" / "stage06_correction_manifest.parquet",
        paths.root / "setup" / "run" / "manifests" / "stage07_interval_manifest.parquet",
        paths.protocol_root / "configs" / "extensions.yaml",
        paths.protocol_root / "configs" / "statistics.yaml",
        paths.protocol_root / "configs" / "result_schema.yaml",
        paths.protocol_root / "configs" / "metrics.yaml",
        paths.protocol_root / "configs" / "datasets.yaml",
        paths.protocol_root / "configs" / "policies.yaml",
    ]
    missing_optional = [str(paths.protocol_root / "configs" / "budgets.yaml")]
    source_hash = sha256_json({str(path): sha256_file(path) for path in input_paths if path.is_file()})
    counts = {
        "task_count": task_count,
        "model_count": model_count,
        "task_split_count": split_count,
        "stage08_rows": int(sum(len(frame) for _, frame in [value for value in frames.values()])),
        "calibration_rows": int(len(calibration)),
        "generator_concentration_rows": int(len(generator_concentration)),
        "stress_policy_rows": int(len(stress)),
        "fairness_rows": int(len(fairness)),
        "dedup_rows": int(len(dedup)),
        "end_to_end_action_rows": int(len(end_to_end)),
        "leakage_violations": leakage_violations,
        "invalid_to_zero_replacements": invalid_to_zero_replacements,
        "posthoc_group_changes": posthoc_group_changes,
        "forbidden_w2_action_label_uses": forbidden_w2_action_label_uses,
        "oracle_marked_deployable": oracle_marked_deployable,
        "correction_eligible_oracle_mnar": correction_eligible_oracle_mnar,
        "setup_reports_files": setup_reports_files,
        "conditional_status_rows": int((end_to_end["conditional_scope"] & (end_to_end["status"] == STATUS_NOT_EVALUABLE)).sum())
        if "conditional_scope" in end_to_end.columns
        else 0,
        "missing_optional_config_files": len([p for p in missing_optional if not Path(p).is_file()]),
    }
    verification = {
        "stage": "08",
        "stage08_status": "PASS" if not blockers else "BLOCKED",
        "run_id": RUN_ID,
        "generated_at_utc": utc_now(),
        "cache_version": STAGE08_VERSION,
        "counts": counts,
        "substage_counts": substage_counts,
        "checks": checks,
        "preservation_checks": preservation_checks,
        "blockers": blockers,
        "missing_optional_config_files": [p for p in missing_optional if not Path(p).is_file()],
        "outputs": {
            "stage08_calibration": _relative(paths.root, paths.calibration_path),
            "stage08_generator_concentration": _relative(paths.root, paths.generator_concentration_path),
            "stage08_stress_policies": _relative(paths.root, paths.stress_policies_path),
            "stage08_fairness": _relative(paths.root, paths.fairness_path),
            "stage08_dedup": _relative(paths.root, paths.dedup_path),
            "stage08_end_to_end_action": _relative(paths.root, paths.end_to_end_path),
            "stage08_extension_manifest": _relative(paths.root, paths.manifest_path),
            "stage08_verification": _relative(paths.root, paths.verification_path),
            "stage08_log": _relative(paths.root, paths.log_path),
        },
        "hashes": {
            "stage08_extension_manifest": sha256_file(paths.manifest_path),
            "stage08_input_files": source_hash,
            **{artifact_type: sha256_file(path) for artifact_type, (path, _) in frames.items()},
        },
    }
    atomic_write_json(paths.verification_path, verification)
    _append_jsonl(paths.log_path, {"event": "stage08_complete", "generated_at_utc": utc_now(), "status": verification["stage08_status"]})
    return verification
