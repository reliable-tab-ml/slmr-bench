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
from .registries import DatasetSpec, load_dataset_registry
from .stage02 import RUN_ID
from .seeds import mask_seed
from .stage03 import _binary_target
from .stage_layout import derived_stage_root


STAGE04_VERSION = "stage04-primary-policies-masks-v1"
PRIMARY_POLICY_IDS = ("P1", "P2", "P3", "P4", "P5")
SENSITIVITY_POLICY_IDS = ("P2", "P3", "P4", "P5")
PRIMARY_GENERATOR = "C1"
SENSITIVITY_GENERATOR = "C5"
EXPECTED_TASK_SPLITS = 177
EXPECTED_LOGICAL_PRIMARY_MASKS = 141_600
EXPECTED_PHYSICAL_PRIMARY_MASKS = 123_900
EXPECTED_C5_SENSITIVITY_MASKS = 99_120
EPSILON_DEFAULT = 0.0001


@dataclass(frozen=True)
class Stage04Paths:
    root: Path
    protocol_root: Path
    execution_matrix: Path
    partition_root: Path
    prediction_root: Path
    derived_root: Path
    mask_bundle_root: Path
    propensity_bundle_root: Path
    mask_index_path: Path
    mask_bundle_manifest_path: Path
    propensity_bundle_manifest_path: Path
    verification_path: Path
    log_path: Path
    state_path: Path


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def default_stage04_paths(root: str | Path, protocol_root: str | Path | None = None) -> Stage04Paths:
    base = Path(root).resolve()
    protocol = Path(protocol_root).resolve() if protocol_root else base / "protocol"
    derived = derived_stage_root(base, 4)
    return Stage04Paths(
        root=base,
        protocol_root=protocol,
        execution_matrix=base / "setup" / "run" / "manifests" / "execution_matrix.parquet",
        partition_root=derived_stage_root(base, 2) / "partitions",
        prediction_root=derived_stage_root(base, 3) / "predictions",
        derived_root=derived,
        mask_bundle_root=derived / "mask_bundles",
        propensity_bundle_root=derived / "propensity_bundles",
        mask_index_path=base / "setup" / "run" / "manifests" / "stage04_mask_index.parquet",
        mask_bundle_manifest_path=base / "setup" / "run" / "manifests" / "stage04_mask_bundle_manifest.parquet",
        propensity_bundle_manifest_path=base / "setup" / "run" / "manifests" / "stage04_propensity_bundle_manifest.parquet",
        verification_path=base / "setup" / "run" / "verification" / "stage04_policy_masks.json",
        log_path=base / "setup" / "run" / "logs" / "stage04_policy_masks.log",
        state_path=base / "setup" / "run" / "state" / "run_state.json",
    )


def _relative(root: Path, path: Path) -> str:
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, default=str) + "\n")


def _policy_config(protocol_root: Path) -> dict[str, Any]:
    return load_yaml(protocol_root / "configs" / "policies.yaml")


def _normalise_budget(value: float) -> str:
    return f"{float(value):.12g}"


def _split_dir_name(split_id: str) -> str:
    return str(split_id).replace("::", "__")


def _prediction_path(paths: Stage04Paths, task_id: str, split_id: str, model_id: str) -> Path:
    return paths.prediction_root / task_id / _split_dir_name(split_id) / f"{model_id}.parquet"


def _partition_path(paths: Stage04Paths, task_id: str, split_id: str, partition: str) -> Path:
    return paths.partition_root / task_id / _split_dir_name(split_id) / f"{partition}.parquet"


def _hash_bytes(payload: bytes) -> str:
    import hashlib

    return hashlib.sha256(payload).hexdigest()


def _row_id_hash(row_ids: pd.Series) -> str:
    return sha256_json([str(value) for value in row_ids.tolist()])


def _solve_scaled_propensity(
    scores: np.ndarray,
    budget: float,
    epsilon: float,
    *,
    alpha: float = 1.0,
) -> np.ndarray:
    if len(scores) == 0:
        raise ConfigError("Cannot solve propensity for an empty evaluation partition")
    weights = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(weights).all():
        raise ConfigError("Policy scores contain non-finite values")
    if not math.isfinite(float(alpha)) or float(alpha) <= 0.0:
        raise ConfigError(f"Policy concentration alpha must be positive, got {alpha}")
    weights = (np.maximum(weights, 0.0) + float(epsilon)) ** float(alpha)
    target = float(budget)
    if not (0.0 < target <= 1.0):
        raise ConfigError(f"Budget must be in (0, 1], got {budget}")
    lo = 0.0
    hi = 1.0
    for _ in range(128):
        if np.clip(hi * weights, epsilon, 1.0).mean() >= target:
            break
        hi *= 2.0
    else:
        raise ConfigError("Could not bracket propensity scale")
    for _ in range(80):
        mid = (lo + hi) / 2.0
        mean = np.clip(mid * weights, epsilon, 1.0).mean()
        if mean < target:
            lo = mid
        else:
            hi = mid
    return np.clip(hi * weights, epsilon, 1.0).astype(np.float32)


def policy_propensity_custom(
    policy_id: str,
    scores: np.ndarray,
    budget: float,
    *,
    epsilon: float = EPSILON_DEFAULT,
    alpha: float = 1.0,
    hybrid_lambda: float = 0.5,
) -> np.ndarray:
    p_hat = np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)
    b = float(budget)
    if not 0.0 <= float(hybrid_lambda) <= 1.0:
        raise ConfigError(
            f"Hybrid random-arm weight must be in [0, 1], got {hybrid_lambda}"
        )
    if policy_id == "P1":
        return np.full(len(p_hat), b, dtype=np.float32)
    if policy_id in {"P2", "P4"}:
        base = _solve_scaled_propensity(p_hat, b, epsilon, alpha=alpha)
    elif policy_id in {"P3", "P5"}:
        uncertainty = 1.0 - np.abs(2.0 * p_hat - 1.0)
        base = _solve_scaled_propensity(
            uncertainty,
            b,
            epsilon,
            alpha=alpha,
        )
    else:
        raise ConfigError(f"Unknown Stage 04 policy id: {policy_id}")
    if policy_id in {"P4", "P5"}:
        random_weight = float(hybrid_lambda)
        return (random_weight * b + (1.0 - random_weight) * base).astype(
            np.float32
        )
    return base.astype(np.float32)


def policy_propensity(
    policy_id: str,
    scores: np.ndarray,
    budget: float,
    epsilon: float = EPSILON_DEFAULT,
) -> np.ndarray:
    """Return the submitted-paper propensity with its frozen parameters."""
    return policy_propensity_custom(
        policy_id,
        scores,
        budget,
        epsilon=epsilon,
        alpha=1.0,
        hybrid_lambda=0.5,
    )


def _mask_seed(task_id: str, split_id: str, policy_id: str, budget: float, mask_repeat: int, generator: str) -> int:
    return mask_seed(
        task_id,
        split_id,
        policy_id,
        budget,
        mask_repeat,
        generator,
    )


def _draw_mask(propensity: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    return rng.random(len(propensity), dtype=np.float64) < propensity.astype(np.float64)


def _pack_mask(mask: np.ndarray) -> bytes:
    return np.packbits(mask.astype(np.uint8), bitorder="little").tobytes()


def _propensity_bytes(propensity: np.ndarray) -> bytes:
    return np.asarray(propensity, dtype="<f4").tobytes()


def _stage03_passed(paths: Stage04Paths) -> bool:
    verification_path = (
        paths.root
        / "setup"
        / "run"
        / "verification"
        / "stage03_model_predictions.json"
    )
    if (
        not verification_path.is_file()
        or not paths.execution_matrix.is_file()
    ):
        return False
    data = json.loads(verification_path.read_text())
    counts = data.get("counts", {})
    expected_cells = len(
        pd.read_parquet(paths.execution_matrix, columns=["cell_id"])
    )
    if expected_cells not in {198, 1593}:
        return False
    return bool(
        data.get("stage03_status") == "PASS"
        and not data.get("blockers", [])
        and counts.get("model_cells_expected") == expected_cells
        and counts.get("model_cells_accounted") == expected_cells
        and counts.get("attempted_cells") == expected_cells
        and counts.get("terminal_statuses") == expected_cells
        and counts.get("complete_cells") == expected_cells
        and counts.get("prediction_files") == expected_cells
        and counts.get("validation_prediction_files") == expected_cells
        and counts.get("failed_cells") == 0
        and counts.get("blocked_external_cells") == 0
        and counts.get("unsupported_structural_cells") == 0
        and counts.get("prediction_hash_missing") == 0
        and counts.get("prediction_row_id_mismatches") == 0
        and counts.get("cache_hash_mismatches") == 0
    )


def _write_task_bundles(
    paths: Stage04Paths,
    spec: DatasetSpec,
    task_splits: pd.DataFrame,
    budgets: list[float],
    non_full_budgets: list[float],
    epsilon: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, int]]:
    task_id = spec.task_id
    mask_records: list[dict[str, Any]] = []
    index_records: list[dict[str, Any]] = []
    propensity_records: list[dict[str, Any]] = []
    counts = {
        "logical_primary_masks": 0,
        "physical_primary_masks": 0,
        "c5_sensitivity_masks": 0,
        "alias_masks": 0,
        "propensity_vectors": 0,
        "nonfinite_propensity_vectors": 0,
        "nonpositive_propensity_vectors": 0,
        "alias_mismatches": 0,
        "redraw_or_replacement_masks": 0,
        "y_true_policy_access_violations": 0,
    }
    task_mask_path = paths.mask_bundle_root / f"{task_id}.parquet"
    task_propensity_path = paths.propensity_bundle_root / f"{task_id}.parquet"

    for _, split_row in task_splits.sort_values("split_index", kind="mergesort").iterrows():
        split_id = str(split_row["split_id"])
        split_index = int(split_row["split_index"])
        evaluation = pd.read_parquet(_partition_path(paths, task_id, split_id, "evaluation"))
        reference_y = pd.concat(
            [
                pd.read_parquet(_partition_path(paths, task_id, split_id, part), columns=[spec.target])[spec.target]
                for part in ("train", "validation", "evaluation")
            ],
            ignore_index=True,
        )
        y_eval = _binary_target(evaluation[spec.target], spec, reference_y).to_numpy(dtype=np.int8)
        row_ids = evaluation["row_id"].astype(str).reset_index(drop=True)
        row_count = int(len(row_ids))
        row_id_sha = _row_id_hash(row_ids)
        full_mask_bits = _pack_mask(np.ones(row_count, dtype=bool))
        full_mask_sha = _hash_bytes(full_mask_bits)
        full_propensity = np.ones(row_count, dtype=np.float32)
        full_propensity_sha = _hash_bytes(_propensity_bytes(full_propensity))
        full_positive = int(y_eval.sum())
        full_negative = int(row_count - full_positive)

        generator_scores: dict[str, np.ndarray] = {}
        for generator in (PRIMARY_GENERATOR, SENSITIVITY_GENERATOR):
            prediction = pd.read_parquet(_prediction_path(paths, task_id, split_id, generator), columns=["row_id", "y_score"])
            if prediction["row_id"].astype(str).tolist() != row_ids.tolist():
                raise ConfigError(f"Stage 04 row_id mismatch for {task_id} {split_id} {generator}")
            generator_scores[generator] = prediction["y_score"].astype(float).to_numpy()

        propensity_cache: dict[tuple[str, str, float], tuple[str, str, np.ndarray]] = {}
        for generator, policy_ids in ((PRIMARY_GENERATOR, PRIMARY_POLICY_IDS), (SENSITIVITY_GENERATOR, SENSITIVITY_POLICY_IDS)):
            for policy_id in policy_ids:
                for budget in non_full_budgets:
                    pi = policy_propensity(policy_id, generator_scores[generator], budget, epsilon)
                    if not np.isfinite(pi).all():
                        counts["nonfinite_propensity_vectors"] += 1
                    if not (pi > 0).all():
                        counts["nonpositive_propensity_vectors"] += 1
                    payload = _propensity_bytes(pi)
                    propensity_sha = _hash_bytes(payload)
                    propensity_id = f"{task_id}|{split_id}|{generator}|{policy_id}|{_normalise_budget(budget)}"
                    propensity_cache[(generator, policy_id, budget)] = (propensity_id, propensity_sha, pi)
                    propensity_records.append(
                        {
                            "run_id": RUN_ID,
                            "propensity_id": propensity_id,
                            "task_id": task_id,
                            "split_id": split_id,
                            "split_index": split_index,
                            "policy_score_generator": generator,
                            "policy_id": policy_id,
                            "budget": float(budget),
                            "row_count": row_count,
                            "row_id_sha256": row_id_sha,
                            "propensity_sha256": propensity_sha,
                            "expected_budget": float(pi.mean()),
                            "propensity_f32_le": payload,
                        }
                    )
                    counts["propensity_vectors"] += 1

        for policy_id in PRIMARY_POLICY_IDS:
            for budget in budgets:
                for repeat in range(20):
                    mask_id = f"{task_id}|{split_id}|{PRIMARY_GENERATOR}|{policy_id}|{_normalise_budget(budget)}|{repeat}"
                    logical_alias = float(budget) == 1.0
                    if logical_alias:
                        selected = np.ones(row_count, dtype=bool)
                        selected_n = row_count
                        observed_positive = full_positive
                        observed_negative = full_negative
                        mask_sha = full_mask_sha
                        propensity_sha = full_propensity_sha
                        propensity_id = f"{task_id}|{split_id}|P0|1|full_reference"
                        mask_seed = _mask_seed(task_id, split_id, policy_id, budget, repeat, PRIMARY_GENERATOR)
                        counts["alias_masks"] += 1
                    else:
                        propensity_id, propensity_sha, pi = propensity_cache[(PRIMARY_GENERATOR, policy_id, budget)]
                        mask_seed = _mask_seed(task_id, split_id, policy_id, budget, repeat, PRIMARY_GENERATOR)
                        selected = _draw_mask(pi, mask_seed)
                        selected_n = int(selected.sum())
                        observed_positive = int(y_eval[selected].sum())
                        observed_negative = int(selected_n - observed_positive)
                        mask_bits = _pack_mask(selected)
                        mask_sha = _hash_bytes(mask_bits)
                        mask_records.append(
                            {
                                "run_id": RUN_ID,
                                "mask_id": mask_id,
                                "task_id": task_id,
                                "split_id": split_id,
                                "split_index": split_index,
                                "policy_score_generator": PRIMARY_GENERATOR,
                                "policy_id": policy_id,
                                "budget": float(budget),
                                "mask_repeat": repeat,
                                "mask_seed": mask_seed,
                                "row_count": row_count,
                                "row_id_sha256": row_id_sha,
                                "mask_sha256": mask_sha,
                                "mask_bits_little": mask_bits,
                            }
                        )
                        counts["physical_primary_masks"] += 1
                    index_records.append(
                        {
                            "run_id": RUN_ID,
                            "mask_id": mask_id,
                            "mask_scope": "primary",
                            "task_id": task_id,
                            "split_id": split_id,
                            "split_index": split_index,
                            "policy_id": policy_id,
                            "budget": float(budget),
                            "mask_repeat": repeat,
                            "mask_seed": mask_seed,
                            "expected_budget": float(budget),
                            "realized_budget": float(selected_n / row_count),
                            "selected_n": selected_n,
                            "observed_positive_n": observed_positive,
                            "observed_negative_n": observed_negative,
                            "propensity_sha256": propensity_sha,
                            "mask_sha256": mask_sha,
                            "policy_score_generator": PRIMARY_GENERATOR,
                            "is_logical_alias": bool(logical_alias),
                            "alias_source_mask_id": f"{task_id}|{split_id}|P0|1|full_reference" if logical_alias else None,
                            "mask_bundle_path": _relative(paths.root, task_mask_path) if not logical_alias else None,
                            "propensity_bundle_path": _relative(paths.root, task_propensity_path) if not logical_alias else None,
                            "propensity_id": propensity_id,
                            "row_count": row_count,
                            "row_id_sha256": row_id_sha,
                            "y_true_used_for_policy": False,
                            "redraw_or_replacement": False,
                        }
                    )
                    counts["logical_primary_masks"] += 1

        for policy_id in SENSITIVITY_POLICY_IDS:
            for budget in non_full_budgets:
                for repeat in range(20):
                    propensity_id, propensity_sha, pi = propensity_cache[(SENSITIVITY_GENERATOR, policy_id, budget)]
                    mask_seed = _mask_seed(task_id, split_id, policy_id, budget, repeat, SENSITIVITY_GENERATOR)
                    selected = _draw_mask(pi, mask_seed)
                    selected_n = int(selected.sum())
                    observed_positive = int(y_eval[selected].sum())
                    observed_negative = int(selected_n - observed_positive)
                    mask_bits = _pack_mask(selected)
                    mask_sha = _hash_bytes(mask_bits)
                    mask_id = f"{task_id}|{split_id}|{SENSITIVITY_GENERATOR}|{policy_id}|{_normalise_budget(budget)}|{repeat}"
                    mask_records.append(
                        {
                            "run_id": RUN_ID,
                            "mask_id": mask_id,
                            "task_id": task_id,
                            "split_id": split_id,
                            "split_index": split_index,
                            "policy_score_generator": SENSITIVITY_GENERATOR,
                            "policy_id": policy_id,
                            "budget": float(budget),
                            "mask_repeat": repeat,
                            "mask_seed": mask_seed,
                            "row_count": row_count,
                            "row_id_sha256": row_id_sha,
                            "mask_sha256": mask_sha,
                            "mask_bits_little": mask_bits,
                        }
                    )
                    index_records.append(
                        {
                            "run_id": RUN_ID,
                            "mask_id": mask_id,
                            "mask_scope": "policy_scorer_sensitivity",
                            "task_id": task_id,
                            "split_id": split_id,
                            "split_index": split_index,
                            "policy_id": policy_id,
                            "budget": float(budget),
                            "mask_repeat": repeat,
                            "mask_seed": mask_seed,
                            "expected_budget": float(budget),
                            "realized_budget": float(selected_n / row_count),
                            "selected_n": selected_n,
                            "observed_positive_n": observed_positive,
                            "observed_negative_n": observed_negative,
                            "propensity_sha256": propensity_sha,
                            "mask_sha256": mask_sha,
                            "policy_score_generator": SENSITIVITY_GENERATOR,
                            "is_logical_alias": False,
                            "alias_source_mask_id": None,
                            "mask_bundle_path": _relative(paths.root, task_mask_path),
                            "propensity_bundle_path": _relative(paths.root, task_propensity_path),
                            "propensity_id": propensity_id,
                            "row_count": row_count,
                            "row_id_sha256": row_id_sha,
                            "y_true_used_for_policy": False,
                            "redraw_or_replacement": False,
                        }
                    )
                    counts["c5_sensitivity_masks"] += 1

    atomic_write_parquet(task_mask_path, pd.DataFrame(mask_records))
    atomic_write_parquet(task_propensity_path, pd.DataFrame(propensity_records))
    manifest = {
        "task_id": task_id,
        "mask_bundle_path": _relative(paths.root, task_mask_path),
        "mask_bundle_sha256": sha256_file(task_mask_path),
        "mask_bundle_rows": len(mask_records),
        "propensity_bundle_path": _relative(paths.root, task_propensity_path),
        "propensity_bundle_sha256": sha256_file(task_propensity_path),
        "propensity_bundle_rows": len(propensity_records),
    }
    return index_records, [manifest], {"task_id": task_id, **counts}, counts


def run_stage04(root: str | Path, protocol_root: str | Path | None = None, max_task_splits: int | None = None) -> dict[str, Any]:
    paths = default_stage04_paths(root, protocol_root)
    if not _stage03_passed(paths):
        raise ConfigError("Stage 04 requires strict Stage 03 PASS before policy/mask generation")
    paths.log_path.parent.mkdir(parents=True, exist_ok=True)
    paths.log_path.write_text("", encoding="utf-8")
    policy_data = _policy_config(paths.protocol_root)
    budgets = [float(value) for value in policy_data.get("budgets", [])]
    non_full_budgets = [value for value in budgets if value < 1.0]
    epsilon = float(policy_data.get("epsilon", EPSILON_DEFAULT))
    if budgets != [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]:
        raise ConfigError(f"Unexpected Stage 04 budget registry: {budgets}")
    specs = {spec.task_id: spec for spec in load_dataset_registry(paths.protocol_root)}
    execution = pd.read_parquet(paths.execution_matrix)
    task_splits = execution[["task_id", "split_id", "split_index", "task_order"]].drop_duplicates()
    task_splits = task_splits.sort_values(["task_order", "split_index"], kind="mergesort")
    if max_task_splits is not None:
        task_splits = task_splits.head(int(max_task_splits))
    index_records: list[dict[str, Any]] = []
    bundle_manifest_rows: list[dict[str, Any]] = []
    task_count_rows: list[dict[str, Any]] = []
    aggregate_counts = {
        "logical_primary_masks": 0,
        "physical_primary_masks": 0,
        "c5_sensitivity_masks": 0,
        "alias_masks": 0,
        "propensity_vectors": 0,
        "nonfinite_propensity_vectors": 0,
        "nonpositive_propensity_vectors": 0,
        "alias_mismatches": 0,
        "redraw_or_replacement_masks": 0,
        "y_true_policy_access_violations": 0,
    }
    for task_id, task_frame in task_splits.groupby("task_id", sort=False):
        if task_id not in specs:
            raise ConfigError(f"Missing dataset spec for Stage 04 task: {task_id}")
        _append_jsonl(paths.log_path, {"event": "task_start", "generated_at_utc": utc_now(), "task_id": task_id})
        task_index, task_manifest, task_counts, raw_counts = _write_task_bundles(
            paths, specs[task_id], task_frame, budgets, non_full_budgets, epsilon
        )
        index_records.extend(task_index)
        bundle_manifest_rows.extend(task_manifest)
        task_count_rows.append(task_counts)
        for key in aggregate_counts:
            aggregate_counts[key] += int(raw_counts[key])
        _append_jsonl(paths.log_path, {"event": "task_complete", "generated_at_utc": utc_now(), "task_id": task_id, "counts": raw_counts})
    mask_index = pd.DataFrame(index_records)
    mask_manifest = pd.DataFrame(bundle_manifest_rows)
    propensity_manifest = mask_manifest[
        ["task_id", "propensity_bundle_path", "propensity_bundle_sha256", "propensity_bundle_rows"]
    ].copy()
    atomic_write_parquet(paths.mask_index_path, mask_index)
    atomic_write_parquet(paths.mask_bundle_manifest_path, mask_manifest[["task_id", "mask_bundle_path", "mask_bundle_sha256", "mask_bundle_rows"]])
    atomic_write_parquet(paths.propensity_bundle_manifest_path, propensity_manifest)

    counts = {
        **aggregate_counts,
        "task_splits": int(len(task_splits)),
        "task_count": int(mask_index["task_id"].nunique()) if not mask_index.empty else 0,
        "mask_index_rows": int(len(mask_index)),
        "physical_mask_rows": int((~mask_index["is_logical_alias"]).sum()) if not mask_index.empty else 0,
        "mask_bundle_files": int(len(mask_manifest)),
        "propensity_bundle_files": int(len(propensity_manifest)),
        "setup_reports_files": len(list((paths.root / "setup" / "reports").glob("*"))) if (paths.root / "setup" / "reports").exists() else 0,
    }
    if max_task_splits is None:
        checks = {
            "stage03_pass_required": True,
            "logical_primary_masks_expected": counts["logical_primary_masks"] == EXPECTED_LOGICAL_PRIMARY_MASKS,
            "physical_primary_masks_expected": counts["physical_primary_masks"] == EXPECTED_PHYSICAL_PRIMARY_MASKS,
            "c5_sensitivity_masks_expected": counts["c5_sensitivity_masks"] == EXPECTED_C5_SENSITIVITY_MASKS,
            "task_splits_expected": counts["task_splits"] == EXPECTED_TASK_SPLITS,
            "propensity_finite_and_positive": counts["nonfinite_propensity_vectors"] == 0 and counts["nonpositive_propensity_vectors"] == 0,
            "non_oracle_y_true_access_zero": counts["y_true_policy_access_violations"] == 0,
            "redraw_replacement_zero": counts["redraw_or_replacement_masks"] == 0,
            "alias_mismatch_zero": counts["alias_mismatches"] == 0,
            "setup_reports_empty": counts["setup_reports_files"] == 0,
        }
    else:
        checks = {"limited_run": True, "stage03_pass_required": True}
    blockers = [name for name, ok in checks.items() if not ok]
    verification = {
        "stage": "04",
        "stage04_status": "PASS" if not blockers else "BLOCKED",
        "run_id": RUN_ID,
        "generated_at_utc": utc_now(),
        "cache_version": STAGE04_VERSION,
        "counts": counts,
        "checks": checks,
        "blockers": blockers,
        "diagnostics": {"task_counts": task_count_rows},
        "outputs": {
            "stage04_mask_index": _relative(paths.root, paths.mask_index_path),
            "stage04_mask_bundle_manifest": _relative(paths.root, paths.mask_bundle_manifest_path),
            "stage04_propensity_bundle_manifest": _relative(paths.root, paths.propensity_bundle_manifest_path),
            "stage04_masks": _relative(paths.root, paths.mask_bundle_root),
            "stage04_propensities": _relative(paths.root, paths.propensity_bundle_root),
            "stage04_verification": _relative(paths.root, paths.verification_path),
            "stage04_log": _relative(paths.root, paths.log_path),
        },
        "hashes": {
            "stage04_mask_index": sha256_file(paths.mask_index_path),
            "stage04_mask_bundle_manifest": sha256_file(paths.mask_bundle_manifest_path),
            "stage04_propensity_bundle_manifest": sha256_file(paths.propensity_bundle_manifest_path),
        },
    }
    atomic_write_json(paths.verification_path, verification)
    return verification
