from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import lru_cache
from importlib import import_module
from importlib import metadata
from pathlib import Path
from typing import Any
import json
import gc
import ctypes
import math
import multiprocessing
import os
import sys

import numpy as np
import pandas as pd

from .config import ConfigError, load_yaml
from .hashing import sha256_file, sha256_json
from .io import atomic_write_json, atomic_write_parquet, atomic_write_text
from .model_runtime import enforce_tabicl_normalization_order
from .registries import (
    DatasetSpec,
    ModelSpec,
    load_dataset_registry,
    load_metric_registry,
    load_model_registry,
)
from .resources import load_resources
from .seeds import model_seed
from .stage02 import RUN_ID, load_json
from .stage_layout import derived_stage_root
from .status import CellStatus
from .submitted_value_checks import record_only, record_prediction_cell


STAGE03_VERSION = "stage03-model-predictions-v4-scheduler-bound-cache"
EXPECTED_MODEL_CELLS = 1593
FOUNDATION_MODEL_IDS = {"F1", "F2"}
APPROVED_CHECKPOINTS = {
    "F1": {
        "filename": "tabpfn-v2.5-classifier-v2.5_default-2.ckpt",
        "size_bytes": 42929867,
        "sha256": "2d0fbd257a5a274f2a219836d5a68e9c27224845936b4685d85dd42e2b8092aa",
        "version_token": "v2.5",
    },
    "F2": {
        "filename": "tabicl-classifier-v2-20260212.ckpt",
        "size_bytes": 110368038,
        "sha256": "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0",
        "version_token": "v2-20260212",
    },
}
PREDICTION_COLUMNS = (
    "run_id",
    "cell_id",
    "task_id",
    "split_id",
    "split_index",
    "model_id",
    "row_id",
    "y_score",
    "y_pred",
)
HIGH_MEMORY_WORK_UNITS = 250_000_000


@dataclass(frozen=True)
class Stage03Paths:
    root: Path
    protocol_root: Path
    resource_config_path: Path
    execution_matrix: Path
    dataset_index: Path
    split_index: Path
    dataset_cache_root: Path
    derived_root: Path
    prediction_root: Path
    validation_prediction_root: Path
    manifest_path: Path
    verification_path: Path
    log_path: Path
    state_path: Path


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def default_stage03_paths(root: str | Path, protocol_root: str | Path | None = None) -> Stage03Paths:
    base = Path(root).resolve()
    protocol = Path(protocol_root).resolve() if protocol_root else base / "protocol"
    derived = derived_stage_root(base, 3)
    return Stage03Paths(
        root=base,
        protocol_root=protocol,
        resource_config_path=protocol.parent / "configs" / "resources.json",
        execution_matrix=base / "setup" / "run" / "manifests" / "execution_matrix.parquet",
        dataset_index=base / "setup" / "run" / "manifests" / "stage02_dataset_index.parquet",
        split_index=base / "setup" / "run" / "manifests" / "stage02_split_index.parquet",
        dataset_cache_root=base / "setup" / "run" / "cache" / "datasets",
        derived_root=derived,
        prediction_root=derived / "predictions",
        validation_prediction_root=derived / "validation_predictions",
        manifest_path=base / "setup" / "run" / "manifests" / "stage03_model_run_index.parquet",
        verification_path=base / "setup" / "run" / "verification" / "stage03_model_predictions.json",
        log_path=base / "setup" / "run" / "logs" / "stage03_model_predictions.log",
        state_path=base / "setup" / "run" / "state" / "run_state.json",
    )


def _relative_or_none(root: Path, path: Path | None) -> str | None:
    if path is None:
        return None
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, default=str) + "\n")


def _active_stage_prefix() -> str:
    index = os.environ.get("SLMR_ACTIVE_STAGE_INDEX", "??")
    total = os.environ.get("SLMR_ACTIVE_STAGE_TOTAL", "??")
    name = os.environ.get(
        "SLMR_ACTIVE_STAGE_NAME",
        "models_and_predictions",
    )
    try:
        index = f"{int(index):02d}"
        total = f"{int(total):02d}"
    except ValueError:
        pass
    return f"[{index}/{total} {name}]"


def _cell_progress(
    *,
    state: str,
    completed: int,
    total: int,
    cell: dict[str, Any],
    detail: str | None = None,
) -> None:
    remaining = max(0, total - completed)
    identity = (
        f"{cell['task_id']}/{cell['split_id']}/{cell['model_id']}"
    )
    device = str(cell.get("planned_device_lane", "cpu"))
    suffix = f" | {detail}" if detail else ""
    print(
        f"{_active_stage_prefix()} [CELL {state}] "
        f"{completed:04d}/{total:04d} {identity} -> {device} | "
        f"remaining={remaining}{suffix}",
        file=sys.stderr,
        flush=True,
    )


def _balanced_cell_lanes(
    cells: list[dict[str, Any]],
    lane_names: list[str],
) -> dict[str, list[dict[str, Any]]]:
    """Assign independent cells to stable least-loaded worker lanes."""

    if not lane_names:
        return {}
    lanes = {lane: [] for lane in lane_names}
    loads = {lane: 0 for lane in lane_names}
    ordered = sorted(
        cells,
        key=lambda cell: (
            -int(cell.get("estimated_work_units", 0)),
            int(cell.get("task_order", 0)),
            int(cell.get("split_index", 0)),
            int(cell.get("model_order", 0)),
            str(cell.get("cell_id", "")),
        ),
    )
    for cell in ordered:
        lane = min(lane_names, key=lambda item: (loads[item], item))
        lanes[lane].append(cell)
        loads[lane] += max(1, int(cell.get("estimated_work_units", 0)))
    return lanes


def _shared_gpu_queue(
    cells: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return one stable largest-work-first queue shared by all GPU lanes."""

    return sorted(
        cells,
        key=lambda cell: (
            -int(cell.get("estimated_work_units", 0)),
            int(cell.get("task_order", 0)),
            int(cell.get("split_index", 0)),
            int(cell.get("model_order", 0)),
            str(cell.get("cell_id", "")),
        ),
    )


def _claim_shared_gpu_cell(
    pending: list[dict[str, Any]],
    position: int,
    lane: str,
) -> tuple[dict[str, Any] | None, int]:
    """Assign the next pending foundation cell to the GPU that became free."""

    if position >= len(pending):
        return None, position
    cell = dict(pending[position])
    cell["planned_device_lane"] = lane
    cell["planned_device_reason"] = "dynamic_shared_gpu_queue"
    return cell, position + 1


def _partition_scheduler_cells(
    records: list[dict[str, Any]],
    scheduler: str,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Split the scientific cell domain into disjoint scheduler-owned groups."""

    if scheduler == "canonical":
        return list(records), [], [], []
    if scheduler != "accelerated":
        raise ConfigError(
            "prediction scheduler must be canonical or accelerated"
        )
    high_memory = [
        cell
        for cell in records
        if int(cell.get("estimated_work_units", 0))
        >= HIGH_MEMORY_WORK_UNITS
    ]
    high_memory_ids = {str(cell["cell_id"]) for cell in high_memory}
    foundation = [
        cell
        for cell in records
        if str(cell["model_id"]) in FOUNDATION_MODEL_IDS
        and str(cell["cell_id"]) not in high_memory_ids
    ]
    foundation_ids = {str(cell["cell_id"]) for cell in foundation}
    classical = [
        cell
        for cell in records
        if str(cell["cell_id"]) not in high_memory_ids
        and str(cell["cell_id"]) not in foundation_ids
    ]
    return [], classical, foundation, high_memory


def _release_cell_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    if os.name != "nt":
        try:
            ctypes.CDLL(None).malloc_trim(0)
        except (AttributeError, OSError):
            pass


def _raw_model_configs(protocol_root: Path) -> dict[str, dict[str, Any]]:
    data = load_yaml(protocol_root / "configs" / "models.yaml")
    return {str(model["id"]): dict(model) for model in data.get("models", [])}


def _installed_version(package: str) -> str | None:
    try:
        return str(metadata.version(package))
    except metadata.PackageNotFoundError:
        pass
    module_name = {"scikit-learn": "sklearn"}.get(package, package)
    try:
        module = import_module(module_name)
    except Exception:
        return None
    version = getattr(module, "__version__", None)
    return str(version) if version is not None else None


def _cuda_inventory() -> dict[str, Any]:
    try:
        import torch
    except Exception:
        return {"cuda_available": False, "cuda_device_count": 0, "cuda_devices": []}
    count = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    return {
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": count,
        "cuda_devices": [f"cuda:{idx}" for idx in range(count)],
    }


def _checkpoint_candidates(paths: Stage03Paths, model_id: str, filename: str) -> list[Path]:
    configured_root = Path(
        os.environ.get("SLMR_CHECKPOINT_ROOT", paths.root / "checkpoints")
    ).expanduser()
    subdir = "tabpfn_2_5" if model_id == "F1" else "tabicl_v2"
    return [
        configured_root / filename,
        configured_root / subdir / filename,
    ]


def _checkpoint_probe(paths: Stage03Paths, model: ModelSpec) -> dict[str, Any]:
    if not model.checkpoint_filename:
        return {
            "checkpoint_required": False,
            "checkpoint_path": None,
            "checkpoint_actual_sha256": None,
            "checkpoint_actual_size_bytes": None,
            "checkpoint_expected_size_bytes": None,
            "checkpoint_version_evidence": None,
            "checkpoint_mismatch": False,
            "checkpoint_status_detail": None,
        }
    approved = APPROVED_CHECKPOINTS.get(model.model_id)
    if approved is None:
        return {
            "checkpoint_required": True,
            "checkpoint_path": None,
            "checkpoint_actual_sha256": None,
            "checkpoint_actual_size_bytes": None,
            "checkpoint_expected_size_bytes": None,
            "checkpoint_version_evidence": None,
            "checkpoint_mismatch": True,
            "checkpoint_status_detail": "foundation_checkpoint_model_not_approved",
        }
    if model.checkpoint_filename != approved["filename"]:
        return {
            "checkpoint_required": True,
            "checkpoint_path": None,
            "checkpoint_actual_sha256": None,
            "checkpoint_actual_size_bytes": None,
            "checkpoint_expected_size_bytes": approved["size_bytes"],
            "checkpoint_version_evidence": None,
            "checkpoint_mismatch": True,
            "checkpoint_status_detail": "checkpoint_filename_mismatch",
        }
    found = next(
        (
            path
            for path in _checkpoint_candidates(
                paths, model.model_id, str(approved["filename"])
            )
            if path.is_file()
        ),
        None,
    )
    if found is None:
        candidates = _checkpoint_candidates(
            paths, model.model_id, str(approved["filename"])
        )
        found = candidates[0]
    if not found.is_file():
        return {
            "checkpoint_required": True,
            "checkpoint_path": None,
            "checkpoint_actual_sha256": None,
            "checkpoint_actual_size_bytes": None,
            "checkpoint_expected_size_bytes": approved["size_bytes"],
            "checkpoint_version_evidence": None,
            "checkpoint_mismatch": False,
            "checkpoint_status_detail": "foundation_checkpoint_not_present_no_fallback",
        }
    actual = sha256_file(found)
    actual_size = found.stat().st_size
    expected_sha = str(approved["sha256"])
    version_ok = str(approved["version_token"]) in model.checkpoint_filename and bool(model.requested_version)
    mismatch = actual != expected_sha or actual_size != int(approved["size_bytes"]) or not version_ok
    detail = None
    if actual != expected_sha:
        detail = "checkpoint_sha256_mismatch"
    elif actual_size != int(approved["size_bytes"]):
        detail = "checkpoint_size_mismatch"
    elif not version_ok:
        detail = "checkpoint_version_evidence_missing"
    return {
        "checkpoint_required": True,
        "checkpoint_path": found,
        "checkpoint_actual_sha256": actual,
        "checkpoint_actual_size_bytes": actual_size,
        "checkpoint_expected_size_bytes": int(approved["size_bytes"]),
        "checkpoint_version_evidence": f"requested_version={model.requested_version};filename_contains={approved['version_token']}",
        "checkpoint_mismatch": mismatch,
        "checkpoint_status_detail": detail,
    }


def _actual_device(paths: Stage03Paths, model: ModelSpec, planned: str, cuda: dict[str, Any]) -> tuple[str | None, str | None, bool]:
    if model.model_id.startswith("C"):
        return "cpu", None, False
    checkpoint = _checkpoint_probe(paths, model)
    if checkpoint["checkpoint_status_detail"]:
        return None, str(checkpoint["checkpoint_status_detail"]), False
    if planned == "cpu":
        return "cpu", None, False
    if planned not in set(cuda["cuda_devices"]):
        return None, f"{planned}_unavailable", False
    return planned, None, False


def _partition_candidates(paths: Stage03Paths, task_id: str, split_id: str, split_index: int, partition: str) -> list[Path]:
    safe_split_id = split_id.replace("::", "__")
    split_name = f"split_{split_index:02d}"
    partition_root = derived_stage_root(paths.root, 2) / "partitions"
    return [
        partition_root / task_id / safe_split_id / f"{partition}.parquet",
        partition_root / task_id / split_name / f"{partition}.parquet",
    ]


def find_partition_paths(paths: Stage03Paths, task_id: str, split_id: str, split_index: int) -> dict[str, Path] | None:
    found: dict[str, Path] = {}
    for partition in ("train", "validation", "evaluation"):
        path = next((candidate for candidate in _partition_candidates(paths, task_id, split_id, split_index, partition) if candidate.is_file()), None)
        if path is None:
            return None
        found[partition] = path
    return found


def _prediction_path(paths: Stage03Paths, task_id: str, split_id: str, model_id: str) -> Path:
    safe_split_id = split_id.replace("::", "__")
    return paths.prediction_root / task_id / safe_split_id / f"{model_id}.parquet"


def _validation_prediction_path(
    paths: Stage03Paths,
    task_id: str,
    split_id: str,
    model_id: str,
) -> Path:
    safe_split_id = split_id.replace("::", "__")
    return paths.validation_prediction_root / task_id / safe_split_id / f"{model_id}.parquet"


def _prediction_cache_metadata_path(prediction_path: Path) -> Path:
    return prediction_path.with_suffix(".cache.json")


@lru_cache(maxsize=4)
def _prediction_guard_contract(
    package_root_text: str,
) -> tuple[dict[str, Any], dict[tuple[str, str, str], list[dict[str, Any]]]]:
    package_root = Path(package_root_text)
    config = load_json(package_root / "configs" / "prediction_guard.json")
    contract_path = package_root / str(config["contract_path"])
    if not contract_path.is_file():
        raise ConfigError(
            f"Prediction guard contract missing: {contract_path}"
        )
    actual_hash = sha256_file(contract_path)
    if actual_hash != str(config["contract_sha256"]):
        raise ConfigError(
            "Prediction guard contract hash mismatch: "
            f"{actual_hash}!={config['contract_sha256']}"
        )
    frame = pd.read_parquet(contract_path)
    if len(frame) != int(config["contract_rows"]):
        raise ConfigError(
            f"Prediction guard row count mismatch: {len(frame)}"
        )
    required_columns = {
        "task_id",
        "split_id",
        "model_id",
        "metric_id",
        "reference_metric_value",
        "reference_metric_valid",
        "reference_undefined_reason",
        "deployment_threshold",
    }
    missing_columns = sorted(required_columns - set(frame.columns))
    if missing_columns:
        raise ConfigError(
            "Prediction guard contract columns missing: "
            + ", ".join(missing_columns)
        )
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for key, part in frame.groupby(
        ["task_id", "split_id", "model_id"],
        sort=False,
    ):
        if len(part) != int(config["metrics_per_cell"]):
            raise ConfigError(
                "Prediction guard metric count mismatch for "
                f"{key}: {len(part)}"
            )
        if int(part["metric_id"].nunique(dropna=False)) != len(part):
            raise ConfigError(
                f"Prediction guard metric ids are not unique for {key}"
            )
        thresholds = pd.to_numeric(
            part["deployment_threshold"],
            errors="coerce",
        )
        if thresholds.isna().any() or int(thresholds.nunique()) != 1:
            raise ConfigError(
                "Prediction guard deployment threshold is not singular "
                f"for {key}"
            )
        grouped[
            (str(key[0]), str(key[1]), str(key[2]))
        ] = part.sort_values("metric_id", kind="mergesort").to_dict(
            "records"
        )
    if len(grouped) != int(config["contract_cells"]):
        raise ConfigError(
            f"Prediction guard cell count mismatch: {len(grouped)}"
        )
    return config, grouped


def _undefined_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value)


def _compare_prediction_metrics(
    actual: dict[str, dict[str, Any]],
    expected_rows: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    final_tolerance = config["final_paper_tolerance"]
    absolute_tolerance = float(final_tolerance["absolute"])
    relative_tolerance = float(final_tolerance["relative"])
    warning_limit = float(
        config["early_guard"]["warning_max_absolute_difference"]
    )
    fatal_limit = float(
        config["early_guard"].get(
            "fatal_above_absolute_difference",
            warning_limit,
        )
    )
    if warning_limit < 0.0 or fatal_limit < warning_limit:
        raise ConfigError(
            "Prediction guard boundaries require "
            "0 <= warning_max_absolute_difference <= "
            "fatal_above_absolute_difference"
        )
    warnings: list[str] = []
    failures: list[str] = []
    max_difference = 0.0
    comparisons: list[dict[str, Any]] = []
    for expected in expected_rows:
        metric_id = str(expected["metric_id"])
        observed = actual.get(metric_id)
        if observed is None:
            failures.append(f"metric_missing:{metric_id}")
            continue
        expected_valid = bool(expected["reference_metric_valid"])
        observed_valid = bool(observed["valid"])
        expected_undefined = _undefined_text(
            expected["reference_undefined_reason"]
        )
        observed_undefined = _undefined_text(observed["undefined_reason"])
        if expected_valid != observed_valid:
            failures.append(
                f"metric_validity:{metric_id}:"
                f"{observed_valid}!={expected_valid}"
            )
            continue
        if expected_undefined != observed_undefined:
            failures.append(
                f"metric_undefined_reason:{metric_id}:"
                f"{observed_undefined}!={expected_undefined}"
            )
            continue
        if not expected_valid:
            continue
        expected_value = float(expected["reference_metric_value"])
        observed_value = float(observed["value"])
        difference = abs(observed_value - expected_value)
        max_difference = max(max_difference, difference)
        within_final = math.isclose(
            observed_value,
            expected_value,
            abs_tol=absolute_tolerance,
            rel_tol=relative_tolerance,
        )
        comparisons.append(
            {
                "metric_id": metric_id,
                "expected": expected_value,
                "actual": observed_value,
                "absolute_difference": difference,
                "within_final_paper_tolerance": within_final,
            }
        )
        if within_final:
            continue
        message = (
            f"{metric_id}:actual={observed_value:.12g}:"
            f"expected={expected_value:.12g}:abs_diff={difference:.12g}"
        )
        if difference <= warning_limit:
            warnings.append(message)
        elif difference <= fatal_limit:
            warnings.append("moderate_drift:" + message)
        else:
            failures.append(message)
    return {
        "status": (
            "FAIL"
            if failures
            else "WARNING"
            if warnings
            else "PASS"
        ),
        "fatal": bool(failures),
        "warnings": warnings,
        "failures": failures,
        "max_absolute_difference": max_difference,
        "metric_comparisons": comparisons,
    }


def _prediction_guard(
    paths: Stage03Paths,
    spec: DatasetSpec,
    cell: dict[str, Any],
    predictions: pd.DataFrame,
    validation_predictions: pd.DataFrame,
    partition_paths: dict[str, Path],
) -> dict[str, Any]:
    config, contract = _prediction_guard_contract(
        str(paths.protocol_root.parent.resolve())
    )
    key = (
        spec.task_id,
        str(cell["split_id"]),
        str(cell["model_id"]),
    )
    expected_rows = contract.get(key)
    if expected_rows is None:
        return {
            "status": "FAIL",
            "fatal": True,
            "warnings": [],
            "failures": [f"prediction_guard_cell_missing:{key}"],
            "max_absolute_difference": None,
        }

    target_parts = [
        pd.read_parquet(path, columns=[spec.target])[spec.target]
        for path in (
            partition_paths["train"],
            partition_paths["validation"],
            partition_paths["evaluation"],
        )
    ]
    reference_y = pd.concat(target_parts, ignore_index=True)
    validation_y = _binary_target(
        target_parts[1],
        spec,
        reference_y,
    ).to_numpy(dtype=np.int8)
    evaluation_y = _binary_target(
        target_parts[2],
        spec,
        reference_y,
    ).to_numpy(dtype=np.int8)
    validation_scores = validation_predictions["y_score"].to_numpy(
        dtype=np.float64
    )
    evaluation_scores = predictions["y_score"].to_numpy(dtype=np.float64)

    from .stage05 import _best_validation_threshold, compute_metric_set

    threshold_info = _best_validation_threshold(
        validation_y,
        validation_scores,
    )
    metric_specs = {
        metric.metric_id: metric
        for metric in load_metric_registry(paths.protocol_root)
    }
    actual = compute_metric_set(
        evaluation_y,
        evaluation_scores,
        metric_specs,
        float(threshold_info["deployment_threshold"]),
    )
    comparison = _compare_prediction_metrics(
        actual,
        expected_rows,
        config,
    )
    actual_threshold = float(threshold_info["deployment_threshold"])
    expected_threshold = float(expected_rows[0]["deployment_threshold"])
    threshold_difference = abs(actual_threshold - expected_threshold)
    threshold_tolerance = float(
        config["early_guard"].get(
            "deployment_threshold_absolute_tolerance",
            1.0e-12,
        )
    )
    comparison["deployment_threshold"] = actual_threshold
    comparison["expected_deployment_threshold"] = expected_threshold
    comparison["deployment_threshold_absolute_difference"] = (
        threshold_difference
    )
    comparison["max_absolute_difference"] = max(
        float(comparison["max_absolute_difference"]),
        threshold_difference,
    )
    if threshold_difference > threshold_tolerance:
        message = (
            "deployment_threshold:"
            f"actual={actual_threshold:.12g}:"
            f"expected={expected_threshold:.12g}:"
            f"abs_diff={threshold_difference:.12g}"
        )
        fatal_limit = float(
            config["early_guard"][
                "fatal_above_absolute_difference"
            ]
        )
        if threshold_difference <= fatal_limit:
            comparison["warnings"].append(message)
        else:
            comparison["failures"].append(message)
    comparison["fatal"] = bool(comparison["failures"])
    comparison["status"] = (
        "FAIL"
        if comparison["failures"]
        else "WARNING"
        if comparison["warnings"]
        else "PASS"
    )
    return comparison


def validate_prediction_frame(frame: pd.DataFrame, expected_rows: int | None = None, expected_row_ids: list[str] | None = None) -> dict[str, Any]:
    missing = [column for column in PREDICTION_COLUMNS if column not in frame.columns]
    row_id_missing = "row_id" not in frame.columns or frame["row_id"].isna().any()
    duplicate_rows = int(frame["row_id"].duplicated().sum()) if "row_id" in frame.columns else len(frame)
    score_bad = False
    if "y_score" in frame.columns:
        scores = pd.to_numeric(frame["y_score"], errors="coerce")
        score_bad = bool(scores.isna().any() or ((scores < 0) | (scores > 1)).any())
    pred_bad = False
    if "y_pred" in frame.columns:
        pred_values = pd.to_numeric(frame["y_pred"], errors="coerce")
        preds = set(pred_values.dropna().astype(int).tolist())
        pred_bad = bool(pred_values.isna().any() or not preds.issubset({0, 1}))
    count_bad = expected_rows is not None and len(frame) != expected_rows
    expected_id_bad = False
    if expected_row_ids is not None and "row_id" in frame.columns:
        expected_id_bad = frame["row_id"].astype(str).tolist() != [str(value) for value in expected_row_ids]
    mismatch = bool(missing or row_id_missing or duplicate_rows or score_bad or pred_bad or count_bad or expected_id_bad)
    return {
        "missing_columns": missing,
        "row_id_missing": bool(row_id_missing),
        "duplicate_row_ids": duplicate_rows,
        "score_out_of_range_or_nan": bool(score_bad),
        "prediction_label_invalid": bool(pred_bad),
        "row_count_mismatch": bool(count_bad),
        "expected_row_id_sequence_mismatch": bool(expected_id_bad),
        "row_id_mismatch": int(mismatch),
    }


def _positive_label_tokens(positive_class: str) -> set[str]:
    value = str(positive_class).strip()
    tokens = {value, value.lower()}
    if "(" in value and value.endswith(")"):
        prefix, suffix = value.rsplit("(", 1)
        prefix = prefix.strip()
        tokens.add(prefix)
        tokens.add(prefix.lower())
        if " " in prefix:
            tail = prefix.rsplit(" ", 1)[-1].strip()
            tokens.add(tail)
            tokens.add(tail.lower())
        tokens.add(suffix[:-1].strip())
    if value.startswith("{") and value.endswith("}"):
        for token in value[1:-1].split(","):
            tokens.add(token.strip())
            tokens.add(token.strip().lower())
    numeric_tokens = set()
    for token in tokens:
        try:
            numeric_tokens.add(str(float(token)))
        except ValueError:
            pass
    tokens.update(numeric_tokens)
    return {token for token in tokens if token != ""}


def _normalised_label_series(y: pd.Series) -> pd.Series:
    return y.map(lambda value: str(value).strip())


def _resolve_positive_mask(y: pd.Series, spec: DatasetSpec, reference_y: pd.Series | None = None) -> pd.Series:
    tokens = _positive_label_tokens(spec.positive_class)
    labels = _normalised_label_series(y)
    reference = _normalised_label_series(reference_y if reference_y is not None else y)
    expected_positive = int(spec.positive_n) if spec.positive_n is not None else None

    def token_match(value: str) -> bool:
        return value in tokens or value.lower() in tokens

    if expected_positive is not None and len(reference) == int(spec.n):
        reference_mask = reference.map(token_match)
        matched = int(reference_mask.sum())
        if matched == expected_positive:
            return labels.map(token_match)
        if len(reference) - matched == expected_positive:
            return labels.map(lambda value: not token_match(value))
        value_counts = reference.value_counts(dropna=False)
        exact_labels = {str(label) for label, count in value_counts.items() if int(count) == expected_positive}
        if exact_labels:
            exact_lower = {label.lower() for label in exact_labels}
            return labels.map(lambda value: value in exact_labels or value.lower() in exact_lower)
    return labels.map(token_match)


def _binary_target(y: pd.Series, spec: DatasetSpec, reference_y: pd.Series | None = None) -> pd.Series:
    return _resolve_positive_mask(y, spec, reference_y).astype(int)


def _feature_columns(frame: pd.DataFrame, spec: DatasetSpec) -> list[str]:
    # Reproduction deliberately mirrors the submitted execution contract:
    # only administrative row/partition/target fields and columns explicitly
    # declared by the frozen dataset registry are excluded.
    excluded = {
        "row_id",
        "partition",
        spec.target,
        *spec.exclude_columns,
    }
    return [column for column in frame.columns if column not in excluded]


def _model_seed(task_id: str, split_id: str, model_id: str) -> int:
    return model_seed(task_id, split_id, model_id)


def _fit_predict_classical(
    model: ModelSpec,
    spec: DatasetSpec,
    partition_paths: dict[str, Path],
    cell: dict[str, Any],
    resource_config_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    target_parts = [
        pd.read_parquet(path, columns=[spec.target])[spec.target]
        for path in (
            partition_paths["train"],
            partition_paths["validation"],
            partition_paths["evaluation"],
        )
    ]
    reference_y = pd.concat(target_parts, ignore_index=True)
    train = pd.read_parquet(partition_paths["train"])
    required = {"row_id", spec.target}
    missing = sorted(required - set(train.columns))
    if missing:
        raise ConfigError(
            f"train partition artifact missing required columns: {missing}"
        )
    if train.empty:
        raise ConfigError("Train partition must be non-empty")
    features = _feature_columns(train, spec)
    if not features:
        raise ConfigError("Partition artifact contains no feature columns after exclusions")

    seed = _model_seed(spec.task_id, str(cell["split_id"]), model.model_id)
    classical_n_jobs = load_resources(
        resource_config_path
    ).classical_n_jobs
    x_train = train[features]
    y_train = _binary_target(train[spec.target], spec, reference_y)
    if model.model_id == "C7":
        fitted = _fit_catboost(
            seed,
            x_train,
            y_train,
            classical_n_jobs,
        )

        def predict(frame: pd.DataFrame) -> list[float]:
            return _predict_catboost(fitted, frame[features])
    else:
        fitted = _fit_sklearn_like(
            model.model_id,
            seed,
            x_train,
            y_train,
            classical_n_jobs,
        )

        def predict(frame: pd.DataFrame) -> list[float]:
            return _predict_sklearn_like(fitted, frame[features])

    del x_train, y_train, train, target_parts, reference_y
    _release_cell_memory()

    def predict_partition(name: str) -> pd.DataFrame:
        partition = pd.read_parquet(partition_paths[name])
        missing = sorted(required - set(partition.columns))
        if missing:
            raise ConfigError(
                f"{name} partition artifact missing required columns: "
                f"{missing}"
            )
        if partition.empty:
            raise ConfigError(f"{name} partition must be non-empty")
        scores = [
            float(min(1.0, max(0.0, score)))
            for score in predict(partition)
        ]
        result = pd.DataFrame({
            "run_id": RUN_ID,
            "cell_id": str(cell["cell_id"]),
            "task_id": spec.task_id,
            "split_id": str(cell["split_id"]),
            "split_index": int(cell["split_index"]),
            "model_id": model.model_id,
            "row_id": partition["row_id"].astype(str).tolist(),
            "y_score": scores,
            "y_pred": [1 if score >= 0.5 else 0 for score in scores],
        })
        del partition, scores
        _release_cell_memory()
        return result

    validation_result = predict_partition("validation")
    evaluation_result = predict_partition("evaluation")
    return evaluation_result, validation_result


def _fit_predict_foundation(
    model: ModelSpec,
    spec: DatasetSpec,
    partition_paths: dict[str, Path],
    cell: dict[str, Any],
    checkpoint_path: Path,
    device: str,
    resource_config_path: Path,
    log_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    target_parts = [
        pd.read_parquet(path, columns=[spec.target])[spec.target]
        for path in (
            partition_paths["train"],
            partition_paths["validation"],
            partition_paths["evaluation"],
        )
    ]
    reference_y = pd.concat(target_parts, ignore_index=True)
    train = pd.read_parquet(partition_paths["train"])
    required = {"row_id", spec.target}
    missing = sorted(required - set(train.columns))
    if missing:
        raise ConfigError(
            f"train partition artifact missing required columns: {missing}"
        )
    if train.empty:
        raise ConfigError("Train partition must be non-empty")
    features = _feature_columns(train, spec)
    if not features:
        raise ConfigError("Partition artifact contains no feature columns after exclusions")
    seed = _model_seed(spec.task_id, str(cell["split_id"]), model.model_id)
    x_train = train[features]
    y_train = _binary_target(train[spec.target], spec, reference_y)
    if model.support_cap is not None and len(x_train) > model.support_cap:
        support = _stratified_support_indices(y_train, int(model.support_cap), seed)
        x_train = x_train.iloc[support].reset_index(drop=True)
        y_train = y_train.iloc[support].reset_index(drop=True)

    if model.model_id == "F1":
        from tabpfn import TabPFNClassifier

        estimator = TabPFNClassifier(
            model_path=checkpoint_path,
            device=device,
            random_state=seed,
            ignore_pretraining_limits=True,
            show_progress_bar=False,
        )
    elif model.model_id == "F2":
        from tabicl import TabICLClassifier

        estimator = TabICLClassifier(
            model_path=checkpoint_path,
            allow_auto_download=False,
            checkpoint_version=str(model.checkpoint_filename),
            device=device,
            random_state=seed,
            n_estimators=8,
            verbose=False,
        )
    else:
        raise ConfigError(f"Unsupported foundation model id: {model.model_id}")
    _append_jsonl(
        log_path,
        {
            "event": "foundation_fit_start",
            "generated_at_utc": utc_now(),
            "cell_id": str(cell["cell_id"]),
            "task_id": spec.task_id,
            "split_id": str(cell["split_id"]),
            "model_id": model.model_id,
            "train_rows": int(len(x_train)),
            "evaluation_rows": int(len(target_parts[2])),
            "device": device,
        },
    )
    estimator.fit(x_train, y_train)
    if model.model_id == "F2":
        enforce_tabicl_normalization_order(estimator, ("none", "power"))
    _append_jsonl(
        log_path,
        {
            "event": "foundation_fit_complete",
            "generated_at_utc": utc_now(),
            "cell_id": str(cell["cell_id"]),
            "task_id": spec.task_id,
            "split_id": str(cell["split_id"]),
            "model_id": model.model_id,
        },
    )
    resources = load_resources(resource_config_path)
    del x_train, y_train, train, target_parts, reference_y
    _release_cell_memory()

    def predict_partition(name: str) -> pd.DataFrame:
        partition = pd.read_parquet(partition_paths[name])
        missing = sorted(required - set(partition.columns))
        if missing:
            raise ConfigError(
                f"{name} partition artifact missing required columns: "
                f"{missing}"
            )
        if partition.empty:
            raise ConfigError(f"{name} partition must be non-empty")
        probabilities = _batched_predict_proba(
            estimator,
            partition[features],
            resources.prediction_batch_size,
            log_path,
            spec,
            cell,
            model,
        )
        scores = [
            float(
                min(
                    1.0,
                    max(0.0, float(row[1]) if len(row) > 1 else 0.0),
                )
            )
            for row in probabilities
        ]
        result = pd.DataFrame({
            "run_id": RUN_ID,
            "cell_id": str(cell["cell_id"]),
            "task_id": spec.task_id,
            "split_id": str(cell["split_id"]),
            "split_index": int(cell["split_index"]),
            "model_id": model.model_id,
            "row_id": partition["row_id"].astype(str).tolist(),
            "y_score": scores,
            "y_pred": [1 if score >= 0.5 else 0 for score in scores],
        })
        del partition, probabilities, scores
        _release_cell_memory()
        return result

    validation_result = predict_partition("validation")
    evaluation_result = predict_partition("evaluation")
    return evaluation_result, validation_result


def _batched_predict_proba(
    estimator: Any,
    x_eval: pd.DataFrame,
    batch_size: int,
    log_path: Path,
    spec: DatasetSpec,
    cell: dict[str, Any],
    model: ModelSpec,
) -> np.ndarray:
    batches = []
    total_batches = int(np.ceil(len(x_eval) / batch_size)) if len(x_eval) else 0
    for batch_index, start in enumerate(range(0, len(x_eval), batch_size), start=1):
        stop = min(start + batch_size, len(x_eval))
        _append_jsonl(
            log_path,
            {
                "event": "foundation_predict_batch_start",
                "generated_at_utc": utc_now(),
                "cell_id": str(cell["cell_id"]),
                "task_id": spec.task_id,
                "split_id": str(cell["split_id"]),
                "model_id": model.model_id,
                "batch_index": batch_index,
                "batch_count": total_batches,
                "row_start": int(start),
                "row_stop": int(stop),
            },
        )
        batches.append(estimator.predict_proba(x_eval.iloc[start : start + batch_size]))
        _append_jsonl(
            log_path,
            {
                "event": "foundation_predict_batch_complete",
                "generated_at_utc": utc_now(),
                "cell_id": str(cell["cell_id"]),
                "task_id": spec.task_id,
                "split_id": str(cell["split_id"]),
                "model_id": model.model_id,
                "batch_index": batch_index,
                "batch_count": total_batches,
                "row_start": int(start),
                "row_stop": int(stop),
            },
        )
    return np.vstack(batches)


def _stratified_support_indices(y_train: pd.Series, cap: int, seed: int) -> list[int]:
    if len(y_train) <= cap:
        return list(range(len(y_train)))
    rng = pd.Series(range(len(y_train))).groupby(y_train.astype(int), sort=True)
    selected: list[int] = []
    for _, indices in rng:
        take = max(1, int(round(cap * len(indices) / len(y_train))))
        shuffled = indices.sample(frac=1.0, random_state=seed).tolist()
        selected.extend(shuffled[:take])
    if len(selected) > cap:
        selected = pd.Series(selected).sample(n=cap, random_state=seed).tolist()
    elif len(selected) < cap:
        remaining = [idx for idx in range(len(y_train)) if idx not in set(selected)]
        selected.extend(pd.Series(remaining).sample(n=cap - len(selected), random_state=seed).tolist())
    return sorted(selected)


def _split_feature_types(x_train: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric = [column for column in x_train.columns if pd.api.types.is_numeric_dtype(x_train[column])]
    categorical = [column for column in x_train.columns if column not in numeric]
    return numeric, categorical


def _fit_sklearn_like(
    model_id: str,
    seed: int,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    n_jobs: int,
) -> Any:
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

    numeric, categorical = _split_feature_types(x_train)
    if model_id == "C1":
        transformers: list[tuple[str, Any, list[str]]] = []
        if numeric:
            transformers.append(("num", Pipeline([("imputer", SimpleImputer()), ("scaler", StandardScaler())]), numeric))
        if categorical:
            transformers.append(
                ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical)
            )
        estimator = LogisticRegression(max_iter=2000, random_state=seed)
    else:
        transformers = []
        if numeric:
            transformers.append(("num", SimpleImputer(), numeric))
        if categorical:
            transformers.append(
                (
                    "cat",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
                        ]
                    ),
                    categorical,
                )
            )
        if model_id == "C2":
            estimator = RandomForestClassifier(random_state=seed, n_jobs=n_jobs)
        elif model_id == "C3":
            estimator = ExtraTreesClassifier(random_state=seed, n_jobs=n_jobs)
        elif model_id == "C4":
            estimator = HistGradientBoostingClassifier(random_state=seed)
        elif model_id == "C5":
            from lightgbm import LGBMClassifier

            estimator = LGBMClassifier(random_state=seed, n_jobs=n_jobs, verbosity=-1)
        elif model_id == "C6":
            from xgboost import XGBClassifier

            estimator = XGBClassifier(
                random_state=seed,
                n_jobs=n_jobs,
                eval_metric="logloss",
                verbosity=0,
            )
        else:
            raise ConfigError(f"Unsupported classical model id: {model_id}")
    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=1.0)
    pipeline = Pipeline([("preprocessor", preprocessor), ("estimator", estimator)])
    pipeline.fit(x_train, y_train)
    return pipeline


def _predict_sklearn_like(
    pipeline: Any,
    features: pd.DataFrame,
) -> list[float]:
    probabilities = pipeline.predict_proba(features)
    return [
        float(row[1]) if len(row) > 1 else 0.0
        for row in probabilities
    ]


def _fit_catboost(
    seed: int,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    thread_count: int,
) -> dict[str, Any]:
    from catboost import CatBoostClassifier

    numeric, categorical = _split_feature_types(x_train)
    train_prepared = x_train.copy()
    medians: dict[str, Any] = {}
    for column in numeric:
        median = train_prepared[column].median()
        medians[column] = median
        train_prepared[column] = train_prepared[column].fillna(median)
    for column in categorical:
        train_prepared[column] = train_prepared[column].astype("string").fillna("__MISSING__")
    cat_features = [train_prepared.columns.get_loc(column) for column in categorical]
    estimator = CatBoostClassifier(
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
        thread_count=thread_count,
    )
    estimator.fit(train_prepared, y_train, cat_features=cat_features)
    return {
        "estimator": estimator,
        "numeric": numeric,
        "categorical": categorical,
        "medians": medians,
    }


def _predict_catboost(
    fitted: dict[str, Any],
    features: pd.DataFrame,
) -> list[float]:
    prepared = features.copy()
    for column in fitted["numeric"]:
        prepared[column] = prepared[column].fillna(
            fitted["medians"][column]
        )
    for column in fitted["categorical"]:
        prepared[column] = (
            prepared[column].astype("string").fillna("__MISSING__")
        )
    probabilities = fitted["estimator"].predict_proba(prepared)
    return [
        float(row[1]) if len(row) > 1 else 0.0
        for row in probabilities
    ]


def _prediction_cache_key(
    protocol_hash: str,
    task_fingerprint: str,
    split_hash: str,
    model_config_hash: str,
) -> str:
    return sha256_json(
        {
            "protocol_hash": protocol_hash,
            "task_fingerprint": task_fingerprint,
            "split_hash": split_hash,
            "model_config_hash": model_config_hash,
        }
    )


def _cell_base_record(
    paths: Stage03Paths,
    cell: dict[str, Any],
    spec: DatasetSpec,
    model: ModelSpec,
    raw_model_config: dict[str, Any],
    split_row: dict[str, Any],
    cuda: dict[str, Any],
    protocol_hash: str,
) -> dict[str, Any]:
    installed = _installed_version(model.package)
    checkpoint = _checkpoint_probe(paths, model)
    actual_device, device_detail, fallback_used = _actual_device(paths, model, str(cell["planned_device_lane"]), cuda)
    resources = load_resources(paths.resource_config_path)
    model_config = {
        "model": raw_model_config,
        "model_seed": _model_seed(spec.task_id, str(cell["split_id"]), model.model_id),
        "resource_contract": {
            "classical_n_jobs": resources.classical_n_jobs,
            "prediction_batch_size": resources.prediction_batch_size,
            "prediction_scheduler": resources.prediction_scheduler,
        },
    }
    model_config_hash = sha256_json(model_config)
    cache_key = _prediction_cache_key(
        protocol_hash,
        spec.fingerprint,
        str(split_row["assignment_sha256"]),
        model_config_hash,
    )
    return {
        "run_id": RUN_ID,
        "stage": "03",
        "cache_version": STAGE03_VERSION,
        "cell_id": str(cell["cell_id"]),
        "family_id": str(cell["family_id"]),
        "task_id": spec.task_id,
        "split_id": str(cell["split_id"]),
        "split_index": int(cell["split_index"]),
        "model_id": model.model_id,
        "model_name": model.name,
        "model_package": model.package,
        "requested_version": model.requested_version,
        "installed_version": installed,
        "estimator": model.estimator,
        "preprocessing_adapter": model.preprocessing_adapter,
        "support_cap": model.support_cap,
        "model_config_sha256": model_config_hash,
        "model_seed": model_config["model_seed"],
        "planned_device_lane": str(cell["planned_device_lane"]),
        "actual_device": actual_device,
        "fallback_used": fallback_used,
        "device_status_detail": device_detail,
        "checkpoint_filename": model.checkpoint_filename,
        "checkpoint_expected_sha256": APPROVED_CHECKPOINTS.get(model.model_id, {}).get("sha256", model.checkpoint_sha256),
        "checkpoint_expected_size_bytes": checkpoint["checkpoint_expected_size_bytes"],
        "checkpoint_path": _relative_or_none(paths.root, checkpoint["checkpoint_path"]),
        "checkpoint_actual_sha256": checkpoint["checkpoint_actual_sha256"],
        "checkpoint_actual_size_bytes": checkpoint["checkpoint_actual_size_bytes"],
        "checkpoint_version_evidence": checkpoint["checkpoint_version_evidence"],
        "checkpoint_mismatch": bool(checkpoint["checkpoint_mismatch"]),
        "checkpoint_status_detail": checkpoint["checkpoint_status_detail"],
        "stage02_assignment_sha256": str(split_row["assignment_sha256"]),
        "cache_key_sha256": cache_key,
        "cache_metadata_path": None,
        "cache_validated": False,
        "cache_invalidated": False,
        "prediction_guard_status": "NOT_RUN",
        "prediction_guard_max_absolute_difference": None,
        "prediction_guard_warnings": [],
        "prediction_guard_failures": [],
        "prediction_path": None,
        "prediction_sha256": None,
        "prediction_rows": 0,
        "expected_prediction_rows": None,
        "validation_prediction_path": None,
        "validation_prediction_sha256": None,
        "validation_prediction_rows": 0,
        "expected_validation_prediction_rows": None,
        "row_id_mismatch": 0,
        "retry_count": 0,
        "attempt_count": 0,
        "status": CellStatus.BLOCKED_EXTERNAL.value,
        "terminal_status": CellStatus.BLOCKED_EXTERNAL.value,
        "status_detail": "not_started",
    }


def _execute_or_account_cell(
    paths: Stage03Paths,
    cell: dict[str, Any],
    spec: DatasetSpec,
    model: ModelSpec,
    raw_model_config: dict[str, Any],
    split_row: dict[str, Any],
    cuda: dict[str, Any],
    protocol_hash: str,
) -> dict[str, Any]:
    record = _cell_base_record(paths, cell, spec, model, raw_model_config, split_row, cuda, protocol_hash)
    if record["installed_version"] != record["requested_version"]:
        record.update(
            status=CellStatus.UNSUPPORTED_STRUCTURAL.value,
            terminal_status=CellStatus.UNSUPPORTED_STRUCTURAL.value,
            status_detail="package_version_mismatch",
        )
        return record
    if str(split_row["status"]) != CellStatus.COMPLETE.value:
        record.update(status_detail="stage02_split_not_complete")
        return record
    if record["checkpoint_mismatch"]:
        record.update(status=CellStatus.UNSUPPORTED_STRUCTURAL.value, terminal_status=CellStatus.UNSUPPORTED_STRUCTURAL.value, status_detail=record["checkpoint_status_detail"] or "checkpoint_mismatch")
        return record
    if model.model_id in FOUNDATION_MODEL_IDS and record["device_status_detail"]:
        record.update(status=CellStatus.UNSUPPORTED_STRUCTURAL.value, terminal_status=CellStatus.UNSUPPORTED_STRUCTURAL.value, status_detail=record["device_status_detail"])
        return record

    partition_paths = find_partition_paths(paths, spec.task_id, str(cell["split_id"]), int(cell["split_index"]))
    if partition_paths is None:
        record.update(status_detail="stage02_row_level_partition_artifact_missing")
        return record

    prediction_path = _prediction_path(paths, spec.task_id, str(cell["split_id"]), model.model_id)
    validation_prediction_path = _validation_prediction_path(
        paths, spec.task_id, str(cell["split_id"]), model.model_id
    )
    cache_metadata_path = _prediction_cache_metadata_path(prediction_path)
    record["cache_metadata_path"] = _relative_or_none(
        paths.root,
        cache_metadata_path,
    )
    expected_eval_row_ids = pd.read_parquet(partition_paths["evaluation"], columns=["row_id"])["row_id"].astype(str).tolist()
    expected_validation_row_ids = (
        pd.read_parquet(partition_paths["validation"], columns=["row_id"])["row_id"]
        .astype(str)
        .tolist()
    )
    expected_eval_rows = len(expected_eval_row_ids)
    expected_validation_rows = len(expected_validation_row_ids)
    cache_metadata: dict[str, Any] | None = None
    if cache_metadata_path.is_file():
        try:
            loaded_cache_metadata = load_json(cache_metadata_path)
            if isinstance(loaded_cache_metadata, dict):
                cache_metadata = loaded_cache_metadata
        except (OSError, ValueError, json.JSONDecodeError):
            cache_metadata = None
    cache_identity_valid = (
        cache_metadata is not None
        and cache_metadata.get("cache_key_sha256")
        == record["cache_key_sha256"]
        and prediction_path.is_file()
        and validation_prediction_path.is_file()
        and cache_metadata.get("prediction_sha256")
        == sha256_file(prediction_path)
        and cache_metadata.get("validation_prediction_sha256")
        == sha256_file(validation_prediction_path)
    )
    if (
        prediction_path.is_file()
        or validation_prediction_path.is_file()
        or cache_metadata_path.is_file()
    ) and not cache_identity_valid:
        record["cache_invalidated"] = True
    if cache_identity_valid:
        predictions = pd.read_parquet(prediction_path)
        validation_predictions = pd.read_parquet(validation_prediction_path)
        evaluation_check = validate_prediction_frame(
            predictions,
            expected_rows=expected_eval_rows,
            expected_row_ids=expected_eval_row_ids,
        )
        validation_check = validate_prediction_frame(
            validation_predictions,
            expected_rows=expected_validation_rows,
            expected_row_ids=expected_validation_row_ids,
        )
        mismatch = int(evaluation_check["row_id_mismatch"]) + int(
            validation_check["row_id_mismatch"]
        )
        guard = (
            _prediction_guard(
                paths,
                spec,
                cell,
                predictions,
                validation_predictions,
                partition_paths,
            )
            if mismatch == 0
            else {
                "status": "FAIL",
                "fatal": True,
                "warnings": [],
                "failures": [
                    "cached_prediction_schema_or_row_id_mismatch"
                ],
                "max_absolute_difference": None,
            }
        )
        recorded_guard_failure = (
            mismatch == 0 and bool(guard["fatal"]) and record_only()
        )
        if mismatch == 0 and record_only():
            record_prediction_cell(
                paths.root,
                task_id=spec.task_id,
                split_id=str(cell["split_id"]),
                model_id=model.model_id,
                source="cache",
                guard=guard,
            )
        complete = mismatch == 0 and (
            not guard["fatal"] or recorded_guard_failure
        )
        if mismatch:
            status_detail = "cached_prediction_schema_or_row_id_mismatch"
        elif recorded_guard_failure:
            status_detail = (
                "resume_cache_hit_with_recorded_prediction_guard_failure:"
                + str(guard["failures"][0])
            )
        elif guard["fatal"]:
            status_detail = (
                "prediction_guard_large_mismatch:"
                + str(guard["failures"][0])
            )
        elif guard["warnings"]:
            status_detail = "resume_cache_hit_with_prediction_guard_warning"
        else:
            status_detail = "resume_prediction_cache_hit"
        record.update(
            status=(
                CellStatus.COMPLETE.value
                if complete
                else CellStatus.FAILED.value
            ),
            terminal_status=(
                CellStatus.COMPLETE.value
                if complete
                else CellStatus.FAILED.value
            ),
            status_detail=status_detail,
            prediction_path=_relative_or_none(paths.root, prediction_path),
            prediction_sha256=sha256_file(prediction_path),
            prediction_rows=len(predictions),
            expected_prediction_rows=expected_eval_rows,
            validation_prediction_path=_relative_or_none(
                paths.root, validation_prediction_path
            ),
            validation_prediction_sha256=sha256_file(validation_prediction_path),
            validation_prediction_rows=len(validation_predictions),
            expected_validation_prediction_rows=expected_validation_rows,
            row_id_mismatch=mismatch,
            cache_validated=complete,
            prediction_guard_status=guard["status"],
            prediction_guard_max_absolute_difference=guard[
                "max_absolute_difference"
            ],
            prediction_guard_warnings=guard["warnings"],
            prediction_guard_failures=guard["failures"],
        )
        return record

    attempts = 0
    last_error = None
    for attempt in range(2):
        attempts += 1
        try:
            if model.model_id in FOUNDATION_MODEL_IDS:
                if record["checkpoint_path"] is None or record["actual_device"] is None:
                    raise ConfigError("foundation checkpoint/device verification missing")
                predictions, validation_predictions = _fit_predict_foundation(
                    model,
                    spec,
                    partition_paths,
                    cell,
                    Path(record["checkpoint_path"]) if Path(record["checkpoint_path"]).is_absolute() else paths.root / str(record["checkpoint_path"]),
                    str(record["actual_device"]),
                    paths.resource_config_path,
                    paths.log_path,
                )
            else:
                predictions, validation_predictions = _fit_predict_classical(
                    model,
                    spec,
                    partition_paths,
                    cell,
                    paths.resource_config_path,
                )
            evaluation_check = validate_prediction_frame(
                predictions,
                expected_rows=expected_eval_rows,
                expected_row_ids=expected_eval_row_ids,
            )
            validation_check = validate_prediction_frame(
                validation_predictions,
                expected_rows=expected_validation_rows,
                expected_row_ids=expected_validation_row_ids,
            )
            if evaluation_check["row_id_mismatch"] or validation_check["row_id_mismatch"]:
                raise ConfigError(
                    "Prediction validation failed: "
                    f"evaluation={evaluation_check}; validation={validation_check}"
                )
            guard = _prediction_guard(
                paths,
                spec,
                cell,
                predictions,
                validation_predictions,
                partition_paths,
            )
            if record_only():
                record_prediction_cell(
                    paths.root,
                    task_id=spec.task_id,
                    split_id=str(cell["split_id"]),
                    model_id=model.model_id,
                    source="fit",
                    guard=guard,
                )
            if guard["fatal"] and not record_only():
                record.update(
                    status=CellStatus.FAILED.value,
                    terminal_status=CellStatus.FAILED.value,
                    status_detail=(
                        "prediction_guard_large_mismatch:"
                        + str(guard["failures"][0])
                    ),
                    attempt_count=attempts,
                    retry_count=attempt,
                    prediction_guard_status=guard["status"],
                    prediction_guard_max_absolute_difference=guard[
                        "max_absolute_difference"
                    ],
                    prediction_guard_warnings=guard["warnings"],
                    prediction_guard_failures=guard["failures"],
                )
                return record
            atomic_write_parquet(prediction_path, predictions[list(PREDICTION_COLUMNS)])
            atomic_write_parquet(
                validation_prediction_path,
                validation_predictions[list(PREDICTION_COLUMNS)],
            )
            prediction_hash = sha256_file(prediction_path)
            validation_prediction_hash = sha256_file(
                validation_prediction_path
            )
            atomic_write_json(
                cache_metadata_path,
                {
                    "schema_version": "1.0",
                    "cache_key_sha256": record["cache_key_sha256"],
                    "prediction_sha256": prediction_hash,
                    "validation_prediction_sha256": (
                        validation_prediction_hash
                    ),
                    "generated_at_utc": utc_now(),
                },
            )
            record.update(
                status=CellStatus.COMPLETE.value,
                terminal_status=CellStatus.COMPLETE.value,
                status_detail=(
                    "complete_with_recorded_prediction_guard_failure:"
                    + str(guard["failures"][0])
                    if guard["fatal"]
                    else "complete_with_prediction_guard_warning"
                    if guard["warnings"]
                    else "complete"
                ),
                prediction_path=_relative_or_none(paths.root, prediction_path),
                prediction_sha256=prediction_hash,
                prediction_rows=len(predictions),
                expected_prediction_rows=expected_eval_rows,
                validation_prediction_path=_relative_or_none(
                    paths.root, validation_prediction_path
                ),
                validation_prediction_sha256=validation_prediction_hash,
                validation_prediction_rows=len(validation_predictions),
                expected_validation_prediction_rows=expected_validation_rows,
                row_id_mismatch=0,
                attempt_count=attempts,
                retry_count=attempt,
                cache_validated=True,
                prediction_guard_status=guard["status"],
                prediction_guard_max_absolute_difference=guard[
                    "max_absolute_difference"
                ],
                prediction_guard_warnings=guard["warnings"],
                prediction_guard_failures=guard["failures"],
            )
            return record
        except Exception as exc:
            last_error = f"{type(exc).__name__}:{exc}"
            _append_jsonl(
                paths.log_path,
                {
                    "event": "cell_attempt_failed",
                    "generated_at_utc": utc_now(),
                    "cell_id": str(cell["cell_id"]),
                    "task_id": spec.task_id,
                    "split_id": str(cell["split_id"]),
                    "model_id": model.model_id,
                    "attempt": attempt + 1,
                    "error": last_error,
                },
            )
    record.update(
        status=CellStatus.FAILED.value,
        terminal_status=CellStatus.FAILED.value,
        status_detail=last_error or "model_execution_failed",
        attempt_count=attempts,
        retry_count=max(0, attempts - 1),
    )
    return record


def _worker_execute_cell(
    paths: Stage03Paths,
    cell: dict[str, Any],
    spec: DatasetSpec,
    model: ModelSpec,
    raw_model_config: dict[str, Any],
    split_row: dict[str, Any],
    cuda: dict[str, Any],
    protocol_hash: str,
    worker_log_path: Path,
) -> dict[str, Any]:
    worker_paths = replace(paths, log_path=worker_log_path)
    worker_log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with worker_log_path.open(
            "a",
            encoding="utf-8",
            buffering=1,
        ) as worker_console, redirect_stdout(
            worker_console
        ), redirect_stderr(worker_console):
            return _execute_or_account_cell(
                worker_paths,
                cell,
                spec,
                model,
                raw_model_config,
                split_row,
                cuda,
                protocol_hash,
            )
    finally:
        _release_cell_memory()


def _failed_worker_record(
    paths: Stage03Paths,
    cell: dict[str, Any],
    spec: DatasetSpec,
    model: ModelSpec,
    raw_model_config: dict[str, Any],
    split_row: dict[str, Any],
    cuda: dict[str, Any],
    protocol_hash: str,
    exc: BaseException,
) -> dict[str, Any]:
    record = _cell_base_record(
        paths,
        cell,
        spec,
        model,
        raw_model_config,
        split_row,
        cuda,
        protocol_hash,
    )
    record.update(
        status=CellStatus.FAILED.value,
        terminal_status=CellStatus.FAILED.value,
        status_detail=(
            f"isolated_worker_failed:{type(exc).__name__}:{exc}"
        ),
        attempt_count=1,
        retry_count=0,
    )
    return record


def _scan_artifact_model_hits(root: Path) -> list[str]:
    artifact = root / "artifact"
    if not artifact.is_dir():
        return []
    hits: list[str] = []
    for path in artifact.rglob("*"):
        if not path.is_file():
            continue
        rel = str(path.relative_to(root))
        lowered = rel.lower()
        if any(term in lowered for term in ("prediction", "fitted_model", "model_run_index")):
            hits.append(rel)
    return sorted(hits)


def _bytecode_paths(root: Path) -> list[str]:
    return sorted(
        str(path.relative_to(root))
        for path in root.rglob("*")
        if "__pycache__" in path.parts or path.suffix == ".pyc"
    )


def _setup_reports_files(root: Path) -> list[str]:
    reports = root / "setup" / "reports"
    if not reports.exists():
        return []
    return sorted(str(path.relative_to(root)) for path in reports.iterdir() if path.is_file())


def _update_run_state(paths: Stage03Paths, verification: dict[str, Any], outputs: dict[str, str]) -> None:
    state = load_json(paths.state_path) if paths.state_path.is_file() else {}
    state.update(
        {
            "run_id": RUN_ID,
            "current_stage": "03",
            "completed_stage": "03" if verification["stage03_status"] == "PASS" else state.get("completed_stage"),
            "stage03_status": verification["stage03_status"],
            "stage03_blockers": verification["blockers"],
            "updated_at_utc": verification["generated_at_utc"],
            "counts": {**state.get("counts", {}), "stage03": verification["counts"]},
            "hashes": {**state.get("hashes", {}), **verification["hashes"]},
            "artifacts": {**state.get("artifacts", {}), **outputs},
            "next_stage": "04" if verification["stage03_status"] == "PASS" else "03_resume_after_blockers_resolved",
        }
    )
    atomic_write_json(paths.state_path, state)


def run_stage03(
    root: str | Path,
    protocol_root: str | Path | None = None,
    *,
    max_cells: int | None = None,
) -> dict[str, Any]:
    paths = default_stage03_paths(root, protocol_root)
    for required in (
        paths.protocol_root,
        paths.resource_config_path,
        paths.execution_matrix,
        paths.dataset_index,
        paths.split_index,
        paths.protocol_root.parent / "configs" / "prediction_guard.json",
        paths.protocol_root.parent
        / "reference"
        / "prediction_cell_contract.parquet",
    ):
        if not required.exists():
            raise ConfigError(f"Required Stage 03 input missing: {required}")
    guard_config, guard_cells = _prediction_guard_contract(
        str(paths.protocol_root.parent.resolve())
    )

    execution = pd.read_parquet(paths.execution_matrix)
    dataset_index = pd.read_parquet(paths.dataset_index)
    split_index = pd.read_parquet(paths.split_index)
    specs = {spec.task_id: spec for spec in load_dataset_registry(paths.protocol_root)}
    models = {model.model_id: model for model in load_model_registry(paths.protocol_root)}
    raw_models = _raw_model_configs(paths.protocol_root)
    requested_model_ids = set(execution["model_id"].astype(str))
    preflight_failures: list[str] = []
    for model_id in sorted(requested_model_ids):
        model = models[model_id]
        installed = _installed_version(model.package)
        if installed != model.requested_version:
            preflight_failures.append(
                f"{model_id}:package_version:{installed}!={model.requested_version}"
            )
        if model_id in FOUNDATION_MODEL_IDS:
            checkpoint = _checkpoint_probe(paths, model)
            if checkpoint["checkpoint_status_detail"]:
                preflight_failures.append(
                    f"{model_id}:checkpoint:{checkpoint['checkpoint_status_detail']}"
                )
    if preflight_failures:
        raise ConfigError(
            "Stage 03 blocking preflight failed: "
            + "; ".join(preflight_failures)
        )
    split_rows = {(str(row["task_id"]), str(row["split_id"])): row for row in split_index.to_dict("records")}
    cuda = _cuda_inventory()
    protocol_hash = sha256_json(
        [
            {
                "path": path.name,
                "sha256": sha256_file(path),
            }
            for path in sorted((paths.protocol_root / "configs").glob("*.yaml"))
        ]
    )

    paths.derived_root.mkdir(parents=True, exist_ok=True)
    atomic_write_text(paths.log_path, "")
    _append_jsonl(
        paths.log_path,
        {
            "event": "stage03_start",
            "generated_at_utc": utc_now(),
            "cache_version": STAGE03_VERSION,
            "matrix_rows": len(execution),
            "cuda": cuda,
            "prediction_guard": {
                "contract_sha256": guard_config["contract_sha256"],
                "contract_cells": len(guard_cells),
                "warning_max_absolute_difference": guard_config[
                    "early_guard"
                ]["warning_max_absolute_difference"],
            },
        },
    )

    records = execution.sort_values(["task_order", "split_index", "model_order"], kind="mergesort").to_dict("records")
    if max_cells is not None:
        records = records[:max_cells]
    rows: list[dict[str, Any]] = []
    total_cells = len(records)
    record_order = {
        str(cell["cell_id"]): index
        for index, cell in enumerate(records)
    }

    def arguments(
        cell: dict[str, Any],
    ) -> tuple[
        DatasetSpec,
        ModelSpec,
        dict[str, Any],
        dict[str, Any],
    ]:
        task_id = str(cell["task_id"])
        split_id = str(cell["split_id"])
        model_id = str(cell["model_id"])
        split_row = split_rows.get((task_id, split_id))
        if split_row is None:
            raise ConfigError(f"Split row missing for {task_id} {split_id}")
        return (
            specs[task_id],
            models[model_id],
            raw_models[model_id],
            split_row,
        )

    abort_requested = False

    def account(record: dict[str, Any], cell: dict[str, Any]) -> None:
        nonlocal abort_requested
        rows.append(record)
        _append_jsonl(
            paths.log_path,
            {
                "event": "cell_terminal",
                "generated_at_utc": utc_now(),
                "cell_id": record["cell_id"],
                "task_id": record["task_id"],
                "split_id": record["split_id"],
                "model_id": record["model_id"],
                "planned_device_lane": record["planned_device_lane"],
                "actual_device": record["actual_device"],
                "terminal_status": record["terminal_status"],
                "status_detail": record["status_detail"],
                "prediction_sha256": record["prediction_sha256"],
            },
        )
        _cell_progress(
            state=str(record["terminal_status"]).upper(),
            completed=len(rows),
            total=total_cells,
            cell=cell,
            detail=str(record["status_detail"]),
        )
        for warning in record.get("prediction_guard_warnings", [])[:3]:
            print(
                f"{_active_stage_prefix()} [WARNING] "
                f"{cell['task_id']}/{cell['split_id']}/"
                f"{cell['model_id']} {warning}",
                file=sys.stderr,
                flush=True,
            )
        guard_failed = record.get("prediction_guard_status") == "FAIL"
        cell_complete = (
            record.get("terminal_status") == CellStatus.COMPLETE.value
        )
        if guard_failed and cell_complete and record_only():
            print(
                f"{_active_stage_prefix()} [RECORD] large prediction "
                "mismatch recorded; the run continues "
                "(SLMR_SUBMITTED_VALUE_CHECKS=record)",
                file=sys.stderr,
                flush=True,
            )
        elif guard_failed:
            abort_requested = True
            print(
                f"{_active_stage_prefix()} [STOP] large prediction "
                "mismatch; no additional model cells will start "
                "(already-running cells may finish)",
                file=sys.stderr,
                flush=True,
            )
        elif record.get("terminal_status") != CellStatus.COMPLETE.value:
            abort_requested = True
            print(
                f"{_active_stage_prefix()} [STOP] model cell failed; "
                "no additional model cells will start "
                "(already-running cells may finish)",
                file=sys.stderr,
                flush=True,
            )

    def execute_parent(cell: dict[str, Any]) -> dict[str, Any]:
        spec, model, raw_model, split_row = arguments(cell)
        _cell_progress(
            state="START",
            completed=len(rows),
            total=total_cells,
            cell=cell,
        )
        try:
            return _execute_or_account_cell(
                paths,
                cell,
                spec,
                model,
                raw_model,
                split_row,
                cuda,
                protocol_hash,
            )
        finally:
            _release_cell_memory()

    def execute_isolated(cell: dict[str, Any]) -> dict[str, Any]:
        spec, model, raw_model, split_row = arguments(cell)
        _cell_progress(
            state="ISOLATED",
            completed=len(rows),
            total=total_cells,
            cell=cell,
            detail="high-memory worker",
        )
        worker_log = paths.log_path.with_name(
            f"{paths.log_path.stem}-{cell['cell_id']}.log"
        )
        executor = ProcessPoolExecutor(
            max_workers=1,
            mp_context=multiprocessing.get_context("spawn"),
            max_tasks_per_child=1,
        )
        try:
            future = executor.submit(
                _worker_execute_cell,
                paths,
                cell,
                spec,
                model,
                raw_model,
                split_row,
                cuda,
                protocol_hash,
                worker_log,
            )
            return future.result()
        except BaseException as exc:
            return _failed_worker_record(
                paths,
                cell,
                spec,
                model,
                raw_model,
                split_row,
                cuda,
                protocol_hash,
                exc,
            )
        finally:
            executor.shutdown(wait=True, cancel_futures=True)

    resource_settings = load_resources(paths.resource_config_path)
    (
        canonical_cells,
        classical_cells,
        foundation_cells,
        high_memory_cells,
    ) = _partition_scheduler_cells(
        records,
        resource_settings.prediction_scheduler,
    )
    canonical_scheduler = bool(canonical_cells)
    if canonical_scheduler:
        _append_jsonl(
            paths.log_path,
            {
                "event": "prediction_scheduler_plan",
                "generated_at_utc": utc_now(),
                "policy": "submitted_canonical_task_split_model_order",
                "canonical_cells": len(canonical_cells),
                "classical_internal_n_jobs": (
                    resource_settings.classical_n_jobs
                ),
                "prediction_batch_size": (
                    resource_settings.prediction_batch_size
                ),
            },
        )
        for cell in canonical_cells:
            account(execute_parent(cell), cell)
            if abort_requested:
                break

    # The accelerated scheduler is an optional throughput diagnostic. Public
    # reproduction defaults to the submitted canonical order above; this path
    # cannot silently replace that scientific execution contract.
    # Classical models and foundation models use different compute resources.
    # Keep classical CPU lanes active alongside one worker per selected GPU.
    # When an estimator is allowed to use all CPU threads (negative n_jobs),
    # the outer classical pool is deliberately capped at one lane to avoid
    # nested oversubscription. Users can request multiple outer CPU lanes by
    # pairing SLMR_CPU_WORKERS>1 with a positive SLMR_CLASSICAL_N_JOBS.
    if canonical_scheduler:
        classical_worker_count = 0
        classical_worker_limit_reason = "canonical_scheduler"
    elif resource_settings.classical_n_jobs < 0:
        classical_worker_count = 1 if classical_cells else 0
        classical_worker_limit_reason = (
            "internal_n_jobs_uses_all_available_cpus"
        )
    else:
        logical_cpus = max(1, os.cpu_count() or 1)
        thread_limited_workers = max(
            1,
            logical_cpus // max(1, resource_settings.classical_n_jobs),
        )
        classical_worker_count = min(
            resource_settings.cpu_workers,
            thread_limited_workers,
            len(classical_cells),
        )
        classical_worker_limit_reason = (
            "requested_workers_capped_by_logical_cpus_and_internal_threads"
        )
    cpu_lane_names = [
        f"cpu:classical:{index}"
        for index in range(classical_worker_count)
    ]
    cpu_lanes = _balanced_cell_lanes(classical_cells, cpu_lane_names)
    gpu_lane_names = sorted(
        {
            str(cell["planned_device_lane"])
            for cell in foundation_cells
        }
    )
    foundation_queue = _shared_gpu_queue(foundation_cells)
    foundation_queue_position = 0
    lanes = {
        **cpu_lanes,
        **{lane: [] for lane in gpu_lane_names},
    }
    lanes = {
        lane: cells
        for lane, cells in lanes.items()
        if cells or lane in gpu_lane_names
    }
    _append_jsonl(
        paths.log_path,
        {
            "event": "prediction_scheduler_plan",
            "generated_at_utc": utc_now(),
            "policy": (
                "classical_cpu_lanes_concurrent_with_dynamic_shared_"
                "foundation_gpu_queue"
            ),
            "regular_lane_cells": {
                lane: len(cells)
                for lane, cells in sorted(lanes.items())
            },
            "foundation_shared_queue_cells": len(foundation_queue),
            "foundation_gpu_lanes": gpu_lane_names,
            "high_memory_exclusive_cells": len(high_memory_cells),
            "outer_classical_workers": classical_worker_count,
            "requested_cpu_workers": resource_settings.cpu_workers,
            "classical_internal_n_jobs": (
                resource_settings.classical_n_jobs
            ),
            "classical_worker_limit_reason": (
                classical_worker_limit_reason
            ),
        },
    )
    if lanes and not abort_requested:
        lane_executors = {}
        for lane in sorted(lanes):
            options: dict[str, Any] = {
                "max_workers": 1,
                "mp_context": multiprocessing.get_context("spawn"),
            }
            if lane.startswith("cpu:classical:"):
                # Periodic worker replacement bounds allocator and native
                # library retention without changing any scientific cell.
                options["max_tasks_per_child"] = 8
            lane_executors[lane] = ProcessPoolExecutor(**options)
        lane_positions = {lane: 0 for lane in lanes}
        in_flight: dict[Any, tuple[str, dict[str, Any]]] = {}

        def submit_next(lane: str) -> None:
            nonlocal foundation_queue_position
            if abort_requested:
                return
            if lane in gpu_lane_names:
                cell, foundation_queue_position = _claim_shared_gpu_cell(
                    foundation_queue,
                    foundation_queue_position,
                    lane,
                )
                if cell is None:
                    return
            else:
                position = lane_positions[lane]
                if position >= len(lanes[lane]):
                    return
                cell = lanes[lane][position]
                lane_positions[lane] = position + 1
            spec, model, raw_model, split_row = arguments(cell)
            _cell_progress(
                state="START",
                completed=len(rows),
                total=total_cells,
                cell=cell,
                detail=(
                    f"lane={lane} (concurrent with GPU)"
                    if lane.startswith("cpu:classical:")
                    else f"lane={lane} (concurrent with CPU)"
                ),
            )
            worker_log = paths.log_path.with_name(
                f"{paths.log_path.stem}-{lane.replace(':', '_')}.log"
            )
            future = lane_executors[lane].submit(
                _worker_execute_cell,
                paths,
                cell,
                spec,
                model,
                raw_model,
                split_row,
                cuda,
                protocol_hash,
                worker_log,
            )
            in_flight[future] = (lane, cell)

        try:
            for lane in sorted(lanes):
                submit_next(lane)
            while in_flight:
                done, _ = wait(
                    tuple(in_flight),
                    return_when=FIRST_COMPLETED,
                )
                for future in done:
                    lane, cell = in_flight.pop(future)
                    try:
                        record = future.result()
                    except BaseException as exc:
                        spec, model, raw_model, split_row = arguments(cell)
                        record = _failed_worker_record(
                            paths,
                            cell,
                            spec,
                            model,
                            raw_model,
                            split_row,
                            cuda,
                            protocol_hash,
                            exc,
                        )
                    account(record, cell)
                    if not abort_requested:
                        submit_next(lane)
        finally:
            for executor in lane_executors.values():
                executor.shutdown(wait=True, cancel_futures=True)

    if not abort_requested:
        for cell in high_memory_cells:
            account(execute_isolated(cell), cell)
            if abort_requested:
                break

    rows.sort(key=lambda row: record_order[str(row["cell_id"])])
    manifest = pd.DataFrame(rows)
    atomic_write_parquet(paths.manifest_path, manifest)

    terminal_counts = manifest["terminal_status"].value_counts().sort_index().to_dict()
    detail_counts = manifest["status_detail"].value_counts().sort_index().to_dict()
    failure_detail_counts = (
        manifest.loc[
            manifest["terminal_status"] != CellStatus.COMPLETE.value,
            "status_detail",
        ]
        .value_counts()
        .sort_index()
        .to_dict()
    )
    model_counts = (
        manifest.groupby(["model_id", "terminal_status"], sort=True).size().reset_index(name="count").to_dict("records")
        if not manifest.empty
        else []
    )
    completed = int((manifest["terminal_status"] == CellStatus.COMPLETE.value).sum()) if not manifest.empty else 0
    failed = int((manifest["terminal_status"] == CellStatus.FAILED.value).sum()) if not manifest.empty else 0
    unsupported = int((manifest["terminal_status"] == CellStatus.UNSUPPORTED_STRUCTURAL.value).sum()) if not manifest.empty else 0
    blocked = int((manifest["terminal_status"] == CellStatus.BLOCKED_EXTERNAL.value).sum()) if not manifest.empty else 0
    checkpoint_mismatch = int(manifest["checkpoint_mismatch"].fillna(False).sum()) if not manifest.empty else 0
    package_version_mismatch = int(
        (
            manifest["installed_version"].astype(str)
            != manifest["requested_version"].astype(str)
        ).sum()
    ) if not manifest.empty else 0
    fallback_count = int(manifest["fallback_used"].fillna(False).sum()) if not manifest.empty else 0
    row_id_mismatch = int(manifest["row_id_mismatch"].fillna(0).sum()) if not manifest.empty else 0
    prediction_files = sorted(path for path in paths.prediction_root.rglob("*.parquet")) if paths.prediction_root.exists() else []
    validation_prediction_files = (
        sorted(path for path in paths.validation_prediction_root.rglob("*.parquet"))
        if paths.validation_prediction_root.exists()
        else []
    )
    cache_metadata_files = (
        sorted(paths.prediction_root.rglob("*.cache.json"))
        if paths.prediction_root.exists()
        else []
    )
    prediction_hash_missing = int(
        ((manifest["terminal_status"] == CellStatus.COMPLETE.value) & manifest["prediction_sha256"].isna()).sum()
    ) if not manifest.empty else 0
    cache_hash_mismatch = int(
        (
            (manifest["terminal_status"] == CellStatus.COMPLETE.value)
            & ~manifest["cache_validated"].fillna(False)
        ).sum()
    ) if not manifest.empty else 0
    cache_invalidated = int(
        manifest["cache_invalidated"].fillna(False).sum()
    ) if not manifest.empty else 0
    prediction_guard_status_counts = (
        manifest["prediction_guard_status"]
        .value_counts()
        .sort_index()
        .to_dict()
        if not manifest.empty
        else {}
    )
    prediction_guard_warning_cells = int(
        (manifest["prediction_guard_status"] == "WARNING").sum()
    ) if not manifest.empty else 0
    prediction_guard_failed_cells = int(
        (manifest["prediction_guard_status"] == "FAIL").sum()
    ) if not manifest.empty else 0
    prediction_guard_max_difference = max(
        (
            float(value)
            for value in manifest[
                "prediction_guard_max_absolute_difference"
            ].dropna()
        ),
        default=None,
    ) if not manifest.empty else None
    setup_reports = _setup_reports_files(paths.root)
    bytecode = _bytecode_paths(paths.root)
    artifact_hits = _scan_artifact_model_hits(paths.root)

    expected = len(records)
    counts = {
        "model_cells_expected": expected,
        "model_cells_accounted": int(len(manifest)),
        "attempted_cells": int(len(manifest)),
        "terminal_statuses": int(len(manifest)),
        "complete_cells": completed,
        "failed_cells": failed,
        "unsupported_structural_cells": unsupported,
        "blocked_external_cells": blocked,
        "terminal_status_counts": {str(k): int(v) for k, v in terminal_counts.items()},
        "status_detail_counts": {str(k): int(v) for k, v in detail_counts.items()},
        "model_terminal_status_counts": [
            {"model_id": str(row["model_id"]), "terminal_status": str(row["terminal_status"]), "count": int(row["count"])}
            for row in model_counts
        ],
        "prediction_files": len(prediction_files),
        "validation_prediction_files": len(validation_prediction_files),
        "cache_metadata_files": len(cache_metadata_files),
        "cache_entries_invalidated_and_recomputed": cache_invalidated,
        "prediction_guard_status_counts": {
            str(key): int(value)
            for key, value in prediction_guard_status_counts.items()
        },
        "prediction_guard_warning_cells": prediction_guard_warning_cells,
        "prediction_guard_failed_cells": prediction_guard_failed_cells,
        "prediction_guard_max_absolute_difference": (
            prediction_guard_max_difference
        ),
        "prediction_hash_missing": prediction_hash_missing,
        "prediction_row_id_mismatches": row_id_mismatch,
        "checkpoint_mismatches": checkpoint_mismatch,
        "package_version_mismatches": package_version_mismatch,
        "fallbacks": fallback_count,
        "evaluation_label_calibration": 0,
        "cache_hash_mismatches": cache_hash_mismatch,
        "setup_reports_files": len(setup_reports),
        "bytecode_cache_paths": len(bytecode),
        "artifact_release_tree_model_artifacts": len(artifact_hits),
    }

    root_causes = [
        f"stage03_failed_cells={int(count)}:{detail}"
        for detail, count in failure_detail_counts.items()
    ]
    blockers: list[str] = []
    if counts["model_cells_accounted"] != expected or counts["terminal_statuses"] != expected:
        blockers.append("stage03_terminal_status_accounting_incomplete")
    if failed:
        blockers.append("stage03_failed_final_cells_present")
    if blocked:
        blockers.append("stage03_blocked_external_cells_present")
    if unsupported:
        blockers.append("stage03_unsupported_structural_cells_present")
    if completed != expected:
        blockers.append("stage03_complete_cells_not_expected_count")
    if len(prediction_files) != expected:
        blockers.append("stage03_prediction_artifact_count_not_expected_count")
    if len(validation_prediction_files) != expected:
        blockers.append("stage03_validation_prediction_artifact_count_not_expected_count")
    if len(cache_metadata_files) != expected:
        blockers.append("stage03_cache_metadata_count_not_expected_count")
    if checkpoint_mismatch:
        blockers.append("stage03_checkpoint_mismatch")
    if package_version_mismatch:
        blockers.append("stage03_package_version_mismatch")
    if fallback_count:
        blockers.append("stage03_device_fallback_used")
    if row_id_mismatch:
        blockers.append("stage03_prediction_row_id_mismatch")
    if prediction_hash_missing:
        blockers.append("stage03_completed_prediction_hash_missing")
    if cache_hash_mismatch:
        blockers.append("stage03_cache_hash_mismatch")
    if prediction_guard_failed_cells and not record_only():
        blockers.append("stage03_prediction_guard_large_mismatch")
    if setup_reports:
        blockers.append("setup_reports_not_empty")
    if bytecode:
        blockers.append("bytecode_cache_present")
    if artifact_hits:
        blockers.append("model_artifacts_present_in_artifact_release_tree")

    hashes = {
        "stage03_model_run_index_parquet": sha256_file(paths.manifest_path),
        "stage03_model_predictions_log": sha256_file(paths.log_path),
    }
    if prediction_files:
        hashes["stage03_prediction_files_manifest"] = sha256_json(
            [
                {"path": _relative_or_none(paths.root, path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
                for path in prediction_files
            ]
        )
    if validation_prediction_files:
        hashes["stage03_validation_prediction_files_manifest"] = sha256_json(
            [
                {
                    "path": _relative_or_none(paths.root, path),
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                }
                for path in validation_prediction_files
            ]
        )
    if cache_metadata_files:
        hashes["stage03_prediction_cache_metadata_manifest"] = sha256_json(
            [
                {
                    "path": _relative_or_none(paths.root, path),
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                }
                for path in cache_metadata_files
            ]
        )

    outputs = {
        "stage03_model_run_index": _relative_or_none(paths.root, paths.manifest_path),
        "stage03_model_predictions": _relative_or_none(paths.root, paths.prediction_root),
        "stage03_validation_predictions": _relative_or_none(
            paths.root, paths.validation_prediction_root
        ),
        "stage03_verification": _relative_or_none(paths.root, paths.verification_path),
        "stage03_log": _relative_or_none(paths.root, paths.log_path),
    }
    verification = {
        "run_id": RUN_ID,
        "stage": "03",
        "cache_version": STAGE03_VERSION,
        "generated_at_utc": utc_now(),
        "stage03_status": "PASS" if not blockers else "BLOCKED",
        "counts": counts,
        "hashes": hashes,
        "root_causes": root_causes,
        "blockers": blockers,
        "outputs": outputs,
        "resources": cuda,
        "checks": {
            "terminal_statuses_complete": counts["terminal_statuses"] == expected,
            "model_cells_accounted": counts["model_cells_accounted"] == expected,
            "attempted_cells_expected": counts["attempted_cells"] == expected,
            "complete_cells_expected": completed == expected,
            "failed_final_cells_zero": failed == 0,
            "blocked_external_cells_zero": blocked == 0,
            "unsupported_structural_cells_zero": unsupported == 0,
            "prediction_artifacts_expected": len(prediction_files) == expected,
            "validation_prediction_artifacts_expected": (
                len(validation_prediction_files) == expected
            ),
            "cache_metadata_artifacts_expected": (
                len(cache_metadata_files) == expected
            ),
            "prediction_row_id_mismatch_zero": row_id_mismatch == 0,
            "checkpoint_mismatch_zero": checkpoint_mismatch == 0,
            "fallback_zero": fallback_count == 0,
            "evaluation_label_calibration_zero": counts["evaluation_label_calibration"] == 0,
            "cache_hash_mismatch_zero": cache_hash_mismatch == 0,
            "prediction_guard_large_mismatch_zero": (
                prediction_guard_failed_cells == 0
            ),
            "setup_reports_empty": not setup_reports,
            "bytecode_cache_absent": not bytecode,
            "artifact_release_tree_model_artifacts_zero": not artifact_hits,
        },
        "diagnostics": {
            "setup_reports_files": setup_reports,
            "bytecode_paths": bytecode[:50],
            "artifact_model_artifact_hits": artifact_hits,
            "dataset_tasks": int(len(dataset_index)),
            "split_cells": int(len(split_index)),
        },
    }
    if record_only():
        # Cells that failed the guard and were nevertheless completed.  A
        # cell that failed structurally (row ids, schema) is not among them.
        recorded_guard_failures = (
            int(
                (
                    (manifest["prediction_guard_status"] == "FAIL")
                    & (
                        manifest["terminal_status"]
                        == CellStatus.COMPLETE.value
                    )
                ).sum()
            )
            if not manifest.empty
            else 0
        )
        verification["submitted_value_checks"] = {
            "mode": "record",
            "recorded_prediction_guard_failed_cells": recorded_guard_failures,
        }
    atomic_write_json(paths.verification_path, verification)
    _append_jsonl(paths.log_path, {"event": "stage03_finish", "generated_at_utc": verification["generated_at_utc"], "stage03_status": verification["stage03_status"], "counts": counts, "blockers": blockers})
    hashes["stage03_model_predictions_log"] = sha256_file(paths.log_path)
    verification["hashes"] = hashes
    atomic_write_json(paths.verification_path, verification)
    _update_run_state(paths, verification, outputs)
    return verification
