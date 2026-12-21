"""Public preflight and 1,593-cell execution-matrix construction."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any
import json
import os
import sys
import subprocess
import zipfile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .config import load_yaml
from .device import detect_device_plan
from .hashing import sha256_file, sha256_json
from .hardware import hardware_snapshot
from .resources import load_resources
from .statistical_seeds import statistical_seed_registry_audit


RUN_ID = "SLMR-BENCH-PUBLIC-v1"
EXPECTED_COUNTS = {
    "families": 16,
    "tasks": 22,
    "task_split_cells": 177,
    "models": 9,
    "model_attempts": 1593,
}


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    table = pa.Table.from_pandas(frame, preserve_index=False)
    pq.write_table(table, tmp, compression="zstd", use_dictionary=True)
    os.replace(tmp, path)


def resource_snapshot() -> dict[str, Any]:
    plan = detect_device_plan()
    host = hardware_snapshot()
    effective_memory = host.get("memory_effective_limit_bytes")
    advisories: list[str] = []
    if (
        effective_memory is not None
        and int(effective_memory) < 64 * 1024**3
    ):
        advisories.append(
            "Effective RAM is below 64 GiB. Large cells use isolated "
            "workers, but completion is best-effort; monitor "
            "resource_samples.jsonl and use conservative CPU worker settings."
        )
    if host.get("swap_total_bytes") == 0:
        advisories.append(
            "No swap was detected. An operating-system OOM kill can still "
            "terminate a high-memory worker before Python raises an exception."
        )
    snapshot: dict[str, Any] = {
        "device_plan": asdict(plan),
        "host": host,
        "advisories": advisories,
    }
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,uuid,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        snapshot["nvidia_smi"] = {
            "returncode": proc.returncode,
            "stdout_lines": [line.strip() for line in proc.stdout.splitlines() if line.strip()],
            "stderr": proc.stderr.strip(),
        }
    except (FileNotFoundError, subprocess.TimeoutExpired):
        snapshot["nvidia_smi"] = {
            "returncode": None,
            "stdout_lines": [],
            "stderr": "nvidia-smi unavailable",
        }
    return snapshot


def planned_device(model_id: str, device_plan: dict[str, Any]) -> tuple[str, str]:
    if model_id.startswith("C"):
        return "cpu", "classical_cpu_lane"
    lane = device_plan["tfm_assignments"].get(model_id, "cpu")
    return lane, "configured_foundation_lane"


def _balanced_foundation_lanes(
    tasks: list[dict[str, Any]],
    models: list[dict[str, Any]],
    lanes: tuple[str, ...],
) -> dict[tuple[str, int, str], tuple[str, int]]:
    """Assign independent foundation cells with deterministic LPT balancing."""

    if not lanes:
        return {}
    jobs: list[tuple[int, int, int, int, str, str]] = []
    for task_order, task in enumerate(tasks):
        repeats = int(task.get("split", {}).get("repeats", 1))
        work = max(1, int(task.get("n", 1))) * max(
            1, int(task.get("p", 1))
        )
        for split_index in range(repeats):
            for model_order, model in enumerate(models):
                model_id = str(model["id"])
                if model_id.startswith("F"):
                    jobs.append(
                        (
                            -work,
                            task_order,
                            split_index,
                            model_order,
                            str(task["task_id"]),
                            model_id,
                        )
                    )
    lane_loads = {lane: 0 for lane in lanes}
    assignments: dict[tuple[str, int, str], tuple[str, int]] = {}
    for negative_work, _, split_index, _, task_id, model_id in sorted(jobs):
        work = -negative_work
        lane = min(lanes, key=lambda item: (lane_loads[item], item))
        assignments[(task_id, split_index, model_id)] = (lane, work)
        lane_loads[lane] += work
    return assignments


def build_execution_matrix(
    protocol_root: Path,
    device_plan: dict[str, Any],
    prediction_scheduler: str = "canonical",
) -> pd.DataFrame:
    datasets = load_yaml(protocol_root / "configs" / "datasets.yaml")
    models = load_yaml(protocol_root / "configs" / "models.yaml")
    tasks = list(datasets["tasks"])
    model_rows = list(models["models"])
    lanes = tuple(device_plan.get("execution_gpu_lanes", ()))
    foundation_assignments = (
        _balanced_foundation_lanes(tasks, model_rows, lanes)
        if prediction_scheduler == "accelerated"
        else {}
    )
    rows: list[dict[str, Any]] = []
    for task_order, task in enumerate(tasks):
        repeats = int(task.get("split", {}).get("repeats", 1))
        for split_index in range(repeats):
            split_id = f"{task['task_id']}::split_{split_index:02d}"
            for model_order, model in enumerate(model_rows):
                model_id = str(model["id"])
                if (
                    model_id.startswith("F")
                    and lanes
                    and prediction_scheduler == "accelerated"
                ):
                    lane, estimated_work = foundation_assignments[
                        (str(task["task_id"]), split_index, model_id)
                    ]
                    reason = (
                        "provisional_gpu_capacity_plan;"
                        "runtime_uses_dynamic_shared_gpu_queue"
                    )
                elif model_id.startswith("F") and lanes:
                    model_index = max(0, int(model_id[1:]) - 1)
                    lane = lanes[min(model_index, len(lanes) - 1)]
                    reason = "submitted_canonical_model_lane"
                    estimated_work = (
                        max(1, int(task.get("n", 1)))
                        * max(1, int(task.get("p", 1)))
                    )
                else:
                    lane, reason = planned_device(model_id, device_plan)
                    estimated_work = (
                        max(1, int(task.get("n", 1)))
                        * max(1, int(task.get("p", 1)))
                    )
                cell_key = f"{RUN_ID}|{task['task_id']}|{split_id}|{model['id']}"
                rows.append(
                    {
                        "run_id": RUN_ID,
                        "stage": "00",
                        "cell_id": sha256_json({"cell_key": cell_key})[:16],
                        "family_id": task["family_id"],
                        "task_id": task["task_id"],
                        "task_name": task["name"],
                        "task_order": task_order,
                        "split_id": split_id,
                        "split_index": split_index,
                        "split_repeats": repeats,
                        "split_level": task.get("split", {}).get("level"),
                        "split_method": task.get("split", {}).get("method"),
                        "model_id": model["id"],
                        "model_name": model["name"],
                        "model_order": model_order,
                        "model_lane_group": (
                            "classical" if str(model["id"]).startswith("C") else "foundation"
                        ),
                        "planned_device_lane": lane,
                        "planned_device_reason": reason,
                        "estimated_work_units": estimated_work,
                        "status": "pending",
                        "terminal_status": "initialized",
                        "status_detail": "public_preflight_complete",
                    }
                )
    return pd.DataFrame(rows).sort_values(
        ["task_order", "split_index", "model_order"], kind="mergesort"
    )


def _protocol_summary(protocol_root: Path) -> dict[str, Any]:
    config_root = protocol_root / "configs"
    required = {
        "datasets.yaml",
        "models.yaml",
        "policies.yaml",
        "metrics.yaml",
        "corrections.yaml",
        "extensions.yaml",
        "statistics.yaml",
        "result_schema.yaml",
    }
    present = {path.name for path in config_root.glob("*.yaml")}
    hashes = {
        path.name: sha256_file(path)
        for path in sorted(config_root.glob("*.yaml"))
    }
    datasets = load_yaml(config_root / "datasets.yaml")
    models = load_yaml(config_root / "models.yaml")
    tasks = list(datasets.get("tasks", []))
    split_cells = sum(int(task.get("split", {}).get("repeats", 1)) for task in tasks)
    counts = {
        "families": len({str(task["family_id"]) for task in tasks}),
        "tasks": len(tasks),
        "task_split_cells": split_cells,
        "models": len(models.get("models", [])),
        "model_attempts": split_cells * len(models.get("models", [])),
    }
    return {
        "path": str(protocol_root),
        "required_configs_present": required.issubset(present),
        "missing_configs": sorted(required - present),
        "hashes": hashes,
        "counts": counts,
    }


def _environment_summary(
    package_root: Path,
    *,
    strict: bool,
) -> dict[str, Any]:
    config_path = package_root / "configs" / "environment.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected_python = str(config["python"])
    actual_python = f"{sys.version_info.major}.{sys.version_info.minor}"
    package_groups = (
        "scientific_packages",
        "paper_asset_packages",
        "data_packages",
        "monitoring_packages",
    )
    expected = {
        str(name): str(version)
        for group in package_groups
        for name, version in config.get(group, {}).items()
    }
    packages: dict[str, dict[str, Any]] = {}
    for name, version in expected.items():
        try:
            actual = metadata.version(name)
        except metadata.PackageNotFoundError:
            actual = None
        packages[name] = {
            "expected": version,
            "actual": actual,
            "match": actual == version,
        }
    checks = {
        "python": actual_python == expected_python,
        "packages": all(item["match"] for item in packages.values()),
    }
    return {
        "strict": strict,
        "config_path": str(config_path),
        "python_expected": expected_python,
        "python_actual": actual_python,
        "packages": packages,
        "package_groups_checked": list(package_groups),
        "checks": checks,
        "status": (
            "PASS"
            if all(checks.values())
            else ("FAIL" if strict else "INFORMATIONAL")
        ),
    }


def _submitted_statistical_contract(
    package_root: Path,
) -> dict[str, Any]:
    """Verify the static submitted-paper seed and semantic contract."""

    reference_root = package_root / "reference"
    seed_path = reference_root / "statistical_seed_registry.parquet"
    semantic_path = reference_root / "result_semantic_registry.parquet"
    results_path = reference_root / "reference_results.zip"
    seeds = pd.read_parquet(seed_path)
    semantics = pd.read_parquet(semantic_path)
    with zipfile.ZipFile(results_path) as archive:
        rq2 = pd.read_csv(
            archive.open("04_rq2_decision_results.csv")
        )

    endpoint = "fixed_threshold_optimization_gap_diagnostic"
    fixed_results = rq2[rq2["endpoint"].eq(endpoint)].copy()
    fixed_semantics = fixed_results[["result_id"]].merge(
        semantics,
        on="result_id",
        how="left",
        validate="one_to_one",
    )
    fixed_seeds = seeds[seeds["endpoint_id"].eq(endpoint)].copy()
    seed_registry_audit = statistical_seed_registry_audit(seeds)
    seed_key_columns = [
        "rq",
        "population_id",
        "endpoint_id",
        "policy_id",
        "budget",
        "metric_id",
        "task_role_group",
    ]
    expected_fixed_keys = {
        (
            str(row["rq"]),
            str(row["population"]),
            str(row["endpoint"]),
            str(row["policy_id"]),
            float(row["budget"]),
            str(row["metric_id"]),
            "primary",
        )
        for _, row in fixed_results.iterrows()
    }
    actual_fixed_keys = {
        (
            str(row["rq"]),
            str(row["population_id"]),
            str(row["endpoint_id"]),
            str(row["policy_id"]),
            float(row["budget"]),
            str(row["metric_id"]),
            str(row["task_role_group"]),
        )
        for _, row in fixed_seeds.iterrows()
    }
    checks = {
        "seed_rows_4320": len(seeds) == 4_320,
        "seed_rq_ownership_domain_exact": seed_registry_audit["exact"],
        "seed_keys_unique": not seeds.duplicated(
            seed_key_columns
        ).any(),
        "rq2_reference_rows_5920": len(rq2) == 5_920,
        "semantic_rows_5920": len(semantics) == 5_920,
        "semantic_result_ids_unique": not semantics[
            "result_id"
        ].duplicated().any(),
        "fixed_diagnostic_reference_rows_160": len(fixed_results)
        == 160,
        "fixed_diagnostic_semantics_primary_only": (
            len(fixed_semantics) == 160
            and not fixed_semantics["task_role_group"].isna().any()
            and set(fixed_semantics["task_role_group"]) == {"primary"}
            and set(fixed_semantics["aggregation_level"]) == {"population"}
        ),
        "fixed_diagnostic_seed_rows_160": len(fixed_seeds) == 160,
        "fixed_diagnostic_seed_roles_primary_only": set(
            fixed_seeds["task_role_group"]
        )
        == {"primary"},
        "fixed_diagnostic_seed_domain_exact": expected_fixed_keys
        == actual_fixed_keys,
    }
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "counts": {
            "seed_rows": int(len(seeds)),
            "seed_rows_by_rq": seed_registry_audit["rows_by_rq"],
            "rq2_reference_rows": int(len(rq2)),
            "semantic_rows": int(len(semantics)),
            "fixed_diagnostic_reference_rows": int(
                len(fixed_results)
            ),
            "fixed_diagnostic_seed_rows": int(len(fixed_seeds)),
        },
        "hashes": {
            "statistical_seed_registry": sha256_file(seed_path),
            "result_semantic_registry": sha256_file(semantic_path),
            "reference_results": sha256_file(results_path),
        },
    }


def run_stage00(
    root: Path,
    protocol_root: Path | None = None,
    profile: str = "full",
    strict_environment: bool = False,
) -> dict[str, Any]:
    root = root.resolve()
    protocol_root = (
        protocol_root.resolve()
        if protocol_root is not None
        else root / "protocol"
    )
    reports_dir = root / "setup" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir = root / "setup" / "run" / "manifests"
    verification_dir = root / "setup" / "run" / "verification"
    state_dir = root / "setup" / "run" / "state"

    protocol = _protocol_summary(protocol_root)
    resources = resource_snapshot()
    environment = _environment_summary(
        protocol_root.parent,
        strict=strict_environment,
    )
    submitted_statistics = _submitted_statistical_contract(
        protocol_root.parent
    )
    resource_config = load_resources(
        protocol_root.parent / "configs" / "resources.json"
    )
    matrix = build_execution_matrix(
        protocol_root,
        resources["device_plan"],
        resource_config.prediction_scheduler,
    )
    if profile == "semi-full":
        matrix = matrix[matrix["split_index"] == 0].reset_index(drop=True)
    elif profile != "full":
        raise ValueError(f"unsupported execution profile: {profile}")
    matrix_path = manifests_dir / "execution_matrix.parquet"
    atomic_write_parquet(matrix_path, matrix)

    checks = {
        "public_protocol_complete": protocol["required_configs_present"],
        "families_16": protocol["counts"]["families"] == 16,
        "tasks_22": protocol["counts"]["tasks"] == 22,
        "task_split_cells_177": protocol["counts"]["task_split_cells"] == 177,
        "models_9": protocol["counts"]["models"] == 9,
        "model_attempts_match_profile": len(matrix)
        == (198 if profile == "semi-full" else 1593),
        "matrix_pending_only": set(matrix["status"]) == {"pending"},
        "environment_lock": (
            environment["status"] == "PASS"
            if strict_environment
            else True
        ),
        "submitted_statistical_contract": (
            submitted_statistics["status"] == "PASS"
        ),
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    matrix_info = {
        "path": str(matrix_path.relative_to(root)),
        "sha256": sha256_file(matrix_path),
        "rows": int(len(matrix)),
        "columns": list(matrix.columns),
        "lane_counts": {
            str(key): int(value)
            for key, value in matrix["planned_device_lane"].value_counts().sort_index().items()
        },
    }
    profile_counts = {
        **protocol["counts"],
        "model_attempts": int(len(matrix)),
    }
    verification = {
        "stage": "00",
        "stage_name": "Public protocol and execution preflight",
        "profile": profile,
        "run_id": RUN_ID,
        "generated_at_utc": utc_now(),
        "status": status,
        "checks": checks,
        "counts": profile_counts,
        "complete_protocol_counts": protocol["counts"],
        "protocol": protocol,
        "execution_matrix": matrix_info,
        "resources": resources,
        "environment": environment,
        "submitted_statistics": submitted_statistics,
        "outputs": {
            "execution_matrix": str(matrix_path.relative_to(root)),
            "verification": "setup/run/verification/stage00_preflight.json",
            "run_state": "setup/run/state/run_state.json",
        },
    }
    verification_path = verification_dir / "stage00_preflight.json"
    atomic_write_json(verification_path, verification)
    state = {
        "run_id": RUN_ID,
        "status": status,
        "current_stage": "00",
        "updated_at_utc": utc_now(),
        "stages": {"00": verification},
    }
    state_path = state_dir / "run_state.json"
    atomic_write_json(state_path, state)
    return {
        **verification,
        "execution_matrix_path": str(matrix_path),
        "verification_path": str(verification_path),
        "run_state_path": str(state_path),
    }
