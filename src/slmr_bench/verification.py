from __future__ import annotations

import json
import platform
import sys
from urllib.error import URLError
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .acquisition import acquire_archive
from .catalog import load_dataset_catalog, load_profile
from .preparation import parse_dataset, verify_and_materialize_splits, verify_dataset_contract

DEFAULT_SEEDS = [101, 211, 307, 401, 503, 601, 701, 809, 907, 1009]


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def run_profile(
    project_root: Path,
    profile_name: str,
    raw_root: Path | None = None,
    prepared_root: Path | None = None,
    reports_root: Path | None = None,
) -> dict[str, Any]:
    config_root = project_root / "configs"
    catalog = load_dataset_catalog(config_root / "acquisition.json")
    profile = load_profile(config_root / "profiles.json", profile_name)

    raw_root = Path(raw_root) if raw_root is not None else project_root / "runs" / "cache" / "raw"
    prepared_root = Path(prepared_root) if prepared_root is not None else project_root / "runs" / "prepared"
    reports_root = Path(reports_root) if reports_root is not None else project_root / "runs" / "reports"
    reports_root.mkdir(parents=True, exist_ok=True)

    task_results: list[dict[str, Any]] = []
    for task_id in profile["task_ids"]:
        if task_id not in catalog:
            task_results.append(
                {
                    "task_id": task_id,
                    "status": "FAIL",
                    "reason": "dataset_contract_not_implemented",
                }
            )
            continue
        spec = catalog[task_id]
        try:
            archive_path, acquisition = acquire_archive(spec, raw_root)
        except (URLError, TimeoutError, ConnectionError) as exc:
            task_results.append(
                {
                    "task_id": task_id,
                    "family_id": spec.family_id,
                    "name": spec.name,
                    "status": "INPUT_REQUIRED",
                    "reason": f"{type(exc).__name__}: {exc}",
                    "action": (
                        "Restore provider access or place the exact registered "
                        "archive in the printed cache destination, then rerun "
                        "the same command."
                    ),
                }
            )
            continue
        except Exception as exc:
            task_results.append(
                {
                    "task_id": task_id,
                    "family_id": spec.family_id,
                    "name": spec.name,
                    "status": "FAIL",
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        try:
            frame = parse_dataset(spec, archive_path)
            data_contract = verify_dataset_contract(frame, spec)
            splits = verify_and_materialize_splits(frame, spec, prepared_root, DEFAULT_SEEDS)
            status = "PASS" if data_contract["status"] == "PASS" and splits["status"] == "PASS" else "FAIL"
            task_results.append(
                {
                    "task_id": task_id,
                    "family_id": spec.family_id,
                    "name": spec.name,
                    "status": status,
                    "acquisition": acquisition,
                    "data_contract": data_contract,
                    "split_contract": splits,
                }
            )
        except Exception as exc:
            task_results.append(
                {
                    "task_id": task_id,
                    "family_id": spec.family_id,
                    "name": spec.name,
                    "status": "FAIL",
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )

    statuses = [item["status"] for item in task_results]
    if task_results and all(status == "PASS" for status in statuses):
        overall = "PASS"
    elif any(status == "FAIL" for status in statuses):
        overall = "FAIL"
    else:
        overall = "INPUT_REQUIRED"
    report = {
        "report_schema_version": "1.0",
        "profile": profile_name,
        "scope": "raw acquisition through deterministic split materialization; no model fitting",
        "generated_at_utc": _utc_now(),
        "status": overall,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "task_count": len(task_results),
        "passed": sum(item["status"] == "PASS" for item in task_results),
        "failed": sum(item["status"] == "FAIL" for item in task_results),
        "input_required": sum(
            item["status"] == "INPUT_REQUIRED" for item in task_results
        ),
        "tasks": task_results,
    }
    output_path = reports_root / f"{profile_name}.json"
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
