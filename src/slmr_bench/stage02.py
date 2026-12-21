from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
import csv
import io
import json
import os
import re
import sys
import zipfile

import numpy as np
import pandas as pd

from .data_acquisition import (
    downloader_definition_for,
    source_control_entries,
    source_payload_summary,
    verify_all as verify_acquisition_all,
)
from .config import ConfigError, load_yaml
from .hashing import file_manifest, sha256_file, sha256_json
from .io import atomic_write_json, atomic_write_parquet, atomic_write_text
from .registries import DatasetSpec, load_dataset_registry
from .stage_layout import derived_stage_relative, derived_stage_root
from .status import CellStatus


RUN_ID = "SLMR-BENCH-PUBLIC-v1"
ALLOWED_STATUSES = {status.value for status in CellStatus}
DEFAULT_SPLIT_SEEDS = (101, 211, 307, 401, 503, 601, 701, 809, 907, 1009)
DEFAULT_SPLIT_FRACTIONS = {"train": 0.5, "validation": 0.25, "evaluation": 0.25}
PARTITIONS = ("train", "validation", "evaluation")


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def load_json(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return data


def _slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "-", value).strip("-").lower()
    return slug or "dataset"


def _source_manifest_path(source_root: Path | None, task_id: str) -> Path | None:
    if source_root is None:
        return None
    path = source_root / task_id / "source_manifest.json"
    return path if path.is_file() else None


def _blocked_reason(spec: DatasetSpec, source_root: Path | None) -> str:
    if source_root is None:
        return "no_authorized_stage02_source_root_configured"
    if spec.release_mode == "authenticated_downloader_only":
        return "authenticated_source_manifest_not_present"
    if spec.release_mode == "downloader_only":
        return "registered_downloader_control_not_present"
    return "authorized_raw_source_or_registered_downloader_not_present"


def _source_descriptor(spec: DatasetSpec, source_root: Path | None) -> dict[str, Any]:
    manifest_path = _source_manifest_path(source_root, spec.task_id)
    if manifest_path is None:
        return {
            "source_status": CellStatus.BLOCKED_EXTERNAL.value,
            "source_manifest_path": None,
            "actual_source_sha256": None,
            "actual_row_count": None,
            "blocked_external_reason": _blocked_reason(spec, source_root),
        }
    manifest = load_json(manifest_path)
    payload = source_payload_summary(manifest)
    return {
        "source_status": CellStatus.COMPLETE.value,
        "source_manifest_path": str(manifest_path),
        "actual_source_sha256": payload["source_payload_sha256"],
        "source_payload_file_count": payload["source_payload_file_count"],
        "source_payload_files": payload["source_payload_files"],
        "actual_row_count": manifest.get("row_count"),
        "blocked_external_reason": None,
    }


def _dataset_index_rows(
    protocol_root: Path,
    source_root: Path | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for task_order, spec in enumerate(load_dataset_registry(protocol_root)):
        source = _source_descriptor(spec, source_root)
        status = source["source_status"]
        rows.append(
            {
                "run_id": RUN_ID,
                "stage": "02",
                "task_order": task_order,
                "family_id": spec.family_id,
                "task_id": spec.task_id,
                "name": spec.name,
                "n_expected": spec.n,
                "p_expected": spec.p,
                "positive_n_expected": spec.positive_n,
                "negative_n_expected": spec.negative_n,
                "target": spec.target,
                "positive_class": spec.positive_class,
                "role": spec.role,
                "evidence": spec.evidence,
                "split_level": spec.split_level,
                "split_method": spec.split_method,
                "split_repeats": spec.split_repeats,
                "release_mode": spec.release_mode,
                "license": spec.license,
                "source_repository": spec.source_repository,
                "source_id": spec.source_id,
                "expected_fingerprint_sha256": spec.fingerprint,
                "actual_source_sha256": source["actual_source_sha256"],
                "source_payload_file_count": int(source.get("source_payload_file_count") or 0),
                "source_payload_files_json": json.dumps(source.get("source_payload_files") or [], sort_keys=True),
                "actual_row_count": source["actual_row_count"],
                "exclude_columns_json": json.dumps(list(spec.exclude_columns), sort_keys=True),
                "status": status,
                "terminal_status": status,
                "blocked_external_reason": source["blocked_external_reason"],
                "source_manifest_path": source["source_manifest_path"],
                "public_payload_copied": False,
            }
        )
    return rows


def dataset_index_frame(protocol_root: str | Path, source_root: str | Path | None = None) -> pd.DataFrame:
    source = Path(source_root) if source_root is not None else None
    rows = _dataset_index_rows(Path(protocol_root), source)
    return pd.DataFrame(rows).sort_values(["task_order"], kind="mergesort").reset_index(drop=True)


def _seed_for_split(default_seeds: Iterable[int], split_index: int) -> int:
    seeds = tuple(default_seeds)
    if split_index >= len(seeds):
        raise ValueError(f"Missing default seed for split index {split_index}")
    return int(seeds[split_index])


def _split_descriptor(spec: DatasetSpec, split_index: int, seed: int, dataset_status: str) -> dict[str, Any]:
    assignment_kind = (
        "frozen_assignment_source_pointer"
        if dataset_status == CellStatus.BLOCKED_EXTERNAL.value
        else "frozen_assignment_generation_ready"
    )
    descriptor = {
        "run_id": RUN_ID,
        "task_id": spec.task_id,
        "fingerprint": spec.fingerprint,
        "split_index": split_index,
        "seed": seed,
        "split_level": spec.split_level,
        "split_method": spec.split_method,
        "split_fractions": spec.split_fractions,
        "order_key": spec.order_key,
        "reference_task": spec.reference_task,
        "assignment_kind": assignment_kind,
        "source_status": dataset_status,
    }
    return descriptor


def split_index_frame(protocol_root: str | Path, dataset_index: pd.DataFrame) -> pd.DataFrame:
    protocol = Path(protocol_root)
    data = load_yaml(protocol / "configs" / "datasets.yaml")
    default_seeds = tuple(int(seed) for seed in data.get("default_seeds", DEFAULT_SPLIT_SEEDS))
    status_by_task = dict(zip(dataset_index["task_id"], dataset_index["status"], strict=True))
    rows: list[dict[str, Any]] = []
    for task_order, spec in enumerate(load_dataset_registry(protocol)):
        task_status = str(status_by_task[spec.task_id])
        for split_index in range(spec.split_repeats):
            seed = _seed_for_split(default_seeds, split_index)
            descriptor = _split_descriptor(spec, split_index, seed, task_status)
            split_id = f"{spec.task_id}::split_{split_index:02d}"
            rows.append(
                {
                    "run_id": RUN_ID,
                    "stage": "02",
                    "family_id": spec.family_id,
                    "task_id": spec.task_id,
                    "task_order": task_order,
                    "split_id": split_id,
                    "split_index": split_index,
                    "split_seed": seed,
                    "split_level": spec.split_level,
                    "split_method": spec.split_method,
                    "split_fractions_json": json.dumps(spec.split_fractions, sort_keys=True),
                    "order_key": spec.order_key,
                    "reference_task": spec.reference_task,
                    "assignment_kind": descriptor["assignment_kind"],
                    "assignment_materialized": task_status == CellStatus.COMPLETE.value,
                    "assignment_sha256": sha256_json(descriptor),
                    "status": task_status,
                    "terminal_status": task_status,
                    "blocked_external_reason": None
                    if task_status == CellStatus.COMPLETE.value
                    else "source_rows_unavailable_for_split_assignment",
                }
            )
    return pd.DataFrame(rows).sort_values(["task_order", "split_index"], kind="mergesort").reset_index(drop=True)


def row_pointer_frame(dataset_index: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in dataset_index.to_dict("records"):
        pointer = {
            "run_id": RUN_ID,
            "task_id": row["task_id"],
            "expected_fingerprint_sha256": row["expected_fingerprint_sha256"],
            "release_mode": row["release_mode"],
            "source_repository": row["source_repository"],
            "source_id": row["source_id"],
            "source_manifest_path": row["source_manifest_path"],
            "status": row["status"],
        }
        rows.append(
            {
                "run_id": RUN_ID,
                "stage": "02",
                "family_id": row["family_id"],
                "task_id": row["task_id"],
                "row_index_kind": "restricted_source_regeneration_pointer",
                "row_index_materialized": row["status"] == CellStatus.COMPLETE.value,
                "prepared_partition_metadata_path": None,
                "regeneration_pointer_json": json.dumps(pointer, sort_keys=True),
                "regeneration_pointer_sha256": sha256_json(pointer),
                "status": row["status"],
                "terminal_status": row["status"],
                "blocked_external_reason": row["blocked_external_reason"],
            }
        )
    return pd.DataFrame(rows).sort_values(["task_id"], kind="mergesort").reset_index(drop=True)


def preprocessing_frame(protocol_root: str | Path, split_index: pd.DataFrame) -> pd.DataFrame:
    spec_by_task = {spec.task_id: spec for spec in load_dataset_registry(protocol_root)}
    rows: list[dict[str, Any]] = []
    for row in split_index.to_dict("records"):
        spec = spec_by_task[str(row["task_id"])]
        declaration = {
            "task_id": spec.task_id,
            "split_id": row["split_id"],
            "fit_partition": "train",
            "transform_partitions": ["validation", "evaluation"],
            "excluded_columns": list(spec.exclude_columns),
            "target": spec.target,
            "positive_class": spec.positive_class,
            "state_payload_materialized": False,
        }
        rows.append(
            {
                "run_id": RUN_ID,
                "stage": "02",
                "family_id": spec.family_id,
                "task_id": spec.task_id,
                "split_id": row["split_id"],
                "fit_scope": "train_partition_only",
                "fit_partition": "train",
                "transform_partitions_json": json.dumps(["validation", "evaluation"], sort_keys=True),
                "target_excluded_from_features": True,
                "leakage_exclusions_json": json.dumps(list(spec.exclude_columns), sort_keys=True),
                "state_payload_materialized": False,
                "declaration_sha256": sha256_json(declaration),
                "status": CellStatus.COMPLETE.value,
                "terminal_status": CellStatus.COMPLETE.value,
            }
        )
    return pd.DataFrame(rows).sort_values(["task_id", "split_id"], kind="mergesort").reset_index(drop=True)


def leakage_audit_frame(dataset_index: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in dataset_index.to_dict("records"):
        count_mismatch = int(row["positive_n_expected"]) + int(row["negative_n_expected"]) != int(row["n_expected"])
        target_missing = not bool(row["target"])
        positive_missing = not bool(row["positive_class"])
        mismatch = count_mismatch or target_missing or positive_missing
        rows.append(
            {
                "run_id": RUN_ID,
                "stage": "02",
                "family_id": row["family_id"],
                "task_id": row["task_id"],
                "target": row["target"],
                "positive_class": row["positive_class"],
                "positive_negative_sum_matches_n": not count_mismatch,
                "target_declared": not target_missing,
                "positive_class_declared": not positive_missing,
                "leakage_exclusions_declared": bool(json.loads(row["exclude_columns_json"])),
                "raw_column_audit_status": row["status"],
                "mismatch": mismatch,
                "status": CellStatus.FAILED.value if mismatch else CellStatus.COMPLETE.value,
                "terminal_status": CellStatus.FAILED.value if mismatch else CellStatus.COMPLETE.value,
            }
        )
    return pd.DataFrame(rows).sort_values(["task_id"], kind="mergesort").reset_index(drop=True)


def duplicate_overlap_frame(split_index: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in split_index.to_dict("records"):
        unavailable = row["status"] != CellStatus.COMPLETE.value
        rows.append(
            {
                "run_id": RUN_ID,
                "stage": "02",
                "family_id": row["family_id"],
                "task_id": row["task_id"],
                "split_id": row["split_id"],
                "audit_kind": "cross_partition_duplicate_overlap",
                "train_validation_overlap_n": None,
                "train_evaluation_overlap_n": None,
                "validation_evaluation_overlap_n": None,
                "raw_rows_required": True,
                "status": CellStatus.BLOCKED_EXTERNAL.value if unavailable else CellStatus.COMPLETE.value,
                "terminal_status": CellStatus.BLOCKED_EXTERNAL.value if unavailable else CellStatus.COMPLETE.value,
                "blocked_external_reason": "source_rows_unavailable_for_duplicate_overlap_audit"
                if unavailable
                else None,
            }
        )
    return pd.DataFrame(rows).sort_values(["task_id", "split_id"], kind="mergesort").reset_index(drop=True)


def source_license_metadata(dataset_index: pd.DataFrame) -> dict[str, Any]:
    tasks: list[dict[str, Any]] = []
    for row in dataset_index.to_dict("records"):
        tasks.append(
            {
                "task_id": row["task_id"],
                "family_id": row["family_id"],
                "name": row["name"],
                "release_mode": row["release_mode"],
                "license": row["license"],
                "source_repository": row["source_repository"],
                "source_id": row["source_id"],
                "expected_fingerprint_sha256": row["expected_fingerprint_sha256"],
                "actual_source_sha256": row["actual_source_sha256"],
                "status": row["status"],
                "blocked_external_reason": row["blocked_external_reason"],
                "public_payload_copied": bool(row["public_payload_copied"]),
            }
        )
    return {
        "run_id": RUN_ID,
        "stage": "02",
        "task_count": len(tasks),
        "tasks": tasks,
        "restricted_raw_data_policy": {
            "public_artifact_raw_payloads_copied": False,
            "restricted_payload_public_release_violations": 0,
        },
    }


def family_metadata(protocol_root: str | Path, dataset_index: pd.DataFrame) -> dict[str, Any]:
    data = load_yaml(Path(protocol_root) / "configs" / "datasets.yaml")
    family_rows = (
        dataset_index.groupby("family_id", sort=True)
        .agg(task_count=("task_id", "count"), split_cells=("split_repeats", "sum"))
        .reset_index()
        .to_dict("records")
    )
    return {
        "run_id": RUN_ID,
        "stage": "02",
        "families": family_rows,
        "family_aggregation": data.get("family_aggregation", {}),
        "duplicate_policy": data.get("duplicate_policy", {}),
    }


def dataset_source_locators(protocol_root: str | Path) -> dict[str, tuple[str, str]]:
    """Source repository and id of every task, as the acquisition step uses them.

    Sixteen tasks carry no source fields in the dataset registry; their source
    is defined by the acquisition code. The cards name the source from there.
    """

    locators: dict[str, tuple[str, str]] = {}
    for spec in load_dataset_registry(protocol_root):
        definition = downloader_definition_for(spec)
        locators[spec.task_id] = (
            str(definition.source_repository),
            str(definition.source_id),
        )
    return locators


def _card_source(row: dict[str, Any], locators: dict[str, tuple[str, str]] | None) -> tuple[Any, Any]:
    repository, source_id = row["source_repository"], row["source_id"]
    registered = not (pd.isna(repository) or pd.isna(source_id))
    if registered or not locators or str(row["task_id"]) not in locators:
        return repository, source_id
    return locators[str(row["task_id"])]


def write_dataset_cards(
    dataset_index: pd.DataFrame,
    card_root: str | Path,
    source_locators: dict[str, tuple[str, str]] | None = None,
    text_root: str | Path | None = None,
) -> list[Path]:
    """Write one card per task: the registry values, then the task's text.

    The text of a task (task documentation; source, citation, and license) is
    the file `<task_id>.md` under `dataset_cards/text/` of the package. It is
    appended as written; a task without such a file gets the registry values
    only. The text is documentation and enters no computation.
    """

    root = Path(card_root)
    root.mkdir(parents=True, exist_ok=True)
    text_dir = (
        Path(text_root)
        if text_root is not None
        else Path(__file__).resolve().parents[2] / "dataset_cards" / "text"
    )
    paths: list[Path] = []
    for row in dataset_index.to_dict("records"):
        source_repository, source_id = _card_source(row, source_locators)
        path = root / f"{row['task_id']}_{_slug(row['name'])}.md"
        text = "\n".join(
            [
                f"# {row['task_id']} - {row['name']}",
                "",
                f"- Family: `{row['family_id']}`",
                f"- Role: `{row['role']}`",
                f"- Evidence level: `{row['evidence']}`",
                f"- Expected rows/features: `{row['n_expected']}` / `{row['p_expected']}`",
                f"- Target: `{row['target']}`",
                f"- Positive class: `{row['positive_class']}`",
                f"- Split: `{row['split_level']}` `{row['split_method']}` x `{row['split_repeats']}`",
                f"- Release mode: `{row['release_mode']}`",
                f"- License: `{row['license']}`",
                f"- Source repository/id: `{source_repository}` / `{source_id}`",
                f"- Frozen fingerprint: `{row['expected_fingerprint_sha256']}`",
                f"- Stage 02 status: `{row['status']}`",
                f"- Blocked external reason: `{row['blocked_external_reason']}`",
                "",
                "This card is public-safe metadata only. It does not contain raw rows, credentials,",
                "checkpoint payloads, or restricted source data.",
                "",
            ]
        )
        task_text = text_dir / f"{row['task_id']}.md"
        if task_text.is_file():
            text = text + "\n" + task_text.read_text(encoding="utf-8")
        atomic_write_text(path, text)
        paths.append(path)
    return paths


def _frame_hash(frame: pd.DataFrame) -> str:
    records = frame.where(pd.notna(frame), None).to_dict("records")
    return sha256_json(records)


def _write_frame(path: Path, frame: pd.DataFrame) -> None:
    atomic_write_parquet(path, frame)


def _zip_member_bytes(downloads: Path, zip_name: str, member_name: str) -> bytes:
    path = downloads / zip_name
    if not path.is_file():
        raise ConfigError(f"Stage 02 source zip missing: {path}")
    with zipfile.ZipFile(path) as archive:
        return archive.read(member_name)


def _read_zip_csv(downloads: Path, zip_name: str, member_name: str, **kwargs: Any) -> pd.DataFrame:
    payload = _zip_member_bytes(downloads, zip_name, member_name)
    return pd.read_csv(io.BytesIO(payload), **kwargs)


def _read_nested_zip_csv(downloads: Path, zip_name: str, inner_zip: str, member_name: str, **kwargs: Any) -> pd.DataFrame:
    payload = _zip_member_bytes(downloads, zip_name, inner_zip)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        return pd.read_csv(archive.open(member_name), **kwargs)


def _read_arff(path: Path) -> pd.DataFrame:
    attributes: list[str] = []
    rows: list[list[str | None]] = []
    in_data = False
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        lower = line.lower()
        if lower.startswith("@attribute"):
            match = re.match(r"@attribute\s+('([^']+)'|\"([^\"]+)\"|(\S+))\s+(.+)", line, flags=re.IGNORECASE)
            if not match:
                raise ConfigError(f"Cannot parse ARFF attribute line in {path}: {line}")
            attributes.append(match.group(2) or match.group(3) or match.group(4) or "")
        elif lower.startswith("@data"):
            in_data = True
        elif in_data:
            parsed = next(csv.reader([line]))
            rows.append([None if value == "?" else value for value in parsed])
    if not attributes or not rows:
        raise ConfigError(f"ARFF payload has no parsed data: {path}")
    return pd.DataFrame(rows, columns=attributes)


def _coerce_missing(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.replace({"?": pd.NA, "na": pd.NA, "NA": pd.NA})
    for column in frame.columns:
        if column == "row_id":
            continue
        try:
            frame[column] = pd.to_numeric(frame[column])
        except (TypeError, ValueError):
            pass
    return frame


def _finalize_task_frame(spec: DatasetSpec, frame: pd.DataFrame) -> pd.DataFrame:
    if spec.target not in frame.columns:
        raise ConfigError(f"{spec.task_id} parsed frame missing target column {spec.target!r}")
    frame = frame.copy()
    frame.insert(0, "row_id", [f"{spec.task_id}::row_{idx:07d}" for idx in range(len(frame))])
    if len(frame) != spec.n:
        raise ConfigError(f"{spec.task_id} parsed row count {len(frame)} != protocol n {spec.n}")
    if frame["row_id"].duplicated().any():
        raise ConfigError(f"{spec.task_id} parsed duplicate row_id")
    feature_columns = [column for column in frame.columns if column not in {"row_id", spec.target, *spec.exclude_columns}]
    if len(feature_columns) < 1:
        raise ConfigError(f"{spec.task_id} has no feature columns after leakage exclusions")
    return _coerce_missing(frame)


def _parse_task_frame(spec: DatasetSpec, source_root: Path) -> pd.DataFrame:
    downloads = source_root / spec.task_id / "downloads"
    task = spec.task_id
    if task == "M01-T1":
        data = _read_zip_csv(downloads, "uci_179_secom.zip", "secom.data", sep=r"\s+", header=None)
        data.columns = [f"sensor_{idx:03d}" for idx in range(data.shape[1])]
        labels = _read_zip_csv(downloads, "uci_179_secom.zip", "secom_labels.data", sep=r"\s+", header=None, names=[spec.target, "Time"])
        frame = pd.concat([data, labels], axis=1).copy()
        frame["parsed Time"] = pd.to_datetime(frame["Time"], dayfirst=True, errors="coerce")
    elif task == "M02-T1":
        train = _read_zip_csv(downloads, "uci_421_aps_failure_at_scania_trucks.zip", "aps_failure_training_set.csv", skiprows=20, na_values=["na"])
        test = _read_zip_csv(downloads, "uci_421_aps_failure_at_scania_trucks.zip", "aps_failure_test_set.csv", skiprows=20, na_values=["na"])
        train = train.copy()
        test = test.copy()
        train["official_partition"] = "train"
        test["official_partition"] = "evaluation"
        frame = pd.concat([train, test], ignore_index=True)
        frame[spec.target] = frame[spec.target].map({"pos": spec.positive_class, "neg": "negative"})
    elif task == "M03-T1":
        columns = [
            "timestamp",
            "cylinder_number",
            "customer",
            "job_number",
            "grain_screened",
            "ink_color",
            "proof_on_ctd_ink",
            "blade_mfg",
            "cylinder_division",
            "paper_type",
            "ink_type",
            "direct_steam",
            "solvent_type",
            "type_on_cylinder",
            "press_type",
            "press",
            "unit_number",
            "cylinder_size",
            "paper_mill_location",
            "plating_tank",
            "proof_cut",
            "viscosity",
            "caliper",
            "ink_temperature",
            "humidity",
            "roughness",
            "blade_pressure",
            "varnish_pct",
            "press_speed",
            "ink_pct",
            "solvent_pct",
            "esa_voltage",
            "esa_amperage",
            "wax",
            "hardener",
            "roller_durometer",
            "current_density",
            "anode_space_ratio",
            "chrome_content",
            "band_type",
        ]
        text = _zip_member_bytes(downloads, "uci_32_cylinder_bands.zip", "bands.data").decode("latin1")
        raw_rows = list(csv.reader(text.splitlines()))
        fixed_rows: list[list[str]] = []
        idx = 0
        while idx < len(raw_rows):
            row = raw_rows[idx]
            if not row:
                idx += 1
                continue
            if len(row) == len(columns):
                fixed_rows.append(row)
                idx += 1
            elif idx + 1 < len(raw_rows) and row and row[-1] == "" and len(row[:-1]) + len(raw_rows[idx + 1]) == len(columns):
                fixed_rows.append(row[:-1] + raw_rows[idx + 1])
                idx += 2
            else:
                raise ConfigError(f"{task} malformed CSV row {idx + 1} has {len(row)} columns")
        frame = pd.DataFrame(fixed_rows, columns=columns).replace({"?": pd.NA})
    elif task.startswith("M04-T"):
        frame = _read_arff(next(downloads.glob("openml_*.arff")))
        frame[spec.target] = frame[spec.target].map({"1": spec.positive_class, "0": "uncontaminated(0)"}).fillna(frame[spec.target])
    elif task == "M05-T1":
        raw = _read_zip_csv(
            downloads,
            "Resistance Spot Welding Insights A Dataset Integrating Process Parameters, Infrared, and Surface Imaging.zip",
            "Resistance Spot Welding Insights A Dataset Integrating Process Parameters, Infrared, and Surface Imaging/Data_RSW.csv",
            encoding="utf-8-sig",
        )
        first = raw.groupby("Sample ID", sort=True).first().reset_index()
        readings = raw.groupby("Sample ID", sort=True).size().rename("n_readings").reset_index()
        frame = first.merge(readings, on="Sample ID", how="inner", validate="1:1")
    elif task == "M06-T1":
        frame = _read_zip_csv(downloads, "train_numeric.csv.zip", "train_numeric.csv")
    elif task == "M07-T1":
        frame = _read_zip_csv(downloads, "uci_186_wine_quality.zip", "winequality-red.csv", sep=";")
        frame[spec.target] = (pd.to_numeric(frame["quality"], errors="coerce") >= 7).astype(int)
    elif task == "M07-T2":
        frame = _read_zip_csv(downloads, "uci_186_wine_quality.zip", "winequality-white.csv", sep=";")
        frame[spec.target] = (pd.to_numeric(frame["quality"], errors="coerce") >= 7).astype(int)
    elif task.startswith("M08-T"):
        payload = _zip_member_bytes(downloads, "uci_963_ur3_cobotops.zip", "dataset_02052023.xlsx")
        frame = pd.read_excel(io.BytesIO(payload), sheet_name="data", engine="openpyxl")
        if task == "M08-T1":
            frame = frame[frame[spec.target].notna()].reset_index(drop=True)
    elif task == "M09-T1":
        columns = _zip_member_bytes(downloads, "uci_198_steel_plates_faults.zip", "Faults27x7_var").decode("utf-8").splitlines()
        frame = _read_zip_csv(downloads, "uci_198_steel_plates_faults.zip", "Faults.NNA", sep="\t", header=None, names=columns)
    elif task == "M10-T1":
        payload = _zip_member_bytes(downloads, "uci_266_seismic_bumps.zip", "seismic-bumps.arff")
        tmp = downloads / ".seismic-bumps.tmp.arff"
        tmp.write_bytes(payload)
        try:
            frame = _read_arff(tmp)
        finally:
            tmp.unlink(missing_ok=True)
    elif task == "A01-T1":
        frame = _read_zip_csv(
            downloads,
            "uci_161_mammographic_mass.zip",
            "mammographic_masses.data",
            header=None,
            names=["BI-RADS", "Age", "Shape", "Margin", "Density", "severity"],
            na_values=["?"],
        )
    elif task == "A02-T1":
        frame = _read_zip_csv(downloads, "uci_383_cervical_cancer_risk_factors.zip", "risk_factors_cervical_cancer.csv", na_values=["?"])
    elif task == "A03-T1":
        columns = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]
        frame = _read_zip_csv(downloads, "uci_45_heart_disease.zip", "processed.cleveland.data", header=None, names=columns, na_values=["?"])
        frame[spec.target] = (pd.to_numeric(frame["num"], errors="coerce") > 0).astype(int)
    elif task == "A04-T1":
        frame = _read_zip_csv(downloads, "uci_522_south_german_credit.zip", "SouthGermanCredit.asc", sep=r"\s+")
    elif task == "A05-T1":
        frame = _read_nested_zip_csv(downloads, "uci_222_bank_marketing.zip", "bank.zip", "bank-full.csv", sep=";")
    elif task == "A06-T1":
        payload = _zip_member_bytes(downloads, "uci_350_default_of_credit_card_clients.zip", "default of credit card clients.xls")
        frame = pd.read_excel(io.BytesIO(payload), header=1, engine="xlrd")
    else:
        raise ConfigError(f"{task} has no Stage 02 source parser")
    return _finalize_task_frame(spec, frame)


def _binary_target_values(frame: pd.DataFrame, spec: DatasetSpec) -> pd.Series:
    from .stage03 import _binary_target

    return _binary_target(frame[spec.target], spec)


def _fractions(spec: DatasetSpec) -> dict[str, float]:
    fractions = dict(spec.split_fractions or DEFAULT_SPLIT_FRACTIONS)
    missing = set(PARTITIONS) - set(fractions)
    if missing:
        raise ConfigError(f"{spec.task_id} split fractions missing partitions: {sorted(missing)}")
    total = sum(float(fractions[name]) for name in PARTITIONS)
    if total <= 0:
        raise ConfigError(f"{spec.task_id} split fractions sum must be positive")
    return {name: float(fractions[name]) / total for name in PARTITIONS}


def _stable_shuffle(values: np.ndarray, seed: int, salt: str) -> np.ndarray:
    rng = np.random.default_rng(seed ^ int(sha256_json(salt)[:8], 16))
    shuffled = values.copy()
    rng.shuffle(shuffled)
    return shuffled


def _stratified_indices(y: pd.Series, fractions: dict[str, float], seed: int, salt: str) -> dict[str, np.ndarray]:
    labels = y.astype(str).to_numpy()
    buckets: dict[str, list[int]] = {}
    for idx, label in enumerate(labels):
        buckets.setdefault(label, []).append(idx)
    out = {name: [] for name in PARTITIONS}
    for label in sorted(buckets):
        values = _stable_shuffle(np.array(buckets[label], dtype=np.int64), seed, f"{salt}|{label}")
        n = len(values)
        n_train = int(round(n * fractions["train"]))
        n_validation = int(round(n * fractions["validation"]))
        if n_train + n_validation > n:
            n_validation = max(0, n - n_train)
        out["train"].extend(values[:n_train].tolist())
        out["validation"].extend(values[n_train : n_train + n_validation].tolist())
        out["evaluation"].extend(values[n_train + n_validation :].tolist())
    return {name: np.array(sorted(indices), dtype=np.int64) for name, indices in out.items()}


def _chronological_indices(frame: pd.DataFrame, spec: DatasetSpec, fractions: dict[str, float]) -> dict[str, np.ndarray]:
    order_key = spec.order_key or ""
    if order_key == "Timestamp_then_raw_row_index":
        sort_columns = ["Timestamp", "row_id"]
    elif order_key in frame.columns:
        sort_columns = [order_key, "row_id"]
    else:
        raise ConfigError(f"{spec.task_id} chronological order key not present: {order_key}")
    ordered = frame.sort_values(sort_columns, kind="mergesort").index.to_numpy()
    n_train = int(round(len(ordered) * fractions["train"]))
    n_validation = int(round(len(ordered) * fractions["validation"]))
    return {
        "train": np.sort(ordered[:n_train]),
        "validation": np.sort(ordered[n_train : n_train + n_validation]),
        "evaluation": np.sort(ordered[n_train + n_validation :]),
    }


def _group_indices(frame: pd.DataFrame, spec: DatasetSpec, fractions: dict[str, float], seed: int) -> dict[str, np.ndarray]:
    group_column = "cylinder_number"
    if group_column not in frame.columns:
        raise ConfigError(f"{spec.task_id} group split key not present: {group_column}")
    groups = frame[group_column].astype(str)
    group_labels = groups.drop_duplicates().to_numpy()
    shuffled = _stable_shuffle(group_labels, seed, spec.task_id)
    n_train = int(round(len(shuffled) * fractions["train"]))
    n_validation = int(round(len(shuffled) * fractions["validation"]))
    group_part = {
        "train": set(shuffled[:n_train]),
        "validation": set(shuffled[n_train : n_train + n_validation]),
        "evaluation": set(shuffled[n_train + n_validation :]),
    }
    return {name: frame.index[groups.isin(group_part[name])].to_numpy(dtype=np.int64) for name in PARTITIONS}


def _official_m02_indices(frame: pd.DataFrame, spec: DatasetSpec, seed: int) -> dict[str, np.ndarray]:
    train_pool = frame.index[frame["official_partition"] == "train"].to_numpy(dtype=np.int64)
    evaluation = frame.index[frame["official_partition"] == "evaluation"].to_numpy(dtype=np.int64)
    y_pool = _binary_target_values(frame.loc[train_pool], spec)
    fractions = {"train": 2 / 3, "validation": 1 / 3, "evaluation": 0.0}
    assigned = _stratified_indices(y_pool.reset_index(drop=True), fractions, seed, f"{spec.task_id}|official_train")
    return {
        "train": np.sort(train_pool[assigned["train"]]),
        "validation": np.sort(train_pool[assigned["validation"]]),
        "evaluation": np.sort(evaluation),
    }


def _partition_indices(frame: pd.DataFrame, spec: DatasetSpec, split_index: int, seed: int) -> dict[str, np.ndarray]:
    fractions = _fractions(spec)
    if spec.split_method == "official_test_evaluation":
        return _official_m02_indices(frame, spec, seed)
    if spec.split_method == "chronological":
        return _chronological_indices(frame, spec, fractions)
    if spec.split_method == "repeated_stratified_group":
        return _group_indices(frame, spec, fractions, seed)
    if spec.split_method in {"repeated_stratified_shared_family_assignment", "repeated_stratified_shared_seed_family"}:
        salt_task = spec.reference_task or spec.family_id
        return _stratified_indices(_binary_target_values(frame, spec), fractions, seed, f"{salt_task}|{split_index}")
    return _stratified_indices(_binary_target_values(frame, spec), fractions, seed, f"{spec.task_id}|{split_index}")


def _schema_hash(frame: pd.DataFrame) -> str:
    return sha256_json([{"name": str(column), "dtype": str(dtype)} for column, dtype in zip(frame.columns, frame.dtypes, strict=True)])


def materialize_partition_files(
    protocol_root: str | Path,
    source_root: str | Path,
    output_root: str | Path,
    split_index: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    protocol = Path(protocol_root)
    source = Path(source_root)
    output = Path(output_root)
    specs = {spec.task_id: spec for spec in load_dataset_registry(protocol)}
    manifest_rows: list[dict[str, Any]] = []
    duplicate_rows: list[dict[str, Any]] = []
    blockers: list[str] = []
    frames: dict[str, pd.DataFrame] = {}

    task_ids = split_index["task_id"].drop_duplicates().tolist()
    for task_number, task_id in enumerate(task_ids, start=1):
        spec = specs[str(task_id)]
        print(
            f"[partitions] [PARSE] {task_number:02d}/{len(task_ids):02d} "
            f"{spec.task_id} {spec.name}",
            file=sys.stderr,
            flush=True,
        )
        try:
            frames[spec.task_id] = _parse_task_frame(spec, source)
            print(
                f"[partitions] [PASS]  {task_number:02d}/"
                f"{len(task_ids):02d} {spec.task_id} "
                f"rows={len(frames[spec.task_id])}",
                file=sys.stderr,
                flush=True,
            )
        except Exception as exc:
            blockers.append(f"{spec.task_id}:source_row_parse_failed:{type(exc).__name__}:{exc}")
            print(
                f"[partitions] [FAIL]  {task_number:02d}/"
                f"{len(task_ids):02d} {spec.task_id}: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )

    if blockers:
        return pd.DataFrame(manifest_rows), pd.DataFrame(duplicate_rows), blockers

    split_records = split_index.sort_values(
        ["task_order", "split_index"],
        kind="mergesort",
    ).to_dict("records")
    split_report_interval = max(1, len(split_records) // 10)
    print(
        f"[partitions] [WRITE] {len(split_records)} task-splits -> "
        f"{len(split_records) * len(PARTITIONS)} partition files",
        file=sys.stderr,
        flush=True,
    )
    for split_number, split_row in enumerate(split_records, start=1):
        spec = specs[str(split_row["task_id"])]
        frame = frames[spec.task_id]
        seed = int(split_row["split_seed"])
        assignments = _partition_indices(frame, spec, int(split_row["split_index"]), seed)
        row_sets = {name: set(frame.iloc[indices]["row_id"].astype(str).tolist()) for name, indices in assignments.items()}
        duplicate_rows.append(
            {
                "run_id": RUN_ID,
                "stage": "02",
                "family_id": spec.family_id,
                "task_id": spec.task_id,
                "split_id": split_row["split_id"],
                "audit_kind": "cross_partition_duplicate_overlap",
                "train_validation_overlap_n": len(row_sets["train"] & row_sets["validation"]),
                "train_evaluation_overlap_n": len(row_sets["train"] & row_sets["evaluation"]),
                "validation_evaluation_overlap_n": len(row_sets["validation"] & row_sets["evaluation"]),
                "raw_rows_required": True,
                "status": CellStatus.COMPLETE.value,
                "terminal_status": CellStatus.COMPLETE.value,
                "blocked_external_reason": None,
            }
        )
        for partition in PARTITIONS:
            rel_path = derived_stage_relative(2) / "partitions" / spec.task_id / str(split_row["split_id"]).replace("::", "__") / f"{partition}.parquet"
            path = output / "derived" / "stage05" / "partitions" / spec.task_id / str(split_row["split_id"]).replace("::", "__") / f"{partition}.parquet"
            partition_frame = frame.iloc[assignments[partition]].copy()
            partition_frame["partition"] = partition
            if partition_frame.empty:
                blockers.append(f"{spec.task_id}:{split_row['split_id']}:{partition}:empty_partition")
                continue
            _write_frame(path, partition_frame)
            manifest_rows.append(
                {
                    "run_id": RUN_ID,
                    "stage": "02",
                    "family_id": spec.family_id,
                    "task_id": spec.task_id,
                    "split_id": split_row["split_id"],
                    "split_index": int(split_row["split_index"]),
                    "partition": partition,
                    "path": str(rel_path),
                    "row_count": int(len(partition_frame)),
                    "column_count": int(len(partition_frame.columns)),
                    "schema_hash": _schema_hash(partition_frame),
                    "sha256": sha256_file(path),
                    "size_bytes": int(path.stat().st_size),
                    "target": spec.target,
                    "feature_columns_json": json.dumps(
                        [column for column in partition_frame.columns if column not in {"row_id", "partition", spec.target, *spec.exclude_columns}],
                        sort_keys=True,
                    ),
                    "status": CellStatus.COMPLETE.value,
                    "terminal_status": CellStatus.COMPLETE.value,
                }
            )
        if (
            split_number == len(split_records)
            or split_number % split_report_interval == 0
        ):
            print(
                f"[partitions] [RUNNING] task-splits "
                f"{split_number}/{len(split_records)} "
                f"({100.0 * split_number / len(split_records):.1f}%) | "
                f"partition_files={len(manifest_rows)}/"
                f"{len(split_records) * len(PARTITIONS)}",
                file=sys.stderr,
                flush=True,
            )
    manifest = pd.DataFrame(manifest_rows).sort_values(["task_id", "split_index", "partition"], kind="mergesort").reset_index(drop=True)
    duplicate = pd.DataFrame(duplicate_rows).sort_values(["task_id", "split_id"], kind="mergesort").reset_index(drop=True)
    return manifest, duplicate, blockers


def _scan_paths(root: Path, patterns: tuple[str, ...]) -> list[str]:
    hits: list[str] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = str(path.relative_to(root))
        if any(re.search(pattern, rel) for pattern in patterns):
            hits.append(rel)
    return sorted(hits)


def _bytecode_paths(root: Path) -> list[str]:
    return sorted(
        str(path.relative_to(root))
        for path in root.rglob("*")
        if "__pycache__" in path.parts or path.suffix == ".pyc"
    )


def _update_run_state(state_path: Path, verification: dict[str, Any], output_paths: dict[str, str]) -> None:
    state = load_json(state_path) if state_path.is_file() else {}
    state.update(
        {
            "run_id": RUN_ID,
            "current_stage": "02",
            "completed_stage": "02" if verification["stage02_status"] == "BLOCKED_EXTERNAL" else state.get("completed_stage"),
            "stage02_status": verification["stage02_status"],
            "stage_scope": "data_split_materialization_only",
            "updated_at_utc": verification["generated_at_utc"],
            "blockers": verification["blockers"],
            "counts": {**state.get("counts", {}), "stage02": verification["counts"]},
            "hashes": {**state.get("hashes", {}), **verification["hashes"]},
            "artifacts": {**state.get("artifacts", {}), **output_paths},
            "next_stage": "03_blocked_until_authorized_sources_available",
        }
    )
    atomic_write_json(state_path, state)


def run_stage02(
    root: str | Path,
    protocol_root: str | Path,
    output_root: str | Path,
    dataset_card_root: str | Path,
    source_root: str | Path | None = None,
    state_path: str | Path | None = None,
) -> dict[str, Any]:
    root_path = Path(root).resolve()
    protocol_path = Path(protocol_root).resolve()
    output_path = Path(output_root).resolve()
    card_path = Path(dataset_card_root).resolve()
    source_path = Path(source_root).resolve() if source_root is not None else root_path / "setup" / "run" / "cache" / "datasets"

    manifests_dir = output_path / "manifests"
    derived_dir = derived_stage_root(root_path, 2)
    verification_dir = output_path / "verification"

    acquisition_verify = verify_acquisition_all(protocol_path, source_path, artifact_root=root_path / "artifact")
    dataset_index = dataset_index_frame(protocol_path, source_path)
    split_index = split_index_frame(protocol_path, dataset_index)
    split_index_replay = split_index_frame(protocol_path, dataset_index)
    row_pointers = row_pointer_frame(dataset_index)
    preprocessing = preprocessing_frame(protocol_path, split_index)
    leakage = leakage_audit_frame(dataset_index)
    partition_manifest, duplicate, partition_blockers = materialize_partition_files(protocol_path, source_path, output_path, split_index)
    source_license = source_license_metadata(dataset_index)
    families = family_metadata(protocol_path, dataset_index)

    outputs = {
        "stage02_dataset_index": "setup/run/manifests/stage02_dataset_index.parquet",
        "stage02_split_index": "setup/run/manifests/stage02_split_index.parquet",
        "stage02_row_index_pointers": "setup/run/derived/stage05/row_index_pointers.parquet",
        "stage02_partition_manifest": "setup/run/manifests/stage02_partition_manifest.parquet",
        "stage02_preprocessing_metadata": "setup/run/derived/stage05/preprocessing_metadata.parquet",
        "stage02_leakage_audit": "setup/run/derived/stage05/leakage_audit.parquet",
        "stage02_duplicate_overlap_audit": "setup/run/derived/stage05/duplicate_overlap_audit.parquet",
        "stage02_source_license_checksums": "setup/run/derived/stage05/source_license_checksums.json",
        "stage02_family_metadata": "setup/run/derived/stage05/family_metadata.json",
        "stage02_verification": "setup/run/verification/stage02_data_materialization.json",
    }
    concrete = {key: root_path / rel for key, rel in outputs.items()}

    _write_frame(concrete["stage02_dataset_index"], dataset_index)
    _write_frame(concrete["stage02_split_index"], split_index)
    _write_frame(concrete["stage02_row_index_pointers"], row_pointers)
    _write_frame(concrete["stage02_partition_manifest"], partition_manifest)
    _write_frame(concrete["stage02_preprocessing_metadata"], preprocessing)
    _write_frame(concrete["stage02_leakage_audit"], leakage)
    _write_frame(concrete["stage02_duplicate_overlap_audit"], duplicate)
    atomic_write_json(concrete["stage02_source_license_checksums"], source_license)
    atomic_write_json(concrete["stage02_family_metadata"], families)
    card_files = write_dataset_cards(
        dataset_index,
        card_path,
        dataset_source_locators(protocol_path),
    )

    reports_path = root_path / "setup" / "reports"
    setup_reports_empty = not reports_path.exists() or not any(reports_path.iterdir())
    stage02_scan_roots = [derived_dir, card_path]
    bytecode_paths = sorted(
        f"{scan_root.relative_to(root_path)}/{rel}"
        if scan_root.is_relative_to(root_path)
        else f"{scan_root}/{rel}"
        for scan_root in stage02_scan_roots
        if scan_root.exists()
        for rel in _bytecode_paths(scan_root)
    )
    model_artifact_hits = _scan_paths(
        derived_dir,
        (
            r"(^|/)predictions?(/|$)",
            r"(^|/)model_run_index\.",
            r"(^|/)model_predictions\.",
            r"(^|/)fitted_models?(/|$)",
        ),
    )
    public_payload_hits = [
        str(path.relative_to(root_path))
        for path in card_path.rglob("*")
        if path.is_file() and path.stat().st_size > 1024 * 1024
    ]
    dataset_status_counts = dataset_index["status"].value_counts().sort_index().to_dict()
    split_status_counts = split_index["status"].value_counts().sort_index().to_dict()
    duplicate_status_counts = duplicate["status"].value_counts().sort_index().to_dict() if "status" in duplicate.columns else {}
    partition_status_counts = partition_manifest["status"].value_counts().sort_index().to_dict() if not partition_manifest.empty else {}
    partition_file_count = int(len(partition_manifest))
    actual_partition_files = int(sum((root_path / str(path)).is_file() for path in partition_manifest.get("path", pd.Series(dtype=str)).tolist()))
    partition_counts_by_name = (
        partition_manifest["partition"].value_counts().sort_index().to_dict() if not partition_manifest.empty else {}
    )
    partition_sha_missing = int(partition_manifest["sha256"].isna().sum()) if not partition_manifest.empty else 0
    partition_empty_files = int((partition_manifest["row_count"] <= 0).sum()) if not partition_manifest.empty else 531
    partition_schema_missing = int(partition_manifest["schema_hash"].isna().sum()) if not partition_manifest.empty else 531
    target_leakage_mismatches = int(leakage["mismatch"].sum())
    split_nondeterminism = 0 if _frame_hash(split_index) == _frame_hash(split_index_replay) else 1

    counts = {
        "source_control_entries": int(acquisition_verify["source_control_entries"]),
        "downloader_definitions": int(acquisition_verify["downloader_definitions"]),
        "terminal_acquisition_statuses": int(acquisition_verify["terminal_acquisition_statuses"]),
        "checksum_mismatches": int(acquisition_verify["checksum_mismatches"]),
        "source_payloads_verified": int(acquisition_verify.get("source_payloads_verified", 0)),
        "protocol_runtime_registry_mismatches": int(acquisition_verify["protocol_runtime_registry_mismatches"]),
        "raw_dataset_payloads_in_artifact_release_tree": int(acquisition_verify["raw_dataset_payloads_in_artifact_release_tree"]),
        "dataset_tasks_accounted": int(len(dataset_index)),
        "dataset_tasks_expected": 22,
        "split_cells_accounted": int(len(split_index)),
        "split_cells_expected": 177,
        "partition_files_expected": 531,
        "partition_manifest_rows": partition_file_count,
        "partition_files_present": actual_partition_files,
        "partition_status_counts": {str(k): int(v) for k, v in partition_status_counts.items()},
        "partition_counts_by_name": {str(k): int(v) for k, v in partition_counts_by_name.items()},
        "partition_sha_missing": partition_sha_missing,
        "partition_empty_files": partition_empty_files,
        "partition_schema_missing": partition_schema_missing,
        "dataset_status_counts": {str(k): int(v) for k, v in dataset_status_counts.items()},
        "split_status_counts": {str(k): int(v) for k, v in split_status_counts.items()},
        "preprocessing_rows": int(len(preprocessing)),
        "duplicate_overlap_rows": int(len(duplicate)),
        "duplicate_status_counts": {str(k): int(v) for k, v in duplicate_status_counts.items()},
        "dataset_card_files": len(card_files),
        "target_positive_leakage_mismatches": target_leakage_mismatches,
        "split_nondeterminism": split_nondeterminism,
        "restricted_payload_public_release_violations": len(public_payload_hits),
        "model_fitting_prediction_artifacts": len(model_artifact_hits),
        "setup_reports_files": 0 if setup_reports_empty else len(list(reports_path.iterdir())),
        "bytecode_cache_paths": len(bytecode_paths),
    }

    blockers: list[str] = []
    if counts["source_control_entries"] != 22:
        blockers.append("stage02_source_control_entries_not_22")
    if counts["downloader_definitions"] != 22:
        blockers.append("stage02_downloader_definitions_not_22")
    if counts["terminal_acquisition_statuses"] != 22:
        blockers.append("stage02_terminal_acquisition_statuses_not_22")
    if counts["checksum_mismatches"]:
        blockers.append("stage02_checksum_mismatch")
    if counts["source_payloads_verified"] < counts["dataset_tasks_accounted"]:
        blockers.append("stage02_source_payload_checksums_not_fully_verified")
    if counts["protocol_runtime_registry_mismatches"]:
        blockers.append("protocol_yaml_runtime_registry_mismatch")
    if counts["raw_dataset_payloads_in_artifact_release_tree"]:
        blockers.append("raw_dataset_payload_present_in_artifact_release_tree")
    if int(dataset_status_counts.get(CellStatus.BLOCKED_EXTERNAL.value, 0)) > 0:
        blockers.append("authorized_local_or_registered_downloader_sources_missing_for_stage02_raw_materialization")
    blockers.extend(partition_blockers)
    if partition_file_count != 531 or actual_partition_files != 531:
        blockers.append("stage02_row_level_partition_files_not_531")
    if {str(k): int(v) for k, v in partition_counts_by_name.items()} != {"evaluation": 177, "train": 177, "validation": 177}:
        blockers.append("stage02_partition_triplets_not_train_validation_evaluation_for_all_splits")
    if partition_sha_missing or partition_schema_missing or partition_empty_files:
        blockers.append("stage02_partition_manifest_incomplete_or_empty")
    if target_leakage_mismatches:
        blockers.append("target_positive_or_leakage_registry_mismatch")
    if split_nondeterminism:
        blockers.append("split_assignment_hash_nondeterminism")
    if not setup_reports_empty:
        blockers.append("setup_reports_not_empty")
    if bytecode_paths:
        blockers.append("bytecode_cache_present")
    if model_artifact_hits:
        blockers.append("model_prediction_or_fitting_artifact_present")
    if public_payload_hits:
        blockers.append("public_artifact_contains_large_dataset_card_payload")

    artifact_paths_for_manifest = [
        concrete["stage02_dataset_index"],
        concrete["stage02_split_index"],
        concrete["stage02_row_index_pointers"],
        concrete["stage02_partition_manifest"],
        concrete["stage02_preprocessing_metadata"],
        concrete["stage02_leakage_audit"],
        concrete["stage02_duplicate_overlap_audit"],
        concrete["stage02_source_license_checksums"],
        concrete["stage02_family_metadata"],
        *card_files,
    ]
    hashes = {
        "stage02_dataset_index_parquet": sha256_file(concrete["stage02_dataset_index"]),
        "stage02_split_index_parquet": sha256_file(concrete["stage02_split_index"]),
        "stage02_row_index_pointers_parquet": sha256_file(concrete["stage02_row_index_pointers"]),
        "stage02_partition_manifest_parquet": sha256_file(concrete["stage02_partition_manifest"]),
        "stage02_preprocessing_metadata_parquet": sha256_file(concrete["stage02_preprocessing_metadata"]),
        "stage02_duplicate_overlap_audit_parquet": sha256_file(concrete["stage02_duplicate_overlap_audit"]),
        "stage02_source_license_checksums_json": sha256_file(concrete["stage02_source_license_checksums"]),
        "stage02_artifact_manifest_sha256": file_manifest(root_path, artifact_paths_for_manifest)[
            "aggregate_sha256"
        ],
    }

    verification = {
        "run_id": RUN_ID,
        "stage": "02",
        "generated_at_utc": utc_now(),
        "stage02_status": "BLOCKED_EXTERNAL" if blockers else "PASS",
        "status_vocabulary": sorted(ALLOWED_STATUSES),
        "counts": counts,
        "hashes": hashes,
        "blockers": blockers,
        "source_root": str(source_path) if source_path is not None else None,
        "outputs": outputs,
        "dataset_cards_root": str(card_path.relative_to(root_path))
        if card_path.is_relative_to(root_path)
        else str(card_path),
        "checks": {
            "source_control_entries_22": counts["source_control_entries"] == 22,
            "downloader_definitions_22": counts["downloader_definitions"] == 22,
            "terminal_acquisition_statuses_22": counts["terminal_acquisition_statuses"] == 22,
            "checksum_mismatch_zero": counts["checksum_mismatches"] == 0,
            "source_payloads_verified": counts["source_payloads_verified"] >= counts["dataset_tasks_accounted"],
            "protocol_runtime_registry_mismatch_zero": counts["protocol_runtime_registry_mismatches"] == 0,
            "artifact_release_tree_raw_payload_zero": counts["raw_dataset_payloads_in_artifact_release_tree"] == 0,
            "task_entries_accounted": counts["dataset_tasks_accounted"] == counts["dataset_tasks_expected"],
            "split_cells_accounted": counts["split_cells_accounted"] == counts["split_cells_expected"],
            "row_level_partition_manifest_531": counts["partition_manifest_rows"] == counts["partition_files_expected"],
            "row_level_partition_files_531_present": counts["partition_files_present"] == counts["partition_files_expected"],
            "partition_triplets_complete": counts["partition_counts_by_name"] == {"evaluation": 177, "train": 177, "validation": 177},
            "partition_manifest_hashes_present": partition_sha_missing == 0 and partition_schema_missing == 0,
            "partition_files_nonempty": partition_empty_files == 0,
            "target_positive_leakage_mismatch_zero": target_leakage_mismatches == 0,
            "split_nondeterminism_zero": split_nondeterminism == 0,
            "train_only_preprocessing_metadata_present": counts["preprocessing_rows"] == counts["split_cells_expected"],
            "restricted_payload_public_release_violations_zero": not public_payload_hits,
            "setup_reports_empty": setup_reports_empty,
            "bytecode_cache_absent": not bytecode_paths,
            "model_fitting_prediction_artifacts_absent": not model_artifact_hits,
            "all_status_values_allowed": all(
                str(status) in ALLOWED_STATUSES
                for frame in (dataset_index, split_index, preprocessing, leakage, duplicate)
                if "status" in frame.columns
                for status in frame["status"].unique()
            ),
        },
        "diagnostics": {
            "bytecode_paths": bytecode_paths,
            "model_artifact_hits": model_artifact_hits,
            "public_payload_hits": public_payload_hits,
            "acquisition_verify": acquisition_verify,
        },
        "canonical_source_note": "Stage 02 uses the released protocol YAML and the Stage 00 execution matrix.",
        "no_model_fitting": True,
        "no_model_prediction": True,
        "official_dataset_download_allowed": True,
        "no_external_upload": True,
        "restricted_raw_payloads_copied_to_artifact": False,
    }
    atomic_write_json(concrete["stage02_verification"], verification)
    state_verification = {
        **verification,
        "hashes": {
            **verification["hashes"],
            "stage02_verification_json": sha256_file(concrete["stage02_verification"]),
        },
    }

    if state_path is not None:
        _update_run_state(Path(state_path), state_verification, outputs)

    return state_verification
