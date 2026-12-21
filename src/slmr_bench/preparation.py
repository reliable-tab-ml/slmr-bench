from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .catalog import DatasetSpec
from .hashing import sha256_json

PARTITIONS = ("train", "validation", "evaluation")

CYLINDER_BANDS_COLUMNS = [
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


def _read_member(archive_path: Path, member: str) -> bytes:
    with zipfile.ZipFile(archive_path) as archive:
        return archive.read(member)


def _parse_secom(spec: DatasetSpec, archive_path: Path) -> pd.DataFrame:
    data = pd.read_csv(io.BytesIO(_read_member(archive_path, "secom.data")), sep=r"\s+", header=None)
    data.columns = [f"sensor_{index:03d}" for index in range(data.shape[1])]
    labels = pd.read_csv(
        io.BytesIO(_read_member(archive_path, "secom_labels.data")),
        sep=r"\s+",
        header=None,
        names=[spec.target, "Time"],
    )
    parsed_time = pd.to_datetime(labels["Time"], dayfirst=True, errors="coerce")
    return pd.concat(
        [data, labels, parsed_time.rename("parsed Time")],
        axis=1,
    )


def _parse_cervical(spec: DatasetSpec, archive_path: Path) -> pd.DataFrame:
    return pd.read_csv(
        io.BytesIO(_read_member(archive_path, spec.archive_member)),
        na_values=["?"],
    )


def _parse_cylinder_bands(spec: DatasetSpec, archive_path: Path) -> pd.DataFrame:
    text = _read_member(archive_path, spec.archive_member).decode("latin1")
    raw_rows = list(csv.reader(text.splitlines()))
    fixed_rows: list[list[str]] = []
    index = 0
    while index < len(raw_rows):
        row = raw_rows[index]
        if not row:
            index += 1
            continue
        if len(row) == len(CYLINDER_BANDS_COLUMNS):
            fixed_rows.append(row)
            index += 1
            continue
        if (
            index + 1 < len(raw_rows)
            and row[-1:] == [""]
            and len(row[:-1]) + len(raw_rows[index + 1]) == len(CYLINDER_BANDS_COLUMNS)
        ):
            fixed_rows.append(row[:-1] + raw_rows[index + 1])
            index += 2
            continue
        raise ValueError(f"{spec.task_id} malformed source row {index + 1}: {len(row)} fields")
    return pd.DataFrame(fixed_rows, columns=CYLINDER_BANDS_COLUMNS).replace({"?": pd.NA})


def _coerce_missing_and_numeric(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the immutable Stage02 frame-finalization coercion contract."""
    result = frame.replace({"?": pd.NA, "na": pd.NA, "NA": pd.NA})
    for column in result.columns:
        if column == "row_id":
            continue
        try:
            result[column] = pd.to_numeric(result[column])
        except (TypeError, ValueError):
            pass
    return result


def parse_dataset(spec: DatasetSpec, archive_path: Path) -> pd.DataFrame:
    parsers = {
        "secom": _parse_secom,
        "cervical_cancer": _parse_cervical,
        "cylinder_bands": _parse_cylinder_bands,
    }
    if spec.parser not in parsers:
        raise ValueError(f"No parser registered for {spec.parser}")
    frame = parsers[spec.parser](spec, archive_path).copy()
    frame.insert(0, "row_id", [f"{spec.task_id}::row_{index:07d}" for index in range(len(frame))])
    return _coerce_missing_and_numeric(frame)


def positive_mask(frame: pd.DataFrame, spec: DatasetSpec) -> pd.Series:
    tokens = {value.strip().lower() for value in spec.positive_values}
    return frame[spec.target].map(lambda value: str(value).strip().lower() in tokens)


def feature_columns(frame: pd.DataFrame, spec: DatasetSpec) -> list[str]:
    excluded = {"row_id", spec.target, *spec.excluded_columns}
    return [str(column) for column in frame.columns if column not in excluded]


def _stable_shuffle(values: np.ndarray, seed: int, salt: str) -> np.ndarray:
    # Hash the split salt as canonical JSON, including its string delimiters.
    salt_seed = int(sha256_json(salt)[:8], 16)
    rng = np.random.default_rng(seed ^ salt_seed)
    result = values.copy()
    rng.shuffle(result)
    return result


def _stratified_assignments(frame: pd.DataFrame, spec: DatasetSpec, seed: int, split_index: int) -> dict[str, np.ndarray]:
    labels = positive_mask(frame, spec).astype(int).to_numpy()
    fractions = spec.split["fractions"]
    output: dict[str, list[int]] = {name: [] for name in PARTITIONS}
    for label in (0, 1):
        values = np.flatnonzero(labels == label).astype(np.int64)
        values = _stable_shuffle(values, seed, f"{spec.task_id}|{split_index}|{label}")
        n_train = int(round(len(values) * float(fractions["train"])))
        n_validation = int(round(len(values) * float(fractions["validation"])))
        output["train"].extend(values[:n_train].tolist())
        output["validation"].extend(values[n_train : n_train + n_validation].tolist())
        output["evaluation"].extend(values[n_train + n_validation :].tolist())
    return {name: np.asarray(sorted(indices), dtype=np.int64) for name, indices in output.items()}


def _group_assignments(frame: pd.DataFrame, spec: DatasetSpec, seed: int) -> dict[str, np.ndarray]:
    group_column = str(spec.split["group_column"])
    groups = frame[group_column].astype(str)
    unique_groups = groups.drop_duplicates().to_numpy()
    shuffled = _stable_shuffle(unique_groups, seed, spec.task_id)
    fractions = spec.split["fractions"]
    n_train = int(round(len(shuffled) * float(fractions["train"])))
    n_validation = int(round(len(shuffled) * float(fractions["validation"])))
    partition_groups = {
        "train": set(shuffled[:n_train]),
        "validation": set(shuffled[n_train : n_train + n_validation]),
        "evaluation": set(shuffled[n_train + n_validation :]),
    }
    return {
        name: frame.index[groups.isin(partition_groups[name])].to_numpy(dtype=np.int64)
        for name in PARTITIONS
    }


def _chronological_assignments(frame: pd.DataFrame, spec: DatasetSpec) -> dict[str, np.ndarray]:
    order_column = str(spec.split["order_column"])
    if frame[order_column].isna().any():
        raise ValueError(f"{spec.task_id} contains unparseable chronological values")
    ordered = frame.sort_values([order_column, "row_id"], kind="mergesort").index.to_numpy()
    fractions = spec.split["fractions"]
    n_train = int(round(len(ordered) * float(fractions["train"])))
    n_validation = int(round(len(ordered) * float(fractions["validation"])))
    return {
        "train": np.sort(ordered[:n_train]),
        "validation": np.sort(ordered[n_train : n_train + n_validation]),
        "evaluation": np.sort(ordered[n_train + n_validation :]),
    }


def split_assignments(frame: pd.DataFrame, spec: DatasetSpec, seed: int, split_index: int) -> dict[str, np.ndarray]:
    method = str(spec.split["method"])
    if method == "repeated_stratified":
        return _stratified_assignments(frame, spec, seed, split_index)
    if method == "repeated_stratified_group":
        return _group_assignments(frame, spec, seed)
    if method == "chronological":
        return _chronological_assignments(frame, spec)
    raise ValueError(f"Unsupported split method: {method}")


def verify_dataset_contract(frame: pd.DataFrame, spec: DatasetSpec) -> dict[str, Any]:
    positives = int(positive_mask(frame, spec).sum())
    features = feature_columns(frame, spec)
    observed = {
        "rows": int(len(frame)),
        "features": int(len(features)),
        "positive": positives,
        "negative": int(len(frame) - positives),
    }
    checks = {key: observed[key] == spec.expected[key] for key in spec.expected}
    checks["target_present"] = spec.target in frame.columns
    checks["row_id_unique"] = bool(frame["row_id"].is_unique)
    checks["excluded_columns_not_features"] = not bool(set(spec.excluded_columns) & set(features))
    checks["feature_names_unique"] = len(features) == len(set(features))
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "expected": spec.expected,
        "observed": observed,
        "checks": checks,
        "feature_schema_sha256": sha256_json(features),
        "row_identity_sha256": sha256_json(frame["row_id"].tolist()),
    }


def verify_and_materialize_splits(
    frame: pd.DataFrame,
    spec: DatasetSpec,
    prepared_root: Path,
    seeds: list[int],
) -> dict[str, Any]:
    task_root = prepared_root / spec.task_id
    task_root.mkdir(parents=True, exist_ok=True)
    split_results: list[dict[str, Any]] = []
    for split_index in range(int(spec.split["repeats"])):
        seed = seeds[split_index]
        assignments = split_assignments(frame, spec, seed, split_index)
        seen: set[int] = set()
        partition_records: dict[str, Any] = {}
        group_sets: dict[str, set[str]] = {}
        for partition in PARTITIONS:
            indices = assignments[partition]
            overlap = seen.intersection(int(value) for value in indices)
            seen.update(int(value) for value in indices)
            subset = frame.loc[indices].copy()
            subset["partition"] = partition
            output_path = task_root / f"split_{split_index:02d}_{partition}.csv.gz"
            subset.to_csv(output_path, index=False, compression="gzip")
            partition_records[partition] = {
                "rows": int(len(subset)),
                "positive": int(positive_mask(subset, spec).sum()),
                "assignment_sha256": sha256_json(subset["row_id"].tolist()),
                "overlap_with_prior_partitions": len(overlap),
                "output": output_path.relative_to(prepared_root.parent).as_posix(),
            }
            if spec.split["method"] == "repeated_stratified_group":
                group_column = str(spec.split["group_column"])
                group_sets[partition] = set(subset[group_column].astype(str))

        checks: dict[str, bool] = {
            "all_rows_assigned_once": len(seen) == len(frame),
            "partition_overlap_zero": all(
                record["overlap_with_prior_partitions"] == 0 for record in partition_records.values()
            ),
            "all_partitions_nonempty": all(record["rows"] > 0 for record in partition_records.values()),
        }
        if group_sets:
            checks["group_overlap_zero"] = not bool(
                (group_sets["train"] & group_sets["validation"])
                | (group_sets["train"] & group_sets["evaluation"])
                | (group_sets["validation"] & group_sets["evaluation"])
            )
        if spec.split["method"] == "chronological":
            order_column = str(spec.split["order_column"])
            train_max = frame.loc[assignments["train"], order_column].max()
            validation_min = frame.loc[assignments["validation"], order_column].min()
            validation_max = frame.loc[assignments["validation"], order_column].max()
            evaluation_min = frame.loc[assignments["evaluation"], order_column].min()
            checks["chronological_boundaries_ordered"] = bool(
                train_max <= validation_min <= validation_max <= evaluation_min
            )
        split_results.append(
            {
                "split_index": split_index,
                "seed": seed,
                "status": "PASS" if all(checks.values()) else "FAIL",
                "checks": checks,
                "partitions": partition_records,
            }
        )
    return {
        "status": "PASS" if all(item["status"] == "PASS" for item in split_results) else "FAIL",
        "method": spec.split["method"],
        "repeats": len(split_results),
        "splits": split_results,
    }
