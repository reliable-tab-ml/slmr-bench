from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DatasetSpec:
    task_id: str
    family_id: str
    name: str
    provider: str
    provider_dataset_id: str
    source_url: str
    archive_filename: str
    expected_archive_sha256: str
    expected_archive_size_bytes: int
    license_expression: str
    license_url: str
    archive_member: str
    required_archive_members: tuple[str, ...]
    parser: str
    target: str
    positive_values: tuple[str, ...]
    expected: dict[str, int]
    excluded_columns: tuple[str, ...]
    split: dict[str, Any]


def load_dataset_catalog(path: Path) -> dict[str, DatasetSpec]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "1.0":
        raise ValueError(f"Unsupported dataset catalog schema: {payload.get('schema_version')!r}")

    catalog: dict[str, DatasetSpec] = {}
    for item in payload.get("datasets", []):
        task_id = str(item["task_id"])
        if task_id in catalog:
            raise ValueError(f"Duplicate task_id: {task_id}")
        required = tuple(item.get("required_archive_members", [item["archive_member"]]))
        catalog[task_id] = DatasetSpec(
            task_id=task_id,
            family_id=str(item["family_id"]),
            name=str(item["name"]),
            provider=str(item["provider"]),
            provider_dataset_id=str(item["provider_dataset_id"]),
            source_url=str(item["source_url"]),
            archive_filename=str(item["archive_filename"]),
            expected_archive_sha256=str(item["expected_archive_sha256"]),
            expected_archive_size_bytes=int(item["expected_archive_size_bytes"]),
            license_expression=str(item["license_expression"]),
            license_url=str(item["license_url"]),
            archive_member=str(item["archive_member"]),
            required_archive_members=required,
            parser=str(item["parser"]),
            target=str(item["target"]),
            positive_values=tuple(str(v) for v in item["positive_values"]),
            expected={str(k): int(v) for k, v in item["expected"].items()},
            excluded_columns=tuple(str(v) for v in item["excluded_columns"]),
            split=dict(item["split"]),
        )
    return catalog


def load_profile(path: Path, profile_name: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "1.0":
        raise ValueError(f"Unsupported profile schema: {payload.get('schema_version')!r}")
    profiles = payload.get("profiles", {})
    if profile_name not in profiles:
        raise ValueError(f"Unknown profile: {profile_name}")
    profile = dict(profiles[profile_name])
    if profile.get("status") == "planned":
        raise ValueError(f"Profile is planned but not implemented: {profile_name}")
    return profile
