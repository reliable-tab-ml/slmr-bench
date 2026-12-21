from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from .catalog import DatasetSpec
from .hashing import sha256_file


def acquire_archive(spec: DatasetSpec, raw_root: Path, timeout: int = 180) -> tuple[Path, dict[str, Any]]:
    task_root = raw_root / spec.task_id
    downloads_root = task_root / "downloads"
    downloads_root.mkdir(parents=True, exist_ok=True)
    archive_path = downloads_root / spec.archive_filename

    cache_reused = archive_path.exists()
    if not cache_reused:
        temporary = archive_path.with_suffix(archive_path.suffix + ".part")
        request = urllib.request.Request(
            spec.source_url,
            headers={"User-Agent": "SLMR-Bench/1.0"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                with temporary.open("wb") as output:
                    shutil.copyfileobj(response, output)
            temporary.replace(archive_path)
        finally:
            temporary.unlink(missing_ok=True)

    with zipfile.ZipFile(archive_path) as archive:
        members = sorted(archive.namelist())
        missing = sorted(set(spec.required_archive_members) - set(members))
        if missing:
            raise ValueError(f"{spec.task_id} archive is missing members: {missing}")
        bad_members = archive.testzip()
        if bad_members is not None:
            raise ValueError(f"{spec.task_id} archive CRC failure: {bad_members}")

    actual_size = archive_path.stat().st_size
    actual_sha256 = sha256_file(archive_path)
    if actual_size != spec.expected_archive_size_bytes:
        raise ValueError(
            f"{spec.task_id} archive size mismatch: {actual_size} != {spec.expected_archive_size_bytes}"
        )
    if actual_sha256 != spec.expected_archive_sha256:
        raise ValueError(
            f"{spec.task_id} archive SHA-256 mismatch: {actual_sha256} != {spec.expected_archive_sha256}"
        )

    manifest = {
        "task_id": spec.task_id,
        "provider": spec.provider,
        "provider_dataset_id": spec.provider_dataset_id,
        "source_url": spec.source_url,
        "license_expression": spec.license_expression,
        "license_url": spec.license_url,
        "archive_filename": archive_path.name,
        "archive_size_bytes": actual_size,
        "archive_sha256": actual_sha256,
        "archive_size_matches_pin": True,
        "archive_sha256_matches_pin": True,
        "archive_members": members,
        "cache_reused": cache_reused,
    }
    return archive_path, manifest
