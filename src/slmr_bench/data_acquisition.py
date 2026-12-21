from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
import json
import os
import shutil
import sys
import time

import pandas as pd

from .hashing import sha256_file, sha256_json
from .io import atomic_write_json, atomic_write_text
from .registries import DatasetSpec, load_dataset_registry
from .status import CellStatus


CACHE_VERSION = "stage02-acquisition-v4-readable-status"
DEFAULT_CACHE_ROOT = Path("setup/run/cache/datasets")
OPENML_API = "https://www.openml.org/api/v1/json/data/{source_id}"
UCI_API = "https://archive.ics.uci.edu/api/dataset?id={source_id}"
UCI_STATIC = "https://archive.ics.uci.edu/static/public/{source_id}/{slug}.zip"
MENDELEY_ZIP_API = "https://data.mendeley.com/api/datasets-v2/datasets/{dataset}/zip?version={version}"
BOSCH_COMPETITION = "bosch-production-line-performance"
AUTOMATIC_FALLBACK_TASKS = frozenset(
    {"M04-T1", "M04-T2", "M04-T3", "M04-T4", "M04-T5", "M05-T1"}
)
TRANSIENT_HTTP_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
AUTOMATIC_DOWNLOAD_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = (1.0, 2.0)


def _source_contracts(protocol_root: str | Path) -> dict[str, dict[str, Any]]:
    """Load the public filename, byte-size, and SHA-256 contracts."""

    protocol = Path(protocol_root).resolve()
    path = protocol.parent / "configs" / "source_contracts.json"
    if not path.is_file():
        raise FileNotFoundError(f"Source contract registry not found: {path}")
    payload = _json_load(path)
    datasets = payload.get("datasets")
    if not isinstance(datasets, list):
        raise ValueError(f"Invalid source contract registry: {path}")
    contracts = {
        str(item["task_id"]): item
        for item in datasets
        if isinstance(item, dict) and item.get("task_id")
    }
    if len(contracts) != 22:
        raise ValueError(f"Expected 22 source contracts, found {len(contracts)}")
    return contracts


def _declared_files(contract: dict[str, Any]) -> list[dict[str, Any]]:
    files = contract.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError(f"Source contract has no declared files: {contract.get('task_id')}")
    return [dict(item) for item in files]


@dataclass(frozen=True)
class DownloaderDefinition:
    task_id: str
    source_repository: str
    source_id: str
    source_version: str | None
    official_url: str | None
    release_mode: str
    license: str
    downloader: str
    inferred_from_protocol_name: bool = False
    raw_payload_release_allowed: bool = False


# These are downloader/source-control definitions only. Dataset identity, target,
# class, exclusions, split hierarchy, and release mode are still read from the
# frozen Protocol YAML and execution matrix. Several frozen task entries omit
# source_repository/source_id, so the acquisition layer supplies official source
# locators without changing the Protocol contract.
SOURCE_LOCATORS: dict[str, dict[str, str]] = {
    "M01-T1": {"repo": "UCI", "id": "179", "slug": "secom", "downloader": "uci_static_zip"},
    "M03-T1": {"repo": "UCI", "id": "32", "slug": "cylinder+bands", "downloader": "uci_static_zip"},
    "M05-T1": {"repo": "Mendeley", "id": "rwh8kjzdch", "version": "2", "downloader": "mendeley_public_api"},
    "M06-T1": {"repo": "Kaggle", "id": BOSCH_COMPETITION, "downloader": "manual_provider_files"},
    "M07-T1": {"repo": "UCI", "id": "186", "slug": "wine+quality", "downloader": "uci_static_zip"},
    "M07-T2": {"repo": "UCI", "id": "186", "slug": "wine+quality", "downloader": "uci_static_zip"},
    "M08-T1": {"repo": "UCI", "id": "963", "slug": "ur3+cobotops", "downloader": "uci_static_zip"},
    "M08-T2": {"repo": "UCI", "id": "963", "slug": "ur3+cobotops", "downloader": "uci_static_zip"},
    "M09-T1": {"repo": "UCI", "id": "198", "slug": "steel+plates+faults", "downloader": "uci_static_zip"},
    "M10-T1": {"repo": "UCI", "id": "266", "slug": "seismic+bumps", "downloader": "uci_static_zip"},
    "A01-T1": {"repo": "UCI", "id": "161", "slug": "mammographic+mass", "downloader": "uci_static_zip"},
    "A02-T1": {"repo": "UCI", "id": "383", "slug": "cervical+cancer+risk+factors", "downloader": "uci_static_zip"},
    "A03-T1": {"repo": "UCI", "id": "45", "slug": "heart+disease", "downloader": "uci_static_zip"},
    "A04-T1": {"repo": "UCI", "id": "522", "slug": "south+german+credit", "downloader": "uci_static_zip"},
    "A05-T1": {"repo": "UCI", "id": "222", "slug": "bank+marketing", "downloader": "uci_static_zip"},
    "A06-T1": {"repo": "UCI", "id": "350", "slug": "default+of+credit+card+clients", "downloader": "uci_static_zip"},
}


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _json_load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return data


def _task_dir(cache_root: str | Path, task_id: str) -> Path:
    return Path(cache_root) / task_id


def _download_path(cache_root: str | Path, task_id: str, filename: str) -> Path:
    return _task_dir(cache_root, task_id) / "downloads" / filename


def _status_path(cache_root: str | Path, task_id: str) -> Path:
    return _task_dir(cache_root, task_id) / "acquisition_status.json"


def _source_manifest_path(cache_root: str | Path, task_id: str) -> Path:
    return _task_dir(cache_root, task_id) / "source_manifest.json"


def _prepared_manifest_path(cache_root: str | Path, task_id: str) -> Path:
    return _task_dir(cache_root, task_id) / "prepared_manifest.json"


def _retryable_network_error(exc: BaseException) -> bool:
    if isinstance(exc, HTTPError):
        return int(exc.code) in TRANSIENT_HTTP_STATUS
    return isinstance(exc, (URLError, TimeoutError, ConnectionError))


def _retry_notice(
    label: str,
    exc: BaseException,
    attempt: int,
    attempts: int,
) -> None:
    print(
        f"[datasets] [RETRY] {label}: automatic attempt {attempt}/{attempts} "
        f"failed ({type(exc).__name__}: {exc}); retrying.",
        file=sys.stderr,
        flush=True,
    )


def _http_download(
    url: str,
    dest: Path,
    *,
    timeout: int = 120,
    attempts: int = 1,
    label: str | None = None,
) -> tuple[int, str | None]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp")
    for attempt in range(1, attempts + 1):
        req = Request(
            url,
            headers={"User-Agent": "SLMR-Bench/1.7.0 data acquisition"},
        )
        try:
            with urlopen(req, timeout=timeout) as response:
                with tmp.open("wb") as handle:
                    shutil.copyfileobj(response, handle)
                os.replace(tmp, dest)
                return (
                    int(getattr(response, "status", 200)),
                    response.headers.get("Content-Type"),
                )
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            tmp.unlink(missing_ok=True)
            if attempt >= attempts or not _retryable_network_error(exc):
                raise
            _retry_notice(label or dest.name, exc, attempt, attempts)
            time.sleep(RETRY_BACKOFF_SECONDS[attempt - 1])
    raise RuntimeError(f"automatic download attempts exhausted: {url}")


def _read_json_url(
    url: str,
    *,
    timeout: int,
    attempts: int = 1,
    label: str,
) -> dict[str, Any]:
    for attempt in range(1, attempts + 1):
        req = Request(
            url,
            headers={"User-Agent": "SLMR-Bench/1.7.0 data acquisition"},
        )
        try:
            with urlopen(req, timeout=timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError(f"JSON response is not an object: {url}")
            return payload
        except (HTTPError, URLError, TimeoutError) as exc:
            if attempt >= attempts or not _retryable_network_error(exc):
                raise
            _retry_notice(label, exc, attempt, attempts)
            time.sleep(RETRY_BACKOFF_SECONDS[attempt - 1])
    raise RuntimeError(f"automatic metadata attempts exhausted: {url}")


def _fetch_openml_url(source_id: str) -> tuple[str, dict[str, Any]]:
    payload = _read_json_url(
        OPENML_API.format(source_id=quote(source_id)),
        timeout=60,
        attempts=AUTOMATIC_DOWNLOAD_ATTEMPTS,
        label=f"OpenML dataset {source_id} metadata",
    )
    desc = payload.get("data_set_description", {})
    url = desc.get("url")
    if not url:
        raise RuntimeError(f"OpenML data URL missing for {source_id}")
    return str(url), desc


def source_control_entries(protocol_root: str | Path) -> list[dict[str, Any]]:
    contracts = _source_contracts(protocol_root)
    entries: list[dict[str, Any]] = []
    for spec in load_dataset_registry(protocol_root):
        definition = downloader_definition_for(spec)
        contract = contracts[spec.task_id]
        entries.append(
            {
                "task_id": spec.task_id,
                "family_id": spec.family_id,
                "name": spec.name,
                "release_mode": spec.release_mode,
                "license": spec.license,
                "source_repository": definition.source_repository,
                "source_id": definition.source_id,
                "source_version": definition.source_version,
                "official_url": definition.official_url,
                "downloader": definition.downloader,
                "inferred_from_protocol_name": definition.inferred_from_protocol_name,
                "expected_fingerprint_sha256": spec.fingerprint,
                "declared_files": _declared_files(contract),
            }
        )
    return entries


def downloader_definition_for(spec: DatasetSpec) -> DownloaderDefinition:
    if spec.source_repository and spec.source_id:
        repo = spec.source_repository
        source_id = spec.source_id
        inferred = False
        if repo == "OpenML":
            official_url = OPENML_API.format(source_id=quote(source_id))
            downloader = "openml_api_file"
        elif repo == "UCI":
            official_url = UCI_API.format(source_id=quote(source_id))
            downloader = "uci_static_zip"
        else:
            official_url = None
            downloader = f"{repo.lower()}_registered"
    else:
        locator = SOURCE_LOCATORS.get(spec.task_id)
        if locator is None:
            repo = "protocol_source_missing"
            source_id = "protocol_source_missing"
            official_url = None
            downloader = "protocol_source_required"
            inferred = True
        else:
            repo = locator["repo"]
            source_id = locator["id"]
            downloader = locator["downloader"]
            inferred = True
            if repo == "UCI":
                official_url = UCI_API.format(source_id=quote(source_id))
            elif repo == "Mendeley":
                official_url = MENDELEY_ZIP_API.format(dataset=quote(source_id), version=quote(locator.get("version", "1")))
            elif repo == "Kaggle":
                official_url = f"kaggle://competitions/{source_id}"
            else:
                official_url = None
    version = SOURCE_LOCATORS.get(spec.task_id, {}).get("version")
    return DownloaderDefinition(
        task_id=spec.task_id,
        source_repository=repo,
        source_id=source_id,
        source_version=version,
        official_url=official_url,
        release_mode=spec.release_mode,
        license=spec.license,
        downloader=downloader,
        inferred_from_protocol_name=inferred,
        raw_payload_release_allowed=False,
    )


def _record_status(cache_root: Path, spec: DatasetSpec, definition: DownloaderDefinition, status: str, *,
                   downloaded_files: list[dict[str, Any]] | None = None, blocker: str | None = None,
                   row_count: int | None = None, column_count: int | None = None,
                   acquisition_origin: str | None = None) -> dict[str, Any]:
    payload = {
        "cache_version": CACHE_VERSION,
        "task_id": spec.task_id,
        "family_id": spec.family_id,
        "name": spec.name,
        "source_repository": definition.source_repository,
        "source_id": definition.source_id,
        "source_version": definition.source_version,
        "official_url": definition.official_url,
        "downloader": definition.downloader,
        "license": spec.license,
        "release_mode": spec.release_mode,
        "download_timestamp_utc": utc_now(),
        "materialization_status": status,
        "terminal_status": status,
        "downloaded_files": downloaded_files or [],
        "row_count": row_count,
        "column_count": column_count,
        "blocker": blocker,
        "acquisition_origin": acquisition_origin,
        "automatic_acquisition_policy": (
            "automatic_first_then_manual_fallback"
            if spec.task_id in AUTOMATIC_FALLBACK_TASKS
            else (
                "manual_only"
                if spec.task_id == "M06-T1"
                else "automatic_with_contract_fallback"
            )
        ),
        "automatic_attempt_limit": (
            AUTOMATIC_DOWNLOAD_ATTEMPTS
            if spec.task_id in AUTOMATIC_FALLBACK_TASKS
            else (0 if spec.task_id == "M06-T1" else 1)
        ),
        "external_upload": False,
        "telemetry": False,
    }
    atomic_write_json(_status_path(cache_root, spec.task_id), payload)
    if status == CellStatus.COMPLETE.value:
        atomic_write_json(_source_manifest_path(cache_root, spec.task_id), payload)
    return payload


def _downloaded_file_record(path: Path, source_url: str) -> dict[str, Any]:
    return {
        "filename": path.name,
        "path": str(path),
        "source_url": source_url,
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def _use_declared_local_cache(
    spec: DatasetSpec,
    definition: DownloaderDefinition,
    cache_root: Path,
    contract: dict[str, Any],
) -> dict[str, Any] | None:
    """Accept a manually placed provider payload only when its contract matches."""

    records: list[dict[str, Any]] = []
    for declared in _declared_files(contract):
        path = _download_path(cache_root, spec.task_id, str(declared["filename"]))
        if not path.is_file():
            return None
        if path.stat().st_size != int(declared["size_bytes"]):
            return None
        if sha256_file(path) != str(declared["sha256"]):
            return None
        records.append(_downloaded_file_record(path, str(declared["source_url"])))
    return _record_status(
        cache_root,
        spec,
        definition,
        CellStatus.COMPLETE.value,
        downloaded_files=records,
        row_count=spec.n,
        column_count=spec.p + 1,
        acquisition_origin="cached_verified",
    )


def source_payload_summary(manifest: dict[str, Any]) -> dict[str, Any]:
    downloaded_files = manifest.get("downloaded_files") or []
    records: list[dict[str, Any]] = []
    for item in downloaded_files:
        if not isinstance(item, dict):
            continue
        records.append(
            {
                "filename": item.get("filename"),
                "path": item.get("path"),
                "sha256": item.get("sha256"),
                "size_bytes": item.get("size_bytes"),
                "source_url": item.get("source_url"),
            }
        )
    if len(records) == 1:
        aggregate_sha256 = str(records[0].get("sha256")) if records[0].get("sha256") else None
    elif records:
        aggregate_sha256 = sha256_json(
            [
                {
                    "filename": record.get("filename"),
                    "sha256": record.get("sha256"),
                    "size_bytes": record.get("size_bytes"),
                }
                for record in records
            ]
        )
    else:
        aggregate_sha256 = None
    return {
        "source_payload_file_count": len(records),
        "source_payload_sha256": aggregate_sha256,
        "source_payload_files": records,
    }


def _source_checksum_records(cache_root: str | Path, specs: tuple[DatasetSpec, ...], statuses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    root = Path(cache_root)
    records: list[dict[str, Any]] = []
    status_by_task = {str(status.get("task_id")): status for status in statuses if status.get("task_id")}
    for spec in specs:
        status = status_by_task.get(spec.task_id) or _json_load(_status_path(root, spec.task_id))
        downloaded_files = status.get("downloaded_files") or []
        if not downloaded_files and str(status.get("terminal_status")) == CellStatus.COMPLETE.value:
            records.append(
                {
                    "task_id": spec.task_id,
                    "filename": None,
                    "path": None,
                    "recorded_sha256": None,
                    "actual_sha256": None,
                    "recorded_size_bytes": None,
                    "actual_size_bytes": None,
                    "file_exists": False,
                    "checksum_match": False,
                    "size_match": False,
                    "failure_reason": "complete_source_manifest_has_no_downloaded_files",
                }
            )
            continue
        for item in downloaded_files:
            if not isinstance(item, dict):
                records.append(
                    {
                        "task_id": spec.task_id,
                        "filename": None,
                        "path": None,
                        "recorded_sha256": None,
                        "actual_sha256": None,
                        "recorded_size_bytes": None,
                        "actual_size_bytes": None,
                        "file_exists": False,
                        "checksum_match": False,
                        "size_match": False,
                        "failure_reason": "downloaded_file_record_not_object",
                    }
                )
                continue
            path_value = item.get("path")
            path = Path(str(path_value)) if path_value else root / spec.task_id / "downloads" / str(item.get("filename"))
            exists = path.is_file()
            actual_sha256 = sha256_file(path) if exists else None
            actual_size = path.stat().st_size if exists else None
            recorded_sha256 = item.get("sha256")
            recorded_size = item.get("size_bytes")
            checksum_match = bool(recorded_sha256) and actual_sha256 == str(recorded_sha256)
            size_match = recorded_size is not None and actual_size == int(recorded_size) if exists and recorded_size is not None else False
            failure_reason = None
            if not exists:
                failure_reason = "downloaded_file_missing"
            elif not checksum_match:
                failure_reason = "downloaded_file_sha256_mismatch"
            elif not size_match:
                failure_reason = "downloaded_file_size_mismatch"
            records.append(
                {
                    "task_id": spec.task_id,
                    "filename": item.get("filename"),
                    "path": str(path),
                    "recorded_sha256": str(recorded_sha256) if recorded_sha256 is not None else None,
                    "actual_sha256": actual_sha256,
                    "recorded_size_bytes": int(recorded_size) if recorded_size is not None else None,
                    "actual_size_bytes": actual_size,
                    "file_exists": exists,
                    "checksum_match": checksum_match,
                    "size_match": size_match,
                    "failure_reason": failure_reason,
                }
            )
    return records


def _record_contract_checked_download(
    cache_root: Path,
    spec: DatasetSpec,
    definition: DownloaderDefinition,
    declared: dict[str, Any],
    path: Path,
    source_url: str,
    provider: str,
) -> dict[str, Any]:
    record = _downloaded_file_record(path, source_url)
    expected_size = int(declared["size_bytes"])
    expected_sha256 = str(declared["sha256"])
    if (
        record["size_bytes"] != expected_size
        or record["sha256"] != expected_sha256
    ):
        return _record_status(
            cache_root,
            spec,
            definition,
            CellStatus.BLOCKED_EXTERNAL.value,
            downloaded_files=[record],
            blocker=(
                f"{provider}_download_contract_mismatch:"
                f"expected_size={expected_size}:"
                f"actual_size={record['size_bytes']}:"
                f"expected_sha256={expected_sha256}:"
                f"actual_sha256={record['sha256']}"
            ),
        )
    return _record_status(
        cache_root,
        spec,
        definition,
        CellStatus.COMPLETE.value,
        downloaded_files=[record],
        row_count=spec.n,
        column_count=spec.p + 1,
        acquisition_origin="downloaded_verified",
    )


def _fetch_uci(
    spec: DatasetSpec,
    definition: DownloaderDefinition,
    cache_root: Path,
    contract: dict[str, Any],
) -> dict[str, Any]:
    declared = _declared_files(contract)[0]
    url = str(declared["source_url"])
    dest = _download_path(cache_root, spec.task_id, str(declared["filename"]))
    try:
        _http_download(url, dest)
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        return _record_status(cache_root, spec, definition, CellStatus.BLOCKED_EXTERNAL.value, blocker=f"uci_download_failed:{type(exc).__name__}:{exc}")
    return _record_status(
        cache_root,
        spec,
        definition,
        CellStatus.COMPLETE.value,
        downloaded_files=[_downloaded_file_record(dest, url)],
        row_count=spec.n,
        column_count=spec.p + 1,
        acquisition_origin="downloaded_verified",
    )


def _fetch_openml(
    spec: DatasetSpec,
    definition: DownloaderDefinition,
    cache_root: Path,
    contract: dict[str, Any],
) -> dict[str, Any]:
    declared = _declared_files(contract)[0]
    try:
        url = str(declared["source_url"])
        dest = _download_path(cache_root, spec.task_id, str(declared["filename"]))
        _http_download(
            url,
            dest,
            attempts=AUTOMATIC_DOWNLOAD_ATTEMPTS,
            label=f"{spec.task_id} OpenML payload",
        )
    except (HTTPError, URLError, TimeoutError, OSError, RuntimeError) as exc:
        return _record_status(cache_root, spec, definition, CellStatus.BLOCKED_EXTERNAL.value, blocker=f"openml_download_failed:{type(exc).__name__}:{exc}")
    return _record_contract_checked_download(
        cache_root,
        spec,
        definition,
        declared,
        dest,
        url,
        "openml",
    )


def _fetch_bosch(
    spec: DatasetSpec,
    definition: DownloaderDefinition,
    cache_root: Path,
    contract: dict[str, Any],
) -> dict[str, Any]:
    destination = _task_dir(cache_root, spec.task_id) / "downloads"
    destination.mkdir(parents=True, exist_ok=True)
    return _record_status(
        cache_root,
        spec,
        definition,
        CellStatus.BLOCKED_EXTERNAL.value,
        blocker=(
            "manual_input_required:Bosch M06-T1 is intentionally excluded "
            "from automatic acquisition; download the three contracted "
            f"archives from Kaggle and place them in {destination}"
        ),
    )


def _fetch_mendeley(
    spec: DatasetSpec,
    definition: DownloaderDefinition,
    cache_root: Path,
    contract: dict[str, Any],
) -> dict[str, Any]:
    if not definition.official_url:
        return _record_status(cache_root, spec, definition, CellStatus.BLOCKED_EXTERNAL.value, blocker="mendeley_official_url_missing")
    declared = _declared_files(contract)[0]
    zip_payload: dict[str, Any] = {}
    try:
        zip_payload = _read_json_url(
            definition.official_url,
            timeout=60,
            attempts=AUTOMATIC_DOWNLOAD_ATTEMPTS,
            label=f"{spec.task_id} Mendeley metadata",
        )
        url = str(zip_payload["url"])
        dest = _download_path(cache_root, spec.task_id, str(declared["filename"]))
        _http_download(
            url,
            dest,
            timeout=300,
            attempts=AUTOMATIC_DOWNLOAD_ATTEMPTS,
            label=f"{spec.task_id} Mendeley payload",
        )
    except (
        HTTPError,
        URLError,
        TimeoutError,
        OSError,
        KeyError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        expected_sha256 = str(zip_payload.get("sha256_hash") or "")
        expected_size = int(zip_payload.get("size") or 0)
        local = _mendeley_local_official_cache(cache_root, spec.task_id, expected_sha256, expected_size)
        if local is not None:
            return _record_status(
                cache_root,
                spec,
                definition,
                CellStatus.COMPLETE.value,
                downloaded_files=[_downloaded_file_record(local, definition.official_url)],
                row_count=spec.n,
                column_count=spec.p + 1,
                acquisition_origin="cached_verified",
            )
        return _record_status(cache_root, spec, definition, CellStatus.BLOCKED_EXTERNAL.value, blocker=f"mendeley_public_api_unreachable:{type(exc).__name__}:{exc}")
    return _record_contract_checked_download(
        cache_root,
        spec,
        definition,
        declared,
        dest,
        url,
        "mendeley",
    )


def _mendeley_local_official_cache(cache_root: Path, task_id: str, expected_sha256: str, expected_size: int) -> Path | None:
    if not expected_sha256:
        return None
    downloads = _task_dir(cache_root, task_id) / "downloads"
    for candidate in sorted(downloads.glob("*.zip")):
        if expected_size and candidate.stat().st_size != expected_size:
            continue
        if sha256_file(candidate) == expected_sha256:
            return candidate
    return None


def fetch_task(
    spec: DatasetSpec,
    cache_root: str | Path,
    contract: dict[str, Any],
) -> dict[str, Any]:
    cache = Path(cache_root)
    definition = downloader_definition_for(spec)
    cached = _use_declared_local_cache(spec, definition, cache, contract)
    if cached is not None:
        return cached
    if definition.downloader == "openml_api_file":
        return _fetch_openml(spec, definition, cache, contract)
    if definition.downloader == "uci_static_zip":
        return _fetch_uci(spec, definition, cache, contract)
    if definition.downloader == "manual_provider_files":
        return _fetch_bosch(spec, definition, cache, contract)
    if definition.downloader == "mendeley_public_api":
        return _fetch_mendeley(spec, definition, cache, contract)
    return _record_status(cache, spec, definition, CellStatus.BLOCKED_EXTERNAL.value, blocker="official_source_locator_missing_from_frozen_protocol_and_acquisition_registry")


def fetch_all(
    protocol_root: str | Path,
    cache_root: str | Path,
    *,
    progress: bool = False,
) -> dict[str, Any]:
    contracts = _source_contracts(protocol_root)
    specs = load_dataset_registry(protocol_root)
    results = []
    counts = {
        "PASS": 0,
        "INPUT_REQUIRED": 0,
        "FAIL": 0,
    }
    if progress:
        print(
            f"\n=== DATASETS ({len(specs)} contracted tasks) ===",
            file=sys.stderr,
            flush=True,
        )
    for index, spec in enumerate(specs, start=1):
        if progress:
            print(
                f"[datasets] [CHECK] "
                f"{index:02d}/{len(specs):02d} {spec.task_id} {spec.name}",
                file=sys.stderr,
                flush=True,
            )
        result = fetch_task(spec, cache_root, contracts[spec.task_id])
        results.append(result)
        if progress:
            terminal = str(
                result.get("terminal_status")
                or result.get("materialization_status")
                or "unknown"
            )
            if terminal == CellStatus.COMPLETE.value:
                origin = (
                    "DOWNLOADED"
                    if result.get("acquisition_origin")
                    == "downloaded_verified"
                    else "CACHED"
                )
                label = f"[PASS][{origin}]"
                counts["PASS"] += 1
            elif terminal in {
                CellStatus.BLOCKED_EXTERNAL.value,
                "not_present",
            }:
                label = "[INPUT REQUIRED]"
                counts["INPUT_REQUIRED"] += 1
            else:
                label = "[FAIL]"
                counts["FAIL"] += 1
            print(
                f"[datasets] {label:<22} "
                f"{index:02d}/{len(specs):02d} {spec.task_id} {spec.name}",
                file=sys.stderr,
                flush=True,
            )
    bosch = next(
        item for item in results if item.get("task_id") == "M06-T1"
    )
    summary = acquisition_summary(
        protocol_root,
        cache_root,
        results=results,
    )
    if progress:
        if bosch.get("terminal_status") != CellStatus.COMPLETE.value:
            notice = (
                "M06-T1 is excluded from automatic download. Confirm the "
                "three manual Kaggle archives under "
                f"{_task_dir(cache_root, 'M06-T1') / 'downloads'}; "
                "see docs/REPRODUCTION_GUIDE.md."
            )
            print(
                f"[datasets] [NOTICE] {notice}",
                file=sys.stderr,
                flush=True,
            )
        _print_automatic_fallbacks(summary["manual_fallbacks"])
        print(
            "[datasets] SUMMARY  "
            f"PASS={counts['PASS']}  "
            f"INPUT_REQUIRED={counts['INPUT_REQUIRED']}  "
            f"FAIL={counts['FAIL']}",
            file=sys.stderr,
            flush=True,
        )
    return summary


def prepare_all(protocol_root: str | Path, cache_root: str | Path) -> dict[str, Any]:
    prepared: list[dict[str, Any]] = []
    for spec in load_dataset_registry(protocol_root):
        status = _json_load(_status_path(cache_root, spec.task_id))
        if status.get("terminal_status") == CellStatus.COMPLETE.value:
            manifest = {
                **status,
                "prepared_at_utc": utc_now(),
                "prepared_status": CellStatus.COMPLETE.value,
                "raw_payload_copied_to_artifact": False,
                "schema_source": "frozen_protocol_yaml_plus_download_manifest",
            }
            atomic_write_json(_prepared_manifest_path(cache_root, spec.task_id), manifest)
            prepared.append(manifest)
        else:
            blocker = status.get("blocker") or "fetch_not_complete"
            manifest = {
                "task_id": spec.task_id,
                "prepared_at_utc": utc_now(),
                "prepared_status": CellStatus.BLOCKED_EXTERNAL.value,
                "blocker": blocker,
                "raw_payload_copied_to_artifact": False,
            }
            atomic_write_json(_prepared_manifest_path(cache_root, spec.task_id), manifest)
            prepared.append(manifest)
    return acquisition_summary(protocol_root, cache_root, prepared=prepared)


def verify_all(protocol_root: str | Path, cache_root: str | Path, artifact_root: str | Path | None = None) -> dict[str, Any]:
    specs = load_dataset_registry(protocol_root)
    contracts = _source_contracts(protocol_root)
    entries = source_control_entries(protocol_root)
    statuses = [_json_load(_status_path(cache_root, spec.task_id)) for spec in specs]
    prepared = [_json_load(_prepared_manifest_path(cache_root, spec.task_id)) for spec in specs]
    source_checksum_records = _source_checksum_records(cache_root, specs, statuses)
    for record in source_checksum_records:
        task_id = str(record.get("task_id"))
        filename = str(record.get("filename"))
        declared_by_name = {
            str(item["filename"]): item
            for item in _declared_files(contracts[task_id])
        }
        declared = declared_by_name.get(filename)
        record["declared_filename_match"] = declared is not None
        record["declared_sha256"] = declared.get("sha256") if declared else None
        record["declared_size_bytes"] = declared.get("size_bytes") if declared else None
        record["declared_sha256_match"] = bool(
            declared and record.get("actual_sha256") == declared.get("sha256")
        )
        record["declared_size_match"] = bool(
            declared and record.get("actual_size_bytes") == int(declared["size_bytes"])
        )
    checksum_mismatches = sum(
        1
        for record in source_checksum_records
        if not bool(record.get("checksum_match"))
        or not bool(record.get("size_match"))
        or not bool(record.get("declared_filename_match"))
        or not bool(record.get("declared_sha256_match"))
        or not bool(record.get("declared_size_match"))
    )
    source_payloads_verified = sum(
        1
        for record in source_checksum_records
        if bool(record.get("checksum_match"))
        and bool(record.get("size_match"))
        and bool(record.get("declared_filename_match"))
        and bool(record.get("declared_sha256_match"))
        and bool(record.get("declared_size_match"))
    )
    terminal = [str(item.get("terminal_status") or item.get("materialization_status") or CellStatus.BLOCKED_EXTERNAL.value) for item in statuses]
    prepared_statuses = [str(item.get("prepared_status") or CellStatus.BLOCKED_EXTERNAL.value) for item in prepared]
    raw_payload_artifact_hits: list[str] = []
    if artifact_root is not None:
        root = Path(artifact_root)
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".csv", ".zip", ".arff", ".data", ".xlsx"}:
                raw_payload_artifact_hits.append(str(path.relative_to(root)))
    runtime_by_task = {entry["task_id"]: entry for entry in entries}
    registry_mismatch = sum(1 for spec in specs if runtime_by_task[spec.task_id]["release_mode"] != spec.release_mode)
    result = {
        "status": "PASS"
        if (
            len(terminal) == len(specs)
            and all(value == CellStatus.COMPLETE.value for value in terminal)
            and len(prepared_statuses) == len(specs)
            and all(
                value == CellStatus.COMPLETE.value
                for value in prepared_statuses
            )
            and checksum_mismatches == 0
            and registry_mismatch == 0
            and not raw_payload_artifact_hits
        )
        else "FAIL",
        "cache_version": CACHE_VERSION,
        "generated_at_utc": utc_now(),
        "source_control_entries": len(entries),
        "downloader_definitions": len(entries),
        "terminal_acquisition_statuses": len(terminal),
        "terminal_status_counts": {value: terminal.count(value) for value in sorted(set(terminal))},
        "prepared_status_counts": {value: prepared_statuses.count(value) for value in sorted(set(prepared_statuses))},
        "checksum_mismatches": checksum_mismatches,
        "source_payloads_verified": source_payloads_verified,
        "source_checksum_records": source_checksum_records,
        "checksum_contract": "filename, byte-size, and SHA-256 are compared with the public source contract and recomputed from the cached payload",
        "protocol_fingerprint_contract": "frozen datasets.yaml fingerprint is preserved as protocol dataset identity metadata; it is not treated as a raw payload checksum unless separately specified",
        "protocol_runtime_registry_mismatches": registry_mismatch,
        "raw_dataset_payloads_in_artifact_release_tree": len(raw_payload_artifact_hits),
        "raw_payload_artifact_hits": raw_payload_artifact_hits,
        "source_control": entries,
        "statuses": statuses,
        "prepared": prepared,
    }
    atomic_write_json(Path(cache_root) / "stage02_acquisition_verify.json", result)
    return result


def _provider_portal(control: dict[str, Any]) -> str | None:
    task_id = str(control.get("task_id") or "")
    repository = str(control.get("source_repository") or "")
    source_id = str(control.get("source_id") or "")
    if task_id == "M06-T1":
        return (
            "https://www.kaggle.com/competitions/"
            "bosch-production-line-performance/data"
        )
    if repository == "OpenML" and source_id:
        return f"https://www.openml.org/d/{source_id}"
    if repository == "Mendeley" and source_id:
        version = str(control.get("source_version") or "1")
        return f"https://data.mendeley.com/datasets/{source_id}/{version}"
    return (
        str(control["official_url"])
        if control.get("official_url")
        else None
    )


def _manual_fallback_record(
    status: dict[str, Any],
    cache_root: str | Path,
) -> dict[str, Any]:
    contract = status["input_contract"]
    return {
        "task_id": status.get("task_id"),
        "task_name": status.get("name") or status.get("task_name"),
        "policy": status.get("automatic_acquisition_policy"),
        "automatic_attempt_limit": status.get("automatic_attempt_limit"),
        "reason": status.get("blocker"),
        "provider_portal": contract.get("provider_portal"),
        "files": contract.get("files") or [],
        "verify_command": (
            "slmr-bench inputs verify --data-root "
            f"{Path(cache_root)}"
        ),
        "rerun_instruction": (
            "Rerun the same validate-track or inputs fetch command; "
            "contract-matching cached files are reused."
        ),
    }


def _print_automatic_fallbacks(
    fallbacks: list[dict[str, Any]],
) -> None:
    for fallback in fallbacks:
        if fallback.get("task_id") not in AUTOMATIC_FALLBACK_TASKS:
            continue
        print(
            f"\n[datasets] [MANUAL FALLBACK] {fallback['task_id']} "
            f"{fallback.get('task_name') or ''}".rstrip(),
            file=sys.stderr,
            flush=True,
        )
        print(
            f"  Provider : {fallback['provider_portal']}",
            file=sys.stderr,
            flush=True,
        )
        for item in fallback["files"]:
            print(
                f"  File     : {item['filename']}",
                file=sys.stderr,
                flush=True,
            )
            print(
                f"  Place at : {item['place_at']}",
                file=sys.stderr,
                flush=True,
            )
            print(
                f"  Contract : {item['size_bytes']} bytes; "
                f"SHA-256={item['sha256']}",
                file=sys.stderr,
                flush=True,
            )
        print(
            f"  Verify   : {fallback['verify_command']}",
            file=sys.stderr,
            flush=True,
        )
        print(
            "  Next     : rerun the same command; completed downloads are "
            "reused. See docs/REPRODUCTION_GUIDE.md.",
            file=sys.stderr,
            flush=True,
        )


def acquisition_summary(protocol_root: str | Path, cache_root: str | Path, *, results: list[dict[str, Any]] | None = None,
                         prepared: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    specs = load_dataset_registry(protocol_root)
    contracts = _source_contracts(protocol_root)
    controls = {
        str(entry["task_id"]): entry
        for entry in source_control_entries(protocol_root)
    }
    if results is not None:
        statuses = [dict(item) for item in results]
    else:
        statuses = []
        for spec in specs:
            status = _json_load(_status_path(cache_root, spec.task_id))
            if not status:
                status = {
                    "task_id": spec.task_id,
                    "task_name": spec.name,
                    "terminal_status": "not_present",
                    "release_mode": spec.release_mode,
                    "download_directory": str(
                        _task_dir(cache_root, spec.task_id) / "downloads"
                    ),
                    "next_action": (
                        "run inputs fetch or place the contracted payload in "
                        "the download directory"
                    ),
                }
            statuses.append(status)
    enriched_statuses = []
    for status, spec in zip(statuses, specs, strict=True):
        control = controls[spec.task_id]
        contract_files = []
        for item in _declared_files(contracts[spec.task_id]):
            contract_files.append(
                {
                    "filename": item["filename"],
                    "source_url": item.get("source_url"),
                    "size_bytes": item["size_bytes"],
                    "sha256": item["sha256"],
                    "place_at": str(
                        _download_path(
                            cache_root,
                            spec.task_id,
                            str(item["filename"]),
                        )
                    ),
                }
            )
        terminal_status = str(
            status.get("terminal_status")
            or status.get("materialization_status")
            or "not_present"
        )
        action_required = terminal_status != CellStatus.COMPLETE.value
        is_bosch = (
            control.get("downloader")
            == "manual_provider_files"
        )
        automatic_fetch_available = control.get("downloader") in {
            "openml_api_file",
            "uci_static_zip",
            "mendeley_public_api",
        }
        automatic_failed = (
            action_required
            and automatic_fetch_available
            and bool(status.get("blocker"))
        )
        manual_required = action_required and (
            is_bosch or bool(status.get("blocker"))
        )
        provider_portal = _provider_portal(control)
        status["input_contract"] = {
            "official_url": control.get("official_url"),
            "provider_portal": provider_portal,
            "downloader": control.get("downloader"),
            "release_mode": control.get("release_mode"),
            "files": contract_files,
        }
        status["automatic_action"] = {
            "available": automatic_fetch_available,
            "attempted": automatic_failed,
            "required": (
                action_required
                and automatic_fetch_available
                and not automatic_failed
            ),
            "attempt_limit": (
                AUTOMATIC_DOWNLOAD_ATTEMPTS
                if spec.task_id in AUTOMATIC_FALLBACK_TASKS
                else (1 if automatic_fetch_available else 0)
            ),
            "command": (
                "slmr-bench inputs fetch --data-root "
                f"{Path(cache_root)}"
                if (
                    action_required
                    and automatic_fetch_available
                    and not automatic_failed
                )
                else None
            ),
        }
        status["manual_action"] = {
            "required": manual_required,
            "reason": status.get("blocker") if manual_required else None,
            "steps": (
                [
                    (
                        "Open the listed provider page and accept any provider "
                        "terms or authentication requirements."
                    ),
                    *(
                        [
                            (
                                "Automatic acquisition was attempted first. "
                                "Use this manual path only because it did not "
                                "complete."
                            )
                        ]
                        if spec.task_id in AUTOMATIC_FALLBACK_TASKS
                        else []
                    ),
                    *(
                        [
                            (
                                "For Bosch, accept the Kaggle competition "
                                "rules and download the three listed archives "
                                "manually. Automatic Kaggle download is "
                                "intentionally disabled."
                            )
                        ]
                        if is_bosch
                        else []
                    ),
                    (
                        "Download each exact filename and place it at its "
                        "place_at path."
                    ),
                    (
                        "Run `slmr-bench inputs verify --data-root "
                        f"{Path(cache_root)}`; size and SHA-256 must match."
                    ),
                ]
                if manual_required
                else []
            ),
        }
        enriched_statuses.append(status)
    statuses = enriched_statuses
    terminal = [
        str(
            item.get("terminal_status")
            or item.get("materialization_status")
            or CellStatus.BLOCKED_EXTERNAL.value
        )
        for item in statuses
    ]
    manual_fallbacks = [
        _manual_fallback_record(item, cache_root)
        for item in statuses
        if item.get("manual_action", {}).get("required")
    ]
    return {
        "status": "PASS"
        if (
            len(terminal) == len(specs)
            and all(value == CellStatus.COMPLETE.value for value in terminal)
        )
        else "FAIL",
        "cache_version": CACHE_VERSION,
        "generated_at_utc": utc_now(),
        "task_count": len(specs),
        "cache_root": str(cache_root),
        "source_control_entries": len(source_control_entries(protocol_root)),
        "downloader_definitions": len(source_control_entries(protocol_root)),
        "terminal_status_counts": {value: terminal.count(value) for value in sorted(set(terminal))},
        "statuses": statuses,
        "manual_fallbacks": manual_fallbacks,
        "prepared_count": len(prepared or []),
    }


def status_all(protocol_root: str | Path, cache_root: str | Path) -> dict[str, Any]:
    return {
        **acquisition_summary(protocol_root, cache_root),
        "read_only": True,
        "verification_command": (
            "slmr-bench inputs verify --data-root "
            f"{Path(cache_root)}"
        ),
    }
