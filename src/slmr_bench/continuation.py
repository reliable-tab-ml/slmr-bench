"""Integrity-locked continuation of a Full run from stage 9.

Continuation is permitted only after every reused Full-stage output has been
verified from its manifest and SHA-256 identity.  Scientific configuration and
the submitted-paper reference contract must also be identical between the
parent and continuation packages.  The continuation never treats a package
version string as evidence of scientific equivalence.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import sys
import tomllib

import pandas as pd

from .hashing import sha256_file, sha256_json
from .io import atomic_write_json


CONTINUATION_VERSION = "1.7.0"
SUPPORTED_RESUME_STAGES = (9,)
FULL_STAGE_NAMES = (
    "preflight",
    "data_fetch",
    "data_prepare",
    "data_verify",
    "partitions",
    "models_and_predictions",
    "policies_propensities_and_masks",
    "metrics_and_decisions",
    "corrections",
    "intervals_and_stability",
    "sensitivity_analysis",
    "family_aggregation",
    "publication_tables",
    "submitted_paper_reproduction",
)
UPSTREAM_VERIFICATION_FILES = (
    "stage00_preflight.json",
    "stage02_data_materialization.json",
    "stage03_model_predictions.json",
    "stage04_policy_masks.json",
    "stage05_core_metrics.json",
)
UPSTREAM_MANIFEST_FILES = (
    "execution_matrix.parquet",
    "stage02_dataset_index.parquet",
    "stage02_partition_manifest.parquet",
    "stage02_split_index.parquet",
    "stage03_model_run_index.parquet",
    "stage04_mask_bundle_manifest.parquet",
    "stage04_mask_index.parquet",
    "stage04_propensity_bundle_manifest.parquet",
    "stage05_decision_manifest.parquet",
    "stage05_metric_manifest.parquet",
)
# Reused-stage manifests that are verified when present.
OPTIONAL_UPSTREAM_MANIFEST_FILES = (
    "stage05_generator_sensitivity_decision_manifest.parquet",
    "stage05_generator_sensitivity_metric_manifest.parquet",
)
SCIENTIFIC_CONTRACT_ROOTS = (
    "protocol",
    "reference",
    "configs",
    "dataset_cards",
    "model_cards",
    "extensions",
)


class ContinuationIntegrityError(RuntimeError):
    """Raised when a prior run is not safe to reuse."""


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ContinuationIntegrityError(f"required file is missing: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContinuationIntegrityError(
            f"invalid JSON file: {path}: {exc}"
        ) from exc
    if not isinstance(value, dict):
        raise ContinuationIntegrityError(
            f"JSON root is not an object: {path}"
        )
    return value


def _report_status(report: dict[str, Any]) -> str:
    for key in (
        "status",
        "stage02_status",
        "stage03_status",
        "stage04_status",
        "stage05_status",
    ):
        if key in report:
            return str(report[key])
    return "UNKNOWN"


def _package_version(package_root: Path) -> str:
    path = package_root / "pyproject.toml"
    if not path.is_file():
        raise ContinuationIntegrityError(
            f"package metadata is missing: {path}"
        )
    try:
        payload = tomllib.loads(path.read_text(encoding="utf-8"))
        return str(payload["project"]["version"])
    except (OSError, KeyError, tomllib.TOMLDecodeError) as exc:
        raise ContinuationIntegrityError(
            f"cannot read package version from {path}: {exc}"
        ) from exc


def _verify_release_manifest(package_root: Path) -> dict[str, Any]:
    manifest = package_root / "MANIFEST.sha256"
    if not manifest.is_file():
        raise ContinuationIntegrityError(
            f"package MANIFEST.sha256 is missing: {manifest}"
        )
    checked = 0
    for line_number, line in enumerate(
        manifest.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            expected, relative = line.split("  ", 1)
        except ValueError as exc:
            raise ContinuationIntegrityError(
                f"invalid manifest line {line_number}: {manifest}"
            ) from exc
        path = package_root / relative
        actual = sha256_file(path) if path.is_file() else None
        if len(expected) != 64 or actual != expected.lower():
            raise ContinuationIntegrityError(
                f"package manifest mismatch: {relative}"
            )
        checked += 1
    if checked == 0:
        raise ContinuationIntegrityError(
            f"package manifest is empty: {manifest}"
        )
    return {
        "path": str(manifest),
        "files_verified": checked,
        "sha256": sha256_file(manifest),
    }


def _tree_inventory(package_root: Path) -> dict[str, str]:
    inventory: dict[str, str] = {}
    for root_name in SCIENTIFIC_CONTRACT_ROOTS:
        root = package_root / root_name
        if not root.is_dir():
            raise ContinuationIntegrityError(
                f"scientific contract root is missing: {root}"
            )
        for path in sorted(item for item in root.rglob("*") if item.is_file()):
            relative = str(path.relative_to(package_root)).replace("\\", "/")
            inventory[relative] = sha256_file(path)
    return inventory


def _verify_scientific_contract_unchanged(
    parent_package: Path,
    current_package: Path,
) -> dict[str, Any]:
    parent = _tree_inventory(parent_package)
    current = _tree_inventory(current_package)
    if parent != current:
        missing = sorted(set(parent) - set(current))
        extra = sorted(set(current) - set(parent))
        changed = sorted(
            key for key in set(parent).intersection(current)
            if parent[key] != current[key]
        )
        raise ContinuationIntegrityError(
            "scientific contract changed: "
            f"missing={missing[:3]}, extra={extra[:3]}, changed={changed[:3]}"
        )
    return {
        "files": len(current),
        "inventory_sha256": sha256_json(current),
    }


def _resolve_output(root: Path, value: Any) -> Path | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    path = Path(text)
    return path if path.is_absolute() else root / path


def _upstream_manifest_files(manifest_root: Path) -> tuple[str, ...]:
    """Return the reused-stage manifests of a parent run, optional ones if present."""

    return UPSTREAM_MANIFEST_FILES + tuple(
        name
        for name in OPTIONAL_UPSTREAM_MANIFEST_FILES
        if (manifest_root / name).is_file()
    )


def _path_hash_pairs(frame: pd.DataFrame) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for path_column in frame.columns:
        if path_column == "path":
            hash_column = "sha256"
        elif path_column.endswith("_path"):
            hash_column = path_column[:-5] + "_sha256"
        else:
            continue
        if hash_column not in frame.columns:
            continue
        for path_value, hash_value in zip(
            frame[path_column], frame[hash_column], strict=True
        ):
            if pd.isna(path_value) or pd.isna(hash_value):
                continue
            path_text = str(path_value).strip()
            hash_text = str(hash_value).strip().lower()
            if path_text and len(hash_text) == 64:
                pairs.append((path_text, hash_text))
    return pairs


def _verify_declared_file(
    execution_root: Path,
    relative_or_absolute: str,
    expected_sha256: str,
) -> dict[str, Any]:
    path = _resolve_output(execution_root, relative_or_absolute)
    if path is None or not path.is_file():
        raise ContinuationIntegrityError(
            f"declared file is missing: {relative_or_absolute}"
        )
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ContinuationIntegrityError(
            "declared file hash mismatch: "
            f"{relative_or_absolute}: expected={expected_sha256}:actual={actual}"
        )
    return {
        "path": relative_or_absolute,
        "bytes": path.stat().st_size,
        "sha256": actual,
    }


def _validate_parent_pipeline_report(
    report: dict[str, Any],
    resume_from_stage: int,
) -> list[dict[str, Any]]:
    if report.get("profile") != "full" or report.get("dry_run"):
        raise ContinuationIntegrityError(
            "continuation requires a non-dry-run Full report"
        )
    stages = list(report.get("stages") or [])
    reused_count = resume_from_stage - 1
    if len(stages) < reused_count:
        raise ContinuationIntegrityError(
            f"parent report contains fewer than {reused_count} reusable stages"
        )
    upstream = stages[:reused_count]
    expected = FULL_STAGE_NAMES[:reused_count]
    if tuple(str(row.get("name")) for row in upstream) != expected:
        raise ContinuationIntegrityError(
            "parent reusable stages do not match the Full stage contract"
        )
    if any(str(row.get("status")) != "PASS" for row in upstream):
        raise ContinuationIntegrityError(
            "every reused parent stage must have PASS status"
        )
    return upstream


def _eligible_parent_track(track: dict[str, Any]) -> bool:
    steps = list(track.get("steps") or [])
    return bool(
        track.get("track") == "full"
        and track.get("status") == "FAIL"
        and steps
        and str(steps[0].get("name")) == "full"
    )


def _snapshot_root(execution_root: Path) -> Path:
    return (
        execution_root
        / "setup"
        / "run"
        / "continuation"
        / f"v{CONTINUATION_VERSION}"
        / "preflight-parent"
    )


def _select_parent_evidence_paths(
    execution_root: Path,
    resume_from_stage: int,
) -> tuple[Path, Path]:
    snapshot = _snapshot_root(execution_root)
    candidates = (
        (
            execution_root / "verification_report.json",
            execution_root.parent / "track_report.json",
        ),
        (
            snapshot / "parent_verification_report.json",
            snapshot / "parent_track_report.json",
        ),
    )
    failures: list[str] = []
    for report_path, track_path in candidates:
        if not report_path.is_file() or not track_path.is_file():
            continue
        try:
            _validate_parent_pipeline_report(
                _read_json(report_path), resume_from_stage
            )
            if not _eligible_parent_track(_read_json(track_path)):
                raise ContinuationIntegrityError(
                    "track report is not an eligible failed Full execution"
                )
            return report_path, track_path
        except ContinuationIntegrityError as exc:
            failures.append(f"{report_path}: {exc}")
    detail = "; ".join(failures) if failures else "no evidence files found"
    raise ContinuationIntegrityError(
        "eligible Full parent evidence is unavailable: " + detail
    )


def preserve_continuation_parent_evidence(
    execution_root: str | Path,
    resume_from_stage: int = 9,
) -> dict[str, Any]:
    """Preserve parent reports before continuation replaces live reports."""

    root = Path(execution_root).resolve()
    report_path, track_path = _select_parent_evidence_paths(
        root, resume_from_stage
    )
    snapshot = _snapshot_root(root)
    snapshot.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for name, source in (
        ("parent_verification_report.json", report_path),
        ("parent_track_report.json", track_path),
    ):
        target = snapshot / name
        if not target.is_file():
            target.write_bytes(source.read_bytes())
        if sha256_file(target) != sha256_file(source):
            raise ContinuationIntegrityError(
                f"parent preflight snapshot mismatch: {target}"
            )
        records.append(
            {
                "path": str(target),
                "bytes": target.stat().st_size,
                "sha256": sha256_file(target),
            }
        )
    return {"status": "PASS", "files": records}


def load_continuation_parent_track(
    execution_root: str | Path,
    resume_from_stage: int = 9,
) -> dict[str, Any]:
    _, track_path = _select_parent_evidence_paths(
        Path(execution_root).resolve(), resume_from_stage
    )
    return _read_json(track_path)


def prepare_full_continuation(
    execution_root: str | Path,
    package_root: str | Path,
    resume_from_stage: int = 9,
    *,
    parent_package_root: str | Path | None = None,
) -> dict[str, Any]:
    """Verify every reused Stage 1--8 output before rerunning Stage 9+."""

    if resume_from_stage not in SUPPORTED_RESUME_STAGES:
        raise ContinuationIntegrityError(
            f"unsupported resume stage: {resume_from_stage}"
        )
    root = Path(execution_root).resolve()
    package = Path(package_root).resolve()
    report_path, track_path = _select_parent_evidence_paths(
        root, resume_from_stage
    )
    parent_report = _read_json(report_path)
    upstream_stages = _validate_parent_pipeline_report(
        parent_report, resume_from_stage
    )
    reported_parent_package_root = str(
        parent_report.get("package_root") or ""
    ).strip()
    if not reported_parent_package_root:
        raise ContinuationIntegrityError(
            "parent report does not record package_root"
        )
    if parent_package_root is None:
        parent_package = Path(reported_parent_package_root).resolve()
    else:
        parent_package = Path(parent_package_root).resolve()
    parent_package_relocated = (
        parent_package_root is not None
        and str(parent_package) != reported_parent_package_root
    )
    parent_version = _package_version(parent_package)
    current_version = _package_version(package)
    if current_version != CONTINUATION_VERSION:
        raise ContinuationIntegrityError(
            f"continuation package must be {CONTINUATION_VERSION}"
        )

    print(
        "[continuation] [1/5] verifying package inventories and scientific contract",
        file=sys.stderr,
        flush=True,
    )
    parent_manifest = _verify_release_manifest(parent_package)
    current_manifest = _verify_release_manifest(package)
    contract_identity = _verify_scientific_contract_unchanged(
        parent_package, package
    )

    verification_root = root / "setup" / "run" / "verification"
    manifest_root = root / "setup" / "run" / "manifests"
    verified: list[dict[str, Any]] = []
    print(
        "[continuation] [2/5] verifying reusable Stage 1-8 PASS reports",
        file=sys.stderr,
        flush=True,
    )
    for name in UPSTREAM_VERIFICATION_FILES:
        path = verification_root / name
        data = _read_json(path)
        if _report_status(data) != "PASS" or data.get("blockers"):
            raise ContinuationIntegrityError(
                f"reused-stage report is not a strict PASS: {name}"
            )
        verified.append(
            {
                "path": str(path.relative_to(root)),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )

    print(
        "[continuation] [3/5] verifying manifests and every declared output",
        file=sys.stderr,
        flush=True,
    )
    manifest_records: list[dict[str, Any]] = []
    upstream_manifest_files = _upstream_manifest_files(manifest_root)
    for index, name in enumerate(upstream_manifest_files, start=1):
        path = manifest_root / name
        if not path.is_file():
            raise ContinuationIntegrityError(
                f"reused-stage manifest is missing: {path}"
            )
        try:
            frame = pd.read_parquet(path)
        except Exception as exc:
            raise ContinuationIntegrityError(
                f"cannot read reused-stage manifest {name}: {exc}"
            ) from exc
        record = {
            "path": str(path.relative_to(root)),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "rows": int(len(frame)),
        }
        manifest_records.append(record)
        verified.append(record)
        for declared_path, expected_hash in _path_hash_pairs(frame):
            verified.append(
                _verify_declared_file(root, declared_path, expected_hash)
            )
        print(
            f"[continuation] [manifest {index:02d}/{len(upstream_manifest_files):02d}] "
            f"{name}: rows={len(frame)}",
            file=sys.stderr,
            flush=True,
        )

    print(
        "[continuation] [4/5] preserving superseded downstream reports",
        file=sys.stderr,
        flush=True,
    )
    snapshot = _snapshot_root(root).parent
    superseded = snapshot / "superseded-downstream"
    superseded.mkdir(parents=True, exist_ok=True)
    downstream_snapshots: list[dict[str, Any]] = []
    for directory, pattern in (
        (verification_root, "stage*.json"),
        (manifest_root, "stage*.parquet"),
    ):
        for source in sorted(directory.glob(pattern)):
            if source.name in UPSTREAM_VERIFICATION_FILES or source.name in upstream_manifest_files:
                continue
            target = superseded / source.name
            if not target.exists():
                target.write_bytes(source.read_bytes())
            downstream_snapshots.append(
                {
                    "path": str(target.relative_to(root)),
                    "bytes": target.stat().st_size,
                    "sha256": sha256_file(target),
                }
            )

    print(
        "[continuation] [5/5] verifying failed Full track evidence",
        file=sys.stderr,
        flush=True,
    )
    track = _read_json(track_path)
    if not _eligible_parent_track(track):
        raise ContinuationIntegrityError(
            "track report is not an eligible failed Full execution"
        )
    unique = {
        (item["path"], item["sha256"]): item
        for item in verified
    }
    inventory = sorted(
        unique.values(), key=lambda item: (item["path"], item["sha256"])
    )
    provenance = {
        "schema_version": "1.0",
        "status": "PASS",
        "continuation_kind": "paper_contract_downstream_recalculation",
        "parent_package_version": parent_version,
        "continuation_package_version": current_version,
        "reported_parent_package_root": reported_parent_package_root,
        "resolved_parent_package_root": str(parent_package),
        "parent_package_root_override_supplied": (
            parent_package_root is not None
        ),
        "parent_package_relocated": parent_package_relocated,
        "resume_from_stage": resume_from_stage,
        "reused_scientific_stages": list(range(1, resume_from_stage)),
        "rerun_scientific_stages": list(range(resume_from_stage, 15)),
        "parent_report_sha256": sha256_file(report_path),
        "parent_track_sha256": sha256_file(track_path),
        "scientific_contract": contract_identity,
        "manifest_inventory": manifest_records,
        "verified_file_count": len(inventory),
        "verified_file_inventory_sha256": sha256_json(inventory),
        "superseded_downstream_snapshots": downstream_snapshots,
        "parent_package_manifest": parent_manifest,
        "current_package_manifest": current_manifest,
        "checks": {
            "package_manifests_pass": True,
            "resolved_parent_package_manifest_pass": True,
            "scientific_contract_unchanged": True,
            "parent_full_non_dry_run": True,
            "reused_stage_reports_pass": True,
            "reused_manifests_readable": True,
            "reused_declared_files_match_hashes": True,
            "parent_track_report_eligible": True,
        },
    }
    provenance_path = snapshot / "continuation_provenance.json"
    atomic_write_json(provenance_path, provenance)
    print(
        "[continuation] PASS: Stage 1-8 are hash-verified; Stages 9-14 may run",
        file=sys.stderr,
        flush=True,
    )
    return {
        "upstream_stages": upstream_stages,
        "parent_report": parent_report,
        "provenance": provenance,
        "provenance_path": str(provenance_path),
    }
