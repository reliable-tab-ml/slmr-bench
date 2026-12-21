"""Create a compact, deterministic result bundle for independent review."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import hashlib
import json
import zipfile


ZIP_TIME = (2026, 1, 1, 0, 0, 0)
ALLOWED_PARTS = {
    "verification",
    "manifests",
    "paper_results",
    "publication",
    "reports",
    "tables",
    "figures",
    "extension_outputs",
    "continuation",
}
ALLOWED_ROOT_FILES = {
    "verification_report.json",
    "resource_report.json",
    "resource_samples.jsonl",
    "extension_verification.json",
    "extension_plan.json",
    "extension_config.resolved.json",
    "source_lock.json",
}
EXCLUDED_PARTS = {
    "cache",
    "raw",
    "downloads",
    "predictions",
    "partitions",
    "masks",
    "__pycache__",
}


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _eligible(relative: Path) -> bool:
    if set(relative.parts) & EXCLUDED_PARTS:
        return False
    if len(relative.parts) == 1 and relative.name in ALLOWED_ROOT_FILES:
        return True
    return bool(set(relative.parts) & ALLOWED_PARTS)


def create_result_bundle(
    run_root: str | Path,
    output: str | Path | None = None,
    *,
    maximum_file_bytes: int = 100 * 1024 * 1024,
) -> dict[str, Any]:
    root = Path(run_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Run root does not exist: {root}")
    destination = (
        Path(output).resolve()
        if output is not None
        else root.parent / f"{root.name}-review-bundle.zip"
    )
    files: list[Path] = []
    skipped: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if not _eligible(relative):
            continue
        size = path.stat().st_size
        if size > maximum_file_bytes:
            skipped.append(
                {
                    "path": relative.as_posix(),
                    "bytes": size,
                    "reason": "maximum_file_bytes",
                }
            )
            continue
        files.append(path)

    manifest = {
        "schema_version": "1.0",
        "run_root_name": root.name,
        "files": [
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
            for path in files
        ],
        "skipped": skipped,
        "privacy": {
            "raw_data_included": False,
            "row_level_predictions_included": False,
            "model_checkpoints_included": False,
        },
    }
    manifest_payload = json.dumps(
        manifest,
        indent=2,
        ensure_ascii=False,
        sort_keys=True,
    ).encode("utf-8")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp.zip")
    if temporary.exists():
        temporary.unlink()
    with zipfile.ZipFile(
        temporary,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as archive:
        info = zipfile.ZipInfo("bundle_manifest.json", date_time=ZIP_TIME)
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o644 << 16
        archive.writestr(info, manifest_payload)
        for path in files:
            relative = path.relative_to(root).as_posix()
            info = zipfile.ZipInfo(relative, date_time=ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, path.read_bytes())
    temporary.replace(destination)
    return {
        "status": "PASS",
        "bundle": str(destination),
        "bundle_sha256": _sha256_file(destination),
        "bundle_bytes": destination.stat().st_size,
        "files": len(files),
        "skipped_files": len(skipped),
        "manifest_sha256": _sha256_bytes(manifest_payload),
    }
