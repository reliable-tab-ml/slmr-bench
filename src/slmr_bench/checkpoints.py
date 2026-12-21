"""Automatic acquisition and exact verification of foundation checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import os
import shutil
import sys
import tempfile

from .hashing import sha256_file


MODEL_SUBDIRECTORIES = {
    "F1": "tabpfn_2_5",
    "F2": "tabicl_v2",
}


def default_checkpoint_root(package_root: str | Path) -> Path:
    return Path(package_root).resolve() / "checkpoints"


def _checkpoint_models(package_root: str | Path) -> list[dict[str, Any]]:
    package = Path(package_root).resolve()
    models = json.loads(
        (package / "configs" / "models.json").read_text(encoding="utf-8")
    )["models"]
    return [
        model
        for model in models
        if model.get("checkpoint", {}).get("required_for_full_run")
    ]


def _accepted_locations(
    root: Path,
    model_id: str,
    filename: str,
) -> list[Path]:
    subdirectory = MODEL_SUBDIRECTORIES[model_id]
    return [root / filename, root / subdirectory / filename]


def checkpoint_status(
    package_root: str | Path,
    checkpoint_root: str | Path | None = None,
) -> dict[str, Any]:
    package = Path(package_root).resolve()
    root = (
        Path(checkpoint_root).resolve()
        if checkpoint_root is not None
        else default_checkpoint_root(package)
    )
    rows = []
    for model in _checkpoint_models(package):
        checkpoint = dict(model["checkpoint"])
        filename = str(checkpoint["filename"])
        candidates = _accepted_locations(root, str(model["id"]), filename)
        found = next((path for path in candidates if path.is_file()), None)
        actual_size = found.stat().st_size if found is not None else None
        actual_sha = sha256_file(found) if found is not None else None
        expected_size = int(checkpoint["size_bytes"])
        expected_sha = str(checkpoint["sha256"])
        status = (
            "PASS"
            if found is not None
            and actual_size == expected_size
            and actual_sha == expected_sha
            else "FAIL"
        )
        source = dict(checkpoint.get("source") or {})
        rows.append(
            {
                "model_id": model["id"],
                "model_name": model["name"],
                "status": status,
                "filename": filename,
                "expected_size_bytes": expected_size,
                "expected_sha256": expected_sha,
                "accepted_locations": [str(path) for path in candidates],
                "found_path": str(found) if found is not None else None,
                "actual_size_bytes": actual_size,
                "actual_sha256": actual_sha,
                "source": source,
                "automatic_download": bool(source.get("automatic_download")),
                "action": (
                    None
                    if status == "PASS"
                    else (
                        "Rerun the same command. The artifact downloads this "
                        "checkpoint from its declared provider and verifies "
                        "filename, byte size, and SHA-256. If the provider "
                        "requires terms or authentication, open the listed "
                        "provider URL, accept the terms, authenticate with "
                        "`hf auth login` or HF_TOKEN, and rerun."
                    )
                ),
            }
        )
    return {
        "status": (
            "PASS"
            if rows and all(row["status"] == "PASS" for row in rows)
            else "FAIL"
        ),
        "checkpoint_root": str(root),
        "checkpoints": rows,
    }


def _download_huggingface(
    repo_id: str,
    filename: str,
    revision: str,
    download_dir: Path,
) -> Path:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface-hub is required; reinstall the foundation extra"
        ) from exc
    path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
        local_dir=download_dir,
    )
    return Path(path)


def acquire_checkpoints(
    package_root: str | Path,
    checkpoint_root: str | Path | None = None,
) -> dict[str, Any]:
    package = Path(package_root).resolve()
    root = (
        Path(checkpoint_root).resolve()
        if checkpoint_root is not None
        else default_checkpoint_root(package)
    )
    root.mkdir(parents=True, exist_ok=True)
    initial = checkpoint_status(package, root)
    attempts: list[dict[str, Any]] = []
    model_by_id = {
        str(model["id"]): model
        for model in _checkpoint_models(package)
    }
    print(
        f"\n=== CHECKPOINTS ({len(initial['checkpoints'])} pinned models) ===",
        file=sys.stderr,
        flush=True,
    )

    for row in initial["checkpoints"]:
        if row["status"] == "PASS":
            attempts.append(
                {
                    "model_id": row["model_id"],
                    "status": "CACHED",
                    "path": row["found_path"],
                }
            )
            print(
                f"[checkpoints] [PASS][CACHED]     "
                f"{row['model_id']} {row['filename']}",
                file=sys.stderr,
                flush=True,
            )
            continue

        model = model_by_id[str(row["model_id"])]
        checkpoint = dict(model["checkpoint"])
        source = dict(checkpoint.get("source") or {})
        destination = _accepted_locations(
            root,
            str(model["id"]),
            str(checkpoint["filename"]),
        )[1]
        destination.parent.mkdir(parents=True, exist_ok=True)
        attempt: dict[str, Any] = {
            "model_id": model["id"],
            "status": "FAIL",
            "provider": source.get("provider"),
            "provider_url": source.get("url"),
            "destination": str(destination),
        }
        staging: Path | None = None
        try:
            if (
                source.get("provider") != "huggingface_hub"
                or not source.get("repo_id")
                or not source.get("automatic_download")
            ):
                raise RuntimeError(
                    "automatic checkpoint source is not fully declared"
                )
            print(
                f"[checkpoints] [CHECK]            "
                f"{model['id']} {checkpoint['filename']} "
                f"from {source['repo_id']}",
                file=sys.stderr,
                flush=True,
            )
            with tempfile.TemporaryDirectory(
                prefix=f".{model['id'].lower()}-download-",
                dir=root,
            ) as directory:
                downloaded = _download_huggingface(
                    str(source["repo_id"]),
                    str(checkpoint["filename"]),
                    str(source.get("revision") or "main"),
                    Path(directory),
                )
                actual_size = downloaded.stat().st_size
                actual_sha = sha256_file(downloaded)
                if actual_size != int(checkpoint["size_bytes"]):
                    raise RuntimeError(
                        "downloaded checkpoint byte size does not match "
                        "the submitted-run contract"
                    )
                if actual_sha != str(checkpoint["sha256"]):
                    raise RuntimeError(
                        "downloaded checkpoint SHA-256 does not match "
                        "the submitted-run contract"
                    )
                with tempfile.NamedTemporaryFile(
                    prefix=f".{destination.name}.",
                    suffix=".part",
                    dir=destination.parent,
                    delete=False,
                ) as handle:
                    staging = Path(handle.name)
                shutil.copyfile(downloaded, staging)
                os.replace(staging, destination)
                staging = None
            attempt.update(
                status="PASS",
                actual_size_bytes=actual_size,
                actual_sha256=actual_sha,
            )
            print(
                f"[checkpoints] [PASS][DOWNLOADED] "
                f"{model['id']} {checkpoint['filename']}",
                file=sys.stderr,
                flush=True,
            )
        except Exception as exc:
            attempt["failure"] = f"{type(exc).__name__}: {exc}"
            attempt["action"] = (
                "Open the provider URL, accept any checkpoint licence terms, "
                "authenticate with `hf auth login` or HF_TOKEN if required, "
                "then rerun the same command. No path argument is needed."
            )
            print(
                f"[checkpoints] [INPUT REQUIRED]   "
                f"{model['id']} {checkpoint['filename']}",
                file=sys.stderr,
                flush=True,
            )
        finally:
            if staging is not None:
                staging.unlink(missing_ok=True)
        attempts.append(attempt)

    result = checkpoint_status(package, root)
    result["acquisition_attempts"] = attempts
    result["downloaded_this_run"] = sum(
        attempt["status"] == "PASS" for attempt in attempts
    )
    result["cached"] = sum(
        attempt["status"] == "CACHED" for attempt in attempts
    )
    input_required = sum(
        attempt["status"] == "FAIL" for attempt in attempts
    )
    print(
        "[checkpoints] SUMMARY  "
        f"PASS={len(attempts) - input_required}  "
        f"CACHED={result['cached']}  "
        f"DOWNLOADED={result['downloaded_this_run']}  "
        f"INPUT_REQUIRED={input_required}",
        file=sys.stderr,
        flush=True,
    )
    return result
