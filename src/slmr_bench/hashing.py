from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def stable_uint32(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")


def file_manifest(
    root: str | Path,
    paths: list[str | Path],
) -> dict[str, Any]:
    base = Path(root)
    files: list[dict[str, Any]] = []
    for item in sorted(Path(path) for path in paths):
        candidate = item if item.is_absolute() else base / item
        relative = (
            candidate.relative_to(base)
            if candidate.is_relative_to(base)
            else candidate
        )
        files.append(
            {
                "path": str(relative),
                "bytes": candidate.stat().st_size,
                "sha256": sha256_file(candidate),
            }
        )
    return {
        "file_count": len(files),
        "files": files,
        "aggregate_sha256": sha256_json(files),
    }
