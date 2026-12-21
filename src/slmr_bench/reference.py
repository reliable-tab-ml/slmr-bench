from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def verify_reference_archive(path: Path) -> dict[str, Any]:
    path = Path(path)
    failures: list[str] = []
    tables: list[dict[str, Any]] = []
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        for item in manifest["tables"]:
            payload = archive.read(item["file"])
            actual_sha = _sha256(payload)
            frame = pd.read_csv(io.BytesIO(payload))
            checks = {
                "sha256": actual_sha == item["sha256"],
                "rows": len(frame) == item["rows"],
                "columns": len(frame.columns) == item["columns"],
            }
            if not all(checks.values()):
                failures.append(item["file"])
            tables.append({"file": item["file"], "checks": checks})
    return {
        "status": "PASS" if not failures else "FAIL",
        "archive": str(path),
        "tables": tables,
        "failures": failures,
    }
