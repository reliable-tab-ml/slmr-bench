"""Portable validation for generated paper assets.

Tables are text and therefore support exact normalized hashing.  PDF byte
streams are not portable across operating systems because font embedding,
object ordering, compression, and producer metadata may differ even when the
rendered plot and its generating inputs are identical.  Figure validation
therefore combines an exact generator-source contract with conservative PDF
structure checks.  The reference PDF hash is retained as diagnostic evidence,
not as a cross-platform pass/fail gate.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import hashlib
import re


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_pdf_sha256(path: Path) -> str:
    payload = re.sub(
        rb"/CreationDate \(D:[^)]*\)",
        b"/CreationDate (D:00000000000000Z)",
        path.read_bytes(),
    )
    return hashlib.sha256(payload).hexdigest()


def validate_generated_pdf(path: Path) -> dict[str, Any]:
    """Validate a generated single-figure PDF without OS-specific byte gates."""

    if not path.is_file():
        return {
            "status": "FAIL",
            "path": str(path),
            "bytes": None,
            "sha256": None,
            "checks": {"file_present": False},
            "failures": ["pdf_missing"],
        }

    payload = path.read_bytes()
    stripped = payload.rstrip()
    checks = {
        "file_present": True,
        "minimum_size": len(payload) >= 1024,
        "pdf_header": payload.startswith(b"%PDF-"),
        "pdf_eof": stripped.endswith(b"%%EOF"),
        "page_object_present": bool(
            re.search(rb"/Type\s*/Page(?:\s|/|>>)", payload)
        ),
        "media_box_present": b"/MediaBox" in payload,
        "content_stream_present": b"/Contents" in payload,
    }
    failures = [
        f"pdf_structure:{name}"
        for name, passed in checks.items()
        if not passed
    ]
    return {
        "status": "PASS" if not failures else "FAIL",
        "path": str(path),
        "bytes": len(payload),
        "sha256": sha256_file(path),
        "normalized_sha256": normalized_pdf_sha256(path),
        "checks": checks,
        "failures": failures,
    }

