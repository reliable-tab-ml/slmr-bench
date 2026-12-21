from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import Any


# The run identifier in the registered seed strings (docs/REPRODUCIBILITY.md).
# The seeds of the supplementary masks are built from it
# (seeds.DERIVED_SEED_RUN_ID). It is the only identifier of its family
# that may appear in the package: the pattern below still reports the bare
# prefix and every other suffix.
PAPER_SEED_RUN_ID = "SLMR-RUN-" + "AUTH" + "-01"

FORBIDDEN = (
    re.compile("re" + "pair", re.IGNORECASE),
    re.compile("evidence" + "-v2", re.IGNORECASE),
    re.compile("mas" + "ter", re.IGNORECASE),
    re.compile("artifact_" + "workbench", re.IGNORECASE),
    re.compile("SLMR-RUN-" + "AUTH" + r"(?!-01(?![0-9A-Za-z_-]))", re.IGNORECASE),
    re.compile(r"[A-Za-z]:\\Users\\", re.IGNORECASE),
    re.compile("/home/" + "ubuntu", re.IGNORECASE),
)
TEXT_SUFFIXES = {".py", ".md", ".json", ".toml", ".txt", ".csv", ".yaml", ".yml", ".cff"}
GENERATED_PARTS = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "build",
    "checkpoints",
    "data",
    "dist",
    "runs",
    "venv",
}
GENERATED_SUFFIXES = (".dist-info", ".egg-info")


def _is_generated(path: Path, root: Path) -> bool:
    relative = path.relative_to(root)
    return any(
        part in GENERATED_PARTS or part.endswith(GENERATED_SUFFIXES)
        for part in relative.parts
    )


def _matches(label: str, text: str) -> list[dict[str, str]]:
    findings = []
    for pattern in FORBIDDEN:
        if pattern.search(text):
            findings.append({"file": label, "pattern": pattern.pattern})
    return findings


def scan_release(root: Path) -> dict[str, Any]:
    root = Path(root).resolve()
    findings: list[dict[str, str]] = []
    checked = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file() or _is_generated(path, root):
            continue
        relative = path.relative_to(root).as_posix()
        if path.suffix.lower() in TEXT_SUFFIXES:
            checked += 1
            findings.extend(_matches(relative, path.read_text(encoding="utf-8", errors="replace")))
        elif path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as archive:
                for info in archive.infolist():
                    suffix = Path(info.filename).suffix.lower()
                    if suffix in TEXT_SUFFIXES:
                        checked += 1
                        text = archive.read(info.filename).decode("utf-8", errors="replace")
                        findings.extend(_matches(f"{relative}:{info.filename}", text))
    return {
        "status": "PASS" if not findings else "FAIL",
        "files_checked": checked,
        "findings": findings,
    }
