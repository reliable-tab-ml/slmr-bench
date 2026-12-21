"""Build and verify a deterministic source release archive."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile


ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_PARTS = {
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
EXCLUDED_DIRECTORY_SUFFIXES = (".dist-info", ".egg-info")
EXCLUDED_SUFFIXES = {".pyc", ".pyo"}
ZIP_TIME = (2026, 1, 1, 0, 0, 0)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _version() -> str:
    payload = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'(?m)^version = "([^"]+)"$', payload)
    if match is None:
        raise RuntimeError("Package version is missing")
    return match.group(1)


def _files() -> list[Path]:
    output = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        if any(
            part in EXCLUDED_PARTS or part.endswith(EXCLUDED_DIRECTORY_SUFFIXES)
            for part in relative.parts
        ):
            continue
        if path.suffix.lower() in EXCLUDED_SUFFIXES:
            continue
        output.append(path)
    return sorted(
        output,
        key=lambda path: path.relative_to(ROOT).as_posix(),
    )


def _verify_manifest(files: list[Path]) -> None:
    manifest = ROOT / "MANIFEST.sha256"
    declared: dict[str, str] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        declared[relative] = expected
    actual_files = {
        path.relative_to(ROOT).as_posix(): path
        for path in files
        if path != manifest
    }
    if set(declared) != set(actual_files):
        raise RuntimeError("Manifest file inventory does not match release")
    failures = [
        relative
        for relative, path in actual_files.items()
        if _sha256(path) != declared[relative]
    ]
    if failures:
        raise RuntimeError(f"Manifest hash mismatch: {failures[:5]}")


def _refresh_manifest(files: list[Path]) -> None:
    manifest = ROOT / "MANIFEST.sha256"
    rows = []
    for path in files:
        if path == manifest:
            continue
        relative = path.relative_to(ROOT).as_posix()
        rows.append(f"{_sha256(path)}  {relative}")
    manifest.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    version = _version()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT.parent / f"slmr-bench-{version}.zip",
    )
    parser.add_argument(
        "--refresh-manifest",
        action="store_true",
        help="rewrite MANIFEST.sha256 from the current public source tree",
    )
    args = parser.parse_args()
    files = _files()
    if args.refresh_manifest:
        _refresh_manifest(files)
        files = _files()
    _verify_manifest(files)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp.zip")
    if temporary.exists():
        temporary.unlink()
    prefix = f"slmr-bench-{version}"
    with zipfile.ZipFile(
        temporary,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as archive:
        for path in files:
            relative = path.relative_to(ROOT).as_posix()
            info = zipfile.ZipInfo(
                f"{prefix}/{relative}",
                date_time=ZIP_TIME,
            )
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, path.read_bytes())
    temporary.replace(args.output)
    with zipfile.ZipFile(args.output) as archive:
        names = archive.namelist()
        unsafe = [
            name
            for name in names
            if name.startswith(("/", "\\"))
            or "\\" in name
            or ".." in Path(name).parts
        ]
        if unsafe or len(names) != len(files):
            raise RuntimeError("Release archive verification failed")
    print(
        json.dumps(
            {
                "status": "PASS",
                "version": version,
                "file_count": len(files),
                "archive": str(args.output.resolve()),
                "archive_size_bytes": args.output.stat().st_size,
                "archive_sha256": _sha256(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
