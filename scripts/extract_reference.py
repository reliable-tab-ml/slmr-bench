from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=Path("reference/reference_results.zip"))
    parser.add_argument("--output", type=Path, default=Path("runs/reference_tables"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.archive) as archive:
        for info in archive.infolist():
            target = (args.output / info.filename).resolve()
            if not target.is_relative_to(args.output.resolve()):
                raise RuntimeError(f"unsafe archive member: {info.filename}")
        archive.extractall(args.output)
    added = args.archive.parent / "camera_ready_tables"
    if added.is_dir():
        for source in sorted(added.glob("*.csv")):
            (args.output / source.name).write_bytes(source.read_bytes())


if __name__ == "__main__":
    main()
