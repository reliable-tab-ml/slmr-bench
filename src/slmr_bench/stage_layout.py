"""Canonical pipeline-stage output locations.

The public pipeline numbers its scientific stages from 05 through 13, the
implementation modules from 02 through 10. A derived data directory resolves
to the public-number directory if it exists, else to the implementation-number
directory if that exists, else to the public-number path.
"""

from __future__ import annotations

from pathlib import Path


PIPELINE_STAGE_BY_IMPLEMENTATION_STAGE = {
    2: 5,
    3: 6,
    4: 7,
    5: 8,
    6: 9,
    7: 10,
    8: 11,
    9: 12,
    10: 13,
}


def derived_stage_root(
    run_root: str | Path,
    implementation_stage: int,
) -> Path:
    """Return the derived directory of an implementation stage."""

    root = Path(run_root)
    pipeline_stage = PIPELINE_STAGE_BY_IMPLEMENTATION_STAGE[
        int(implementation_stage)
    ]
    base = root / "setup" / "run" / "derived"
    canonical = base / f"stage{pipeline_stage:02d}"
    legacy = base / f"stage{int(implementation_stage):02d}"
    if canonical.exists():
        return canonical
    if legacy.exists():
        return legacy
    return canonical


def derived_stage_relative(implementation_stage: int) -> Path:
    """Return the canonical root-relative path for a new derived artifact."""

    pipeline_stage = PIPELINE_STAGE_BY_IMPLEMENTATION_STAGE[
        int(implementation_stage)
    ]
    return Path("setup") / "run" / "derived" / f"stage{pipeline_stage:02d}"


def resolve_derived_reference(run_root: str | Path, relative: str | Path) -> Path:
    """Resolve a derived path of either numbering without changing data."""

    root = Path(run_root)
    rel = Path(relative)
    direct = root / rel
    if direct.exists():
        return direct
    parts = list(rel.parts)
    if len(parts) >= 4 and parts[:3] == ["setup", "run", "derived"]:
        token = parts[3]
        if token.startswith("stage") and token[5:].isdigit():
            stage_number = int(token[5:])
            alternatives: list[int] = []
            public_stage = PIPELINE_STAGE_BY_IMPLEMENTATION_STAGE.get(stage_number)
            if public_stage is not None:
                alternatives.append(public_stage)
            legacy_by_public = {
                public: implementation
                for implementation, public in PIPELINE_STAGE_BY_IMPLEMENTATION_STAGE.items()
            }
            legacy_stage = legacy_by_public.get(stage_number)
            if legacy_stage is not None:
                alternatives.append(legacy_stage)
            for alternative in alternatives:
                alternate_parts = parts.copy()
                alternate_parts[3] = f"stage{alternative:02d}"
                candidate = root.joinpath(*alternate_parts)
                if candidate.exists():
                    return candidate
    return direct
