"""Frozen public seed registry for submitted-paper reproducibility."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

from .config import ConfigError


# Run identifier in the seed string of a mask that is not in the frozen
# registry. It is the identifier in the seed strings of the registered masks
# (docs/REPRODUCIBILITY.md), so a new mask follows the rule of those masks
# exactly: unsigned 32-bit big-endian value of the first four SHA-256 bytes of
# "<identifier>|task|split|policy|budget|repeat", to which an analysis appends
# its own name and parameter. Without the appended part the rule returns the
# registered seed of the primary mask (pinned by the tests). The release
# boundary scan forbids the identifiers of that family and lets this single
# one through (release.PAPER_SEED_RUN_ID).
DERIVED_SEED_RUN_ID = "SLMR-RUN-AUTH-01"


def _registry_path() -> Path:
    filename = "frozen_seed_registry.parquet"
    candidates = (
        Path.cwd().resolve() / "reference" / filename,
        Path(__file__).resolve().parents[2] / "reference" / filename,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise ConfigError(
        "Frozen seed registry not found. Run from the unpacked "
        "slmr-bench directory that contains pyproject.toml and reference/."
    )


def _budget_key(value: float) -> str:
    return f"{float(value):.12g}"


@lru_cache(maxsize=1)
def _model_seeds() -> dict[tuple[str, str, str], int]:
    frame = pd.read_parquet(
        _registry_path(),
        filters=[("seed_type", "==", "model")],
        columns=["task_id", "split_id", "model_id", "seed"],
    )
    return {
        (str(row.task_id), str(row.split_id), str(row.model_id)): int(row.seed)
        for row in frame.itertuples(index=False)
    }


@lru_cache(maxsize=1)
def _mask_seeds() -> dict[tuple[str, str, str, str, int, str], int]:
    frame = pd.read_parquet(
        _registry_path(),
        filters=[("seed_type", "==", "mask")],
        columns=[
            "task_id",
            "split_id",
            "policy_id",
            "budget",
            "mask_repeat",
            "generator",
            "seed",
        ],
    )
    return {
        (
            str(row.task_id),
            str(row.split_id),
            str(row.policy_id),
            _budget_key(float(row.budget)),
            int(row.mask_repeat),
            str(row.generator),
        ): int(row.seed)
        for row in frame.itertuples(index=False)
    }


def model_seed(task_id: str, split_id: str, model_id: str) -> int:
    key = (str(task_id), str(split_id), str(model_id))
    try:
        return _model_seeds()[key]
    except KeyError as exc:
        raise ConfigError(f"unregistered model seed key: {key}") from exc


def mask_seed(
    task_id: str,
    split_id: str,
    policy_id: str,
    budget: float,
    mask_repeat: int,
    generator: str,
) -> int:
    key = (
        str(task_id),
        str(split_id),
        str(policy_id),
        _budget_key(budget),
        int(mask_repeat),
        str(generator),
    )
    try:
        return _mask_seeds()[key]
    except KeyError as exc:
        raise ConfigError(f"unregistered mask seed key: {key}") from exc
