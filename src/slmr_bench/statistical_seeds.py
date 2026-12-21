"""Submitted-paper statistical seed ownership and integrity checks.

The public registry is shared by the RQ1/RQ2 family-aggregation consumer and
the RQ3 paper-result consumer.  Each consumer must compare only its owned
research-question partition while the full registry remains globally exact.
"""

from __future__ import annotations

from typing import Any, Iterable

import pandas as pd

from .config import ConfigError


SEED_KEY_COLUMNS = (
    "rq",
    "population_id",
    "endpoint_id",
    "policy_id",
    "budget",
    "metric_id",
    "task_role_group",
)
REQUIRED_SEED_COLUMNS = (*SEED_KEY_COLUMNS, "bootstrap_seed")
EXPECTED_SEED_ROWS_BY_RQ = {
    "RQ1": 2_240,
    "RQ2": 1_840,
    "RQ3": 240,
}
EXPECTED_SEED_ROWS = sum(EXPECTED_SEED_ROWS_BY_RQ.values())
STAGE12_SEED_RQS = frozenset({"RQ1", "RQ2"})
STAGE14_SEED_RQS = frozenset({"RQ3"})
STAGE12_SEED_ROWS = sum(
    EXPECTED_SEED_ROWS_BY_RQ[rq] for rq in STAGE12_SEED_RQS
)
STAGE14_SEED_ROWS = sum(
    EXPECTED_SEED_ROWS_BY_RQ[rq] for rq in STAGE14_SEED_RQS
)


def statistical_seed_registry_audit(
    frame: pd.DataFrame,
) -> dict[str, Any]:
    """Return a non-mutating audit of the complete submitted seed registry."""

    missing_columns = sorted(set(REQUIRED_SEED_COLUMNS).difference(frame))
    if missing_columns:
        return {
            "exact": False,
            "rows": int(len(frame)),
            "expected_rows": EXPECTED_SEED_ROWS,
            "missing_columns": missing_columns,
            "duplicate_seed_rows": None,
            "rows_by_rq": {},
            "expected_rows_by_rq": dict(EXPECTED_SEED_ROWS_BY_RQ),
            "unknown_rqs": [],
            "missing_rqs": sorted(EXPECTED_SEED_ROWS_BY_RQ),
            "bootstrap_seed_missing": None,
        }

    rows_by_rq = {
        str(rq): int(count)
        for rq, count in frame.groupby("rq", dropna=False).size().items()
    }
    expected_rqs = set(EXPECTED_SEED_ROWS_BY_RQ)
    observed_rqs = set(rows_by_rq)
    duplicate_seed_rows = int(
        frame.duplicated(list(SEED_KEY_COLUMNS)).sum()
    )
    bootstrap_seed_missing = int(frame["bootstrap_seed"].isna().sum())
    exact = bool(
        len(frame) == EXPECTED_SEED_ROWS
        and duplicate_seed_rows == 0
        and bootstrap_seed_missing == 0
        and rows_by_rq == EXPECTED_SEED_ROWS_BY_RQ
    )
    return {
        "exact": exact,
        "rows": int(len(frame)),
        "expected_rows": EXPECTED_SEED_ROWS,
        "missing_columns": [],
        "duplicate_seed_rows": duplicate_seed_rows,
        "rows_by_rq": rows_by_rq,
        "expected_rows_by_rq": dict(EXPECTED_SEED_ROWS_BY_RQ),
        "unknown_rqs": sorted(observed_rqs.difference(expected_rqs)),
        "missing_rqs": sorted(expected_rqs.difference(observed_rqs)),
        "bootstrap_seed_missing": bootstrap_seed_missing,
    }


def validate_statistical_seed_registry(
    frame: pd.DataFrame,
) -> dict[str, Any]:
    """Require the complete RQ1--RQ3 submitted seed registry."""

    audit = statistical_seed_registry_audit(frame)
    if not audit["exact"]:
        raise ConfigError(
            "Submitted statistical seed registry integrity mismatch: "
            f"rows={audit['rows']}/{audit['expected_rows']}, "
            f"rows_by_rq={audit['rows_by_rq']}, "
            f"expected_rows_by_rq={audit['expected_rows_by_rq']}, "
            f"duplicates={audit['duplicate_seed_rows']}, "
            f"bootstrap_seed_missing={audit['bootstrap_seed_missing']}, "
            f"missing_columns={audit['missing_columns']}, "
            f"unknown_rqs={audit['unknown_rqs']}, "
            f"missing_rqs={audit['missing_rqs']}"
        )
    return audit


def seed_partition(
    frame: pd.DataFrame,
    owner_rqs: Iterable[str],
) -> pd.DataFrame:
    """Return only the rows owned by the requested research questions."""

    missing_columns = sorted(set(REQUIRED_SEED_COLUMNS).difference(frame))
    if missing_columns:
        raise ConfigError(
            "Submitted statistical seed registry is missing columns: "
            f"{missing_columns}"
        )
    owners = frozenset(str(value) for value in owner_rqs)
    return frame[frame["rq"].astype(str).isin(owners)].copy()
