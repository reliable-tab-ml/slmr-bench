"""Deterministic runtime adapters for third-party tabular models."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


TABICL_NORMALIZATION_ORDER = ("none", "power")

_TABICL_ORDERED_ATTRIBUTES = (
    "ensemble_configs_",
    "feature_shuffles_",
    "class_shuffles_",
    "preprocessors_",
)


@dataclass(frozen=True)
class F2ExecutionContract:
    """One deterministic F2 runtime policy shared by every benchmark cell."""

    prediction_batch_size: int
    normalization_order: tuple[str, ...]
    apply_scope: str
    order_basis: str


def load_f2_execution_contract(path: str | Path) -> F2ExecutionContract:
    """Load and validate the global deterministic F2 runtime policy."""

    contract_path = Path(path)
    payload = json.loads(contract_path.read_text(encoding="utf-8"))
    if payload.get("model_id") != "F2":
        raise ValueError(f"Expected an F2 execution contract: {contract_path}")
    if int(payload.get("schema_version", 0)) != 2:
        raise ValueError("F2 execution contract must use schema version 2.")
    if "cells" in payload:
        raise ValueError(
            "F2 execution contract must not contain cell-specific settings."
        )

    batch_size = int(payload["prediction_batch_size"])
    if batch_size < 1:
        raise ValueError("F2 prediction batch size must be positive.")

    normalization_order = _validated_order(
        payload["normalization_order"],
        label="normalization order",
    )
    apply_scope = str(payload["apply_scope"])
    if apply_scope != "all_cells":
        raise ValueError(
            "F2 normalization order must apply to all cells, "
            f"not {apply_scope!r}."
        )
    order_basis = str(payload["order_basis"])
    if order_basis != "declared_model_ensemble_order":
        raise ValueError(
            "F2 order basis must preserve the model's declared ensemble order."
        )

    guard = payload.get("determinism_guard")
    if not isinstance(guard, Mapping):
        raise ValueError("F2 determinism guard must be a mapping.")
    if guard.get("preserve_declared_sequence") is not True:
        raise ValueError("F2 contract must preserve the declared sequence.")
    if guard.get("reject_hash_derived_order") is not True:
        raise ValueError("F2 contract must reject hash-derived ordering.")

    return F2ExecutionContract(
        prediction_batch_size=batch_size,
        normalization_order=normalization_order,
        apply_scope=apply_scope,
        order_basis=order_basis,
    )


def enforce_tabicl_normalization_order(
    estimator: Any,
    order: Sequence[str] = TABICL_NORMALIZATION_ORDER,
) -> Any:
    """Apply one declared normalization order to a fitted TabICL estimator.

    TabICL groups ensemble members by normalization method.  Prediction
    aggregation follows the insertion order of those groups, so the order must
    be explicit for bitwise-repeatable results.

    Parameters
    ----------
    estimator:
        A fitted ``TabICLClassifier``-compatible estimator.
    order:
        Complete normalization-method order.  The default is the benchmark's
        declared two-method ensemble.

    Returns
    -------
    Any
        The same estimator instance, updated in place.

    Raises
    ------
    RuntimeError
        If the estimator is not fitted or its runtime structure differs from
        the expected TabICL interface.
    ValueError
        If ``order`` is empty or contains duplicate methods.
    """

    requested = tuple(str(method) for method in order)
    if not requested:
        raise ValueError("Normalization order must contain at least one method.")
    if len(set(requested)) != len(requested):
        raise ValueError(f"Normalization order contains duplicates: {requested!r}")

    generator = getattr(estimator, "ensemble_generator_", None)
    if generator is None:
        raise RuntimeError(
            "TabICL estimator is not fitted: ensemble_generator_ is unavailable."
        )

    for attribute in _TABICL_ORDERED_ATTRIBUTES:
        mapping = getattr(generator, attribute, None)
        _require_matching_keys(attribute, mapping, requested)
        setattr(
            generator,
            attribute,
            OrderedDict((method, mapping[method]) for method in requested),
        )

    for optional_attribute in ("masked_feature_shuffles_",):
        mapping = getattr(generator, optional_attribute, None)
        if mapping is not None:
            _require_matching_keys(optional_attribute, mapping, requested)
            setattr(
                generator,
                optional_attribute,
                OrderedDict((method, mapping[method]) for method in requested),
            )

    cache = getattr(estimator, "model_kv_cache_", None)
    if cache is not None:
        _require_matching_keys("model_kv_cache_", cache, requested)
        estimator.model_kv_cache_ = OrderedDict(
            (method, cache[method]) for method in requested
        )

    return estimator


def _require_matching_keys(
    attribute: str,
    mapping: Any,
    requested: tuple[str, ...],
) -> None:
    if not isinstance(mapping, Mapping):
        raise RuntimeError(f"TabICL {attribute} is missing or is not a mapping.")

    available = tuple(str(key) for key in mapping)
    if set(available) != set(requested):
        raise RuntimeError(
            f"TabICL {attribute} methods do not match the declared order: "
            f"declared={requested!r}, available={available!r}."
        )


def _validated_order(value: Sequence[str], *, label: str) -> tuple[str, ...]:
    order = tuple(str(method) for method in value)
    if not order:
        raise ValueError(f"F2 {label} must contain at least one method.")
    if len(set(order)) != len(order):
        raise ValueError(f"F2 {label} contains duplicates: {order!r}.")
    return order
