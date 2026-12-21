from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .hashing import sha256_json


PARTITIONS = ("train", "validation", "evaluation")
DEFAULT_FRACTIONS = {"train": 0.5, "validation": 0.25, "evaluation": 0.25}


def _positive_label_tokens(positive_class: str) -> set[str]:
    value = str(positive_class).strip()
    tokens = {value, value.lower()}
    if "(" in value and value.endswith(")"):
        prefix, suffix = value.rsplit("(", 1)
        prefix = prefix.strip()
        tokens.update({prefix, prefix.lower(), suffix[:-1].strip()})
        if " " in prefix:
            tail = prefix.rsplit(" ", 1)[-1].strip()
            tokens.update({tail, tail.lower()})
    if value.startswith("{") and value.endswith("}"):
        for token in value[1:-1].split(","):
            tokens.update({token.strip(), token.strip().lower()})
    numeric_tokens: set[str] = set()
    for token in tokens:
        try:
            numeric_tokens.add(str(float(token)))
        except ValueError:
            pass
    return {token for token in tokens | numeric_tokens if token}


def positive_mask(
    values: pd.Series,
    task: dict[str, Any],
    reference_values: pd.Series | None = None,
) -> pd.Series:
    tokens = _positive_label_tokens(str(task["positive_class"]))
    labels = values.map(lambda value: str(value).strip())
    reference = (
        reference_values if reference_values is not None else values
    ).map(lambda value: str(value).strip())
    expected_positive = int(task["pos"])

    def token_match(value: str) -> bool:
        return value in tokens or value.lower() in tokens

    if len(reference) == int(task["n"]):
        reference_mask = reference.map(token_match)
        matched = int(reference_mask.sum())
        if matched == expected_positive:
            return labels.map(token_match)
        if len(reference) - matched == expected_positive:
            return labels.map(lambda value: not token_match(value))
        value_counts = reference.value_counts(dropna=False)
        exact_labels = {
            str(label)
            for label, count in value_counts.items()
            if int(count) == expected_positive
        }
        if exact_labels:
            exact_lower = {label.lower() for label in exact_labels}
            return labels.map(
                lambda value: value in exact_labels or value.lower() in exact_lower
            )
    return labels.map(token_match)


def _fractions(task: dict[str, Any]) -> dict[str, float]:
    configured = dict(task["split"].get("fractions") or DEFAULT_FRACTIONS)
    total = sum(float(configured[name]) for name in PARTITIONS)
    return {name: float(configured[name]) / total for name in PARTITIONS}


def _stable_shuffle(values: np.ndarray, seed: int, salt: str) -> np.ndarray:
    rng = np.random.default_rng(seed ^ int(sha256_json(salt)[:8], 16))
    result = values.copy()
    rng.shuffle(result)
    return result


def _stratified_indices(
    labels: pd.Series,
    fractions: dict[str, float],
    seed: int,
    salt: str,
) -> dict[str, np.ndarray]:
    buckets: dict[str, list[int]] = {}
    for index, label in enumerate(labels.astype(str).to_numpy()):
        buckets.setdefault(label, []).append(index)
    output: dict[str, list[int]] = {name: [] for name in PARTITIONS}
    for label in sorted(buckets):
        values = _stable_shuffle(
            np.asarray(buckets[label], dtype=np.int64),
            seed,
            f"{salt}|{label}",
        )
        count = len(values)
        train_count = int(round(count * fractions["train"]))
        validation_count = int(round(count * fractions["validation"]))
        if train_count + validation_count > count:
            validation_count = max(0, count - train_count)
        output["train"].extend(values[:train_count].tolist())
        output["validation"].extend(
            values[train_count : train_count + validation_count].tolist()
        )
        output["evaluation"].extend(
            values[train_count + validation_count :].tolist()
        )
    return {
        name: np.asarray(sorted(indices), dtype=np.int64)
        for name, indices in output.items()
    }


def _chronological_indices(
    frame: pd.DataFrame,
    task: dict[str, Any],
    fractions: dict[str, float],
) -> dict[str, np.ndarray]:
    order_key = str(task["split"].get("order_key") or "")
    sort_columns = (
        ["Timestamp", "row_id"]
        if order_key == "Timestamp_then_raw_row_index"
        else [order_key, "row_id"]
    )
    if any(column not in frame.columns for column in sort_columns):
        raise ValueError(f"{task['task_id']} chronological order key is unavailable")
    ordered = frame.sort_values(sort_columns, kind="mergesort").index.to_numpy()
    train_count = int(round(len(ordered) * fractions["train"]))
    validation_count = int(round(len(ordered) * fractions["validation"]))
    return {
        "train": np.sort(ordered[:train_count]),
        "validation": np.sort(
            ordered[train_count : train_count + validation_count]
        ),
        "evaluation": np.sort(ordered[train_count + validation_count :]),
    }


def _group_indices(
    frame: pd.DataFrame,
    task: dict[str, Any],
    fractions: dict[str, float],
    seed: int,
) -> dict[str, np.ndarray]:
    group_column = "cylinder_number"
    groups = frame[group_column].astype(str)
    unique_groups = groups.drop_duplicates().to_numpy()
    shuffled = _stable_shuffle(unique_groups, seed, str(task["task_id"]))
    train_count = int(round(len(shuffled) * fractions["train"]))
    validation_count = int(round(len(shuffled) * fractions["validation"]))
    partition_groups = {
        "train": set(shuffled[:train_count]),
        "validation": set(
            shuffled[train_count : train_count + validation_count]
        ),
        "evaluation": set(shuffled[train_count + validation_count :]),
    }
    return {
        name: frame.index[groups.isin(values)].to_numpy(dtype=np.int64)
        for name, values in partition_groups.items()
    }


def _official_indices(
    frame: pd.DataFrame,
    task: dict[str, Any],
    seed: int,
) -> dict[str, np.ndarray]:
    train_pool = frame.index[
        frame["official_partition"] == "train"
    ].to_numpy(dtype=np.int64)
    evaluation = frame.index[
        frame["official_partition"] == "evaluation"
    ].to_numpy(dtype=np.int64)
    labels = positive_mask(frame.loc[train_pool, str(task["target"])], task).astype(int)
    assigned = _stratified_indices(
        labels.reset_index(drop=True),
        {"train": 2 / 3, "validation": 1 / 3, "evaluation": 0.0},
        seed,
        f"{task['task_id']}|official_train",
    )
    return {
        "train": np.sort(train_pool[assigned["train"]]),
        "validation": np.sort(train_pool[assigned["validation"]]),
        "evaluation": np.sort(evaluation),
    }


def partition_indices(
    frame: pd.DataFrame,
    task: dict[str, Any],
    split_index: int,
    seed: int,
) -> dict[str, np.ndarray]:
    method = str(task["split"]["method"])
    fractions = _fractions(task)
    if method == "official_test_evaluation":
        return _official_indices(frame, task, seed)
    if method == "chronological":
        return _chronological_indices(frame, task, fractions)
    if method == "repeated_stratified_group":
        return _group_indices(frame, task, fractions, seed)

    labels = positive_mask(frame[str(task["target"])], task).astype(int)
    if method in {
        "repeated_stratified_shared_family_assignment",
        "repeated_stratified_shared_seed_family",
    }:
        salt_task = str(
            task["split"].get("reference_task") or task["family_id"]
        )
    else:
        salt_task = str(task["task_id"])
    return _stratified_indices(
        labels,
        fractions,
        seed,
        f"{salt_task}|{split_index}",
    )
