from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import ConfigError, load_yaml


@dataclass(frozen=True)
class DatasetSpec:
    family_id: str
    task_id: str
    name: str
    n: int
    p: int
    positive_n: int
    negative_n: int
    target: str
    positive_class: str
    split_level: str
    split_method: str
    split_repeats: int
    release_mode: str
    fingerprint: str
    license: str
    role: str = "unspecified"
    evidence: str = "unspecified"
    exclude_columns: tuple[str, ...] = ()
    source_repository: str | None = None
    source_id: str | None = None
    split_fractions: dict[str, float] | None = None
    order_key: str | None = None
    reference_task: str | None = None
    low_positive_override: bool = False
    y_true_access: str = "evaluation labels retained only for reference metrics; policies cannot read y_true"


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    name: str
    package: str
    requested_version: str
    estimator: str
    preprocessing_adapter: str
    device_support: tuple[str, ...]
    support_cap: int | None = None
    checkpoint_filename: str | None = None
    checkpoint_sha256: str | None = None


@dataclass(frozen=True)
class PolicySpec:
    policy_id: str
    name: str
    formula: str
    deployable: bool
    correction_eligible: bool
    y_true_access: bool
    exact_propensity: bool
    role: str


@dataclass(frozen=True)
class MetricSpec:
    metric_id: str
    family: str
    direction: str
    valid_range: tuple[float, float] | str
    undefined_if: str | None
    y_true_required: bool = True


@dataclass(frozen=True)
class CorrectionSpec:
    correction_id: str
    definition: str
    eligible_policy_type: str
    y_true_as_feature_allowed: bool
    deployable_policy_required: bool


@dataclass(frozen=True)
class RegistryBundle:
    datasets: tuple[DatasetSpec, ...]
    models: tuple[ModelSpec, ...]
    policies: tuple[PolicySpec, ...]
    metrics: tuple[MetricSpec, ...]
    corrections: tuple[CorrectionSpec, ...]
    counts: dict[str, int]


def _as_tuple_range(value: Any) -> tuple[float, float] | str:
    if isinstance(value, list) and len(value) == 2:
        return (float(value[0]), float(value[1]))
    return str(value)


def load_dataset_registry(protocol_root: str | Path) -> tuple[DatasetSpec, ...]:
    data = load_yaml(Path(protocol_root) / "configs" / "datasets.yaml")
    tasks = data.get("tasks")
    if not isinstance(tasks, list):
        raise ConfigError("datasets.yaml must contain a tasks list")
    out: list[DatasetSpec] = []
    for task in tasks:
        split = task.get("split", {})
        out.append(
            DatasetSpec(
                family_id=str(task["family_id"]),
                task_id=str(task["task_id"]),
                name=str(task["name"]),
                n=int(task["n"]),
                p=int(task["p"]),
                positive_n=int(task["pos"]),
                negative_n=int(task["neg"]),
                target=str(task["target"]),
                positive_class=str(task["positive_class"]),
                split_level=str(split["level"]),
                split_method=str(split["method"]),
                split_repeats=int(split.get("repeats", 1)),
                release_mode=str(task["release_mode"]),
                fingerprint=str(task["fingerprint"]),
                license=str(task.get("license", "unspecified")),
                role=str(task.get("role", "unspecified")),
                evidence=str(task.get("evidence", "unspecified")),
                exclude_columns=tuple(str(value) for value in task.get("exclude", [])),
                source_repository=str(task["source_repository"]) if "source_repository" in task else None,
                source_id=str(task["source_id"]) if "source_id" in task else None,
                split_fractions={
                    str(key): float(value)
                    for key, value in split.get("fractions", {}).items()
                }
                if "fractions" in split
                else None,
                order_key=str(split["order_key"]) if "order_key" in split else None,
                reference_task=str(split["reference_task"]) if "reference_task" in split else None,
                low_positive_override=bool(split.get("low_positive_override", False)),
            )
        )
    return tuple(out)


def load_model_registry(protocol_root: str | Path) -> tuple[ModelSpec, ...]:
    data = load_yaml(Path(protocol_root) / "configs" / "models.yaml")
    models = data.get("models")
    if not isinstance(models, list):
        raise ConfigError("models.yaml must contain a models list")
    out: list[ModelSpec] = []
    for model in models:
        model_id = str(model["id"])
        checkpoint = model.get("checkpoint") or {}
        out.append(
            ModelSpec(
                model_id=model_id,
                name=str(model["name"]),
                package=str(model["package"]),
                requested_version=str(model["requested_version"]),
                estimator=str(model["estimator"]),
                preprocessing_adapter=str(model["preprocessing_adapter"]),
                device_support=("cpu",) if model_id.startswith("C") else ("cpu", "cuda"),
                support_cap=int(model["support_cap"]) if "support_cap" in model else None,
                checkpoint_filename=checkpoint.get("filename"),
                checkpoint_sha256=checkpoint.get("sha256"),
            )
        )
    return tuple(out)


def load_policy_registry(protocol_root: str | Path) -> tuple[PolicySpec, ...]:
    data = load_yaml(Path(protocol_root) / "configs" / "policies.yaml")
    policies: list[PolicySpec] = []
    for control in data.get("controls", []):
        policies.append(
            PolicySpec(
                policy_id=str(control["id"]),
                name=str(control["name"]),
                formula=str(control["formula"]),
                deployable=False,
                correction_eligible=False,
                y_true_access=False,
                exact_propensity=True,
                role=str(control.get("role", "control")),
            )
        )
    for policy in data.get("primary_policies", []):
        policies.append(
            PolicySpec(
                policy_id=str(policy["id"]),
                name=str(policy["name"]),
                formula=str(policy["formula"]),
                deployable=True,
                correction_eligible=True,
                y_true_access=False,
                exact_propensity=bool(policy.get("exact_propensity", False)),
                role="primary",
            )
        )
    extensions = data.get("registered_extensions", {})
    for extension_id, extension in extensions.items():
        policies.append(
            PolicySpec(
                policy_id=str(extension_id),
                name=str(extension_id),
                formula="registered extension policy family",
                deployable=bool(extension.get("deployable", True)),
                correction_eligible=bool(extension.get("correction_eligible", True)),
                y_true_access=extension_id == "oracle_mnar",
                exact_propensity=extension_id not in {"deterministic_stress"},
                role="extension",
            )
        )
    return tuple(policies)


def load_metric_registry(protocol_root: str | Path) -> tuple[MetricSpec, ...]:
    data = load_yaml(Path(protocol_root) / "configs" / "metrics.yaml")
    metrics = data.get("metrics")
    if not isinstance(metrics, list):
        raise ConfigError("metrics.yaml must contain a metrics list")
    return tuple(
        MetricSpec(
            metric_id=str(metric["id"]),
            family=str(metric["family"]),
            direction=str(metric["direction"]),
            valid_range=_as_tuple_range(metric.get("range", "unspecified")),
            undefined_if=metric.get("undefined_if"),
        )
        for metric in metrics
    )


def load_correction_registry(protocol_root: str | Path) -> tuple[CorrectionSpec, ...]:
    data = load_yaml(Path(protocol_root) / "configs" / "corrections.yaml")
    methods = data.get("methods")
    if not isinstance(methods, list):
        raise ConfigError("corrections.yaml must contain a methods list")
    return tuple(
        CorrectionSpec(
            correction_id=str(method["id"]),
            definition=str(method["definition"]),
            eligible_policy_type="stochastic_positive_logged_propensity",
            y_true_as_feature_allowed=False,
            deployable_policy_required=True,
        )
        for method in methods
    )


def load_registries(protocol_root: str | Path) -> RegistryBundle:
    datasets = load_dataset_registry(protocol_root)
    models = load_model_registry(protocol_root)
    policies = load_policy_registry(protocol_root)
    metrics = load_metric_registry(protocol_root)
    corrections = load_correction_registry(protocol_root)
    return RegistryBundle(
        datasets=datasets,
        models=models,
        policies=policies,
        metrics=metrics,
        corrections=corrections,
        counts={
            "datasets": len(datasets),
            "models": len(models),
            "policies": len(policies),
            "metrics": len(metrics),
            "corrections": len(corrections),
            "task_split_cells": sum(d.split_repeats for d in datasets),
        },
    )
