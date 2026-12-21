"""Isolated extension runner for binary tabular experiments.

Extension IDs, seeds, inputs, and outputs are intentionally separate from the
submitted-paper namespace. The implemented extension modules add binary
tabular datasets and classical probability models. They may use the existing
registered policy families and experiment parameters without changing a paper
result. This runner does not implement independent acquisition-rule,
correction-estimator, or drift-detector extension modules.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any
import hashlib
import importlib
import json
import math
import time
import zipfile

import numpy as np
import pandas as pd
import yaml

from .hardware import ResourceMonitor, final_resource_report
from .io import atomic_write_json, atomic_write_parquet
from .stage04 import policy_propensity_custom
from .stage05 import (
    _best_validation_threshold,
    _metric_result,
    direction_adjusted_distortion,
)


PAPER_BUDGETS = {0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 1.00}
PAPER_COST_RATIOS = {1, 5, 10, 20}
ALLOWED_METRICS = {
    "auprc",
    "auroc",
    "recall",
    "precision",
    "specificity",
    "f1",
    "balanced_accuracy",
    "mcc",
    "brier",
    "ece10",
    "log_loss",
    "missed_detection_rate",
    "false_alarm_rate",
}
ALLOWED_ESTIMATOR_PREFIXES = (
    "sklearn.",
    "lightgbm.",
    "xgboost.",
    "catboost.",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _seed(*parts: Any) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") & 0x7FFFFFFF


def load_extension_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).resolve()
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Extension configuration must be a YAML object.")
    data["_config_path"] = str(config_path)
    return data


def validate_extension_config(
    config_or_path: dict[str, Any] | str | Path,
) -> dict[str, Any]:
    config = (
        config_or_path
        if isinstance(config_or_path, dict)
        else load_extension_config(config_or_path)
    )
    failures: list[str] = []
    warnings: list[str] = []
    if str(config.get("schema_version")) != "1.0":
        failures.append("schema_version_must_be_1.0")
    extension_id = str(config.get("extension_id", ""))
    if not extension_id.startswith("EXT-"):
        failures.append("extension_id_must_start_with_EXT-")
    if config.get("namespace") != "extension":
        failures.append("namespace_must_be_extension")

    dataset = config.get("dataset", {})
    task_id = str(dataset.get("task_id", ""))
    if not task_id.startswith("EXT-"):
        failures.append("dataset_task_id_must_start_with_EXT-")
    if dataset.get("target_type") != "binary_classification":
        failures.append("only_binary_classification_is_supported")

    source = dataset.get("source", {})
    if not source.get("url") or not source.get("filename"):
        failures.append("dataset_source_url_and_filename_are_required")
    if not source.get("sha256"):
        warnings.append(
            "source checksum is not predeclared; the first validation creates "
            "an observed source lock that must be reviewed before release"
        )

    models = config.get("models", [])
    model_ids = [str(model.get("id", "")) for model in models]
    if len(models) < 2:
        failures.append("at_least_two_models_are_required_for_decision_regret")
    if any(not model_id.startswith("EXT-") for model_id in model_ids):
        failures.append("all_extension_model_ids_must_start_with_EXT-")
    if len(model_ids) != len(set(model_ids)):
        failures.append("duplicate_model_id")
    if not any(bool(model.get("new_model")) for model in models):
        failures.append("at_least_one_model_must_be_marked_new_model")
    for model in models:
        estimator = str(model.get("estimator", ""))
        if not estimator.startswith(ALLOWED_ESTIMATOR_PREFIXES):
            failures.append(
                f"unsupported_estimator_namespace:{model.get('id')}"
            )
        source = model.get("source")
        input_mode = str(
            model.get(
                "input_mode",
                "manual_file" if source is not None else "train_from_scratch",
            )
        )
        if input_mode not in {"train_from_scratch", "manual_file"}:
            failures.append(
                f"unsupported_model_input_mode:{model.get('id')}"
            )
        if source is None and input_mode != "train_from_scratch":
            failures.append(
                f"manual_model_input_requires_source:{model.get('id')}"
            )
        if source is not None and input_mode != "manual_file":
            failures.append(
                f"model_source_requires_manual_file_mode:{model.get('id')}"
            )
        if source is not None:
            if not isinstance(source, dict):
                failures.append(
                    f"model_source_must_be_an_object:{model.get('id')}"
                )
            else:
                required = {
                    "filename",
                    "sha256",
                    "constructor_parameter",
                }
                missing = sorted(
                    key for key in required if not source.get(key)
                )
                if missing:
                    failures.append(
                        "manual_model_source_fields_missing:"
                        f"{model.get('id')}:{missing}"
                    )

    policies = config.get("policies", [])
    policy_ids = [str(policy.get("id", "")) for policy in policies]
    if any(not policy_id.startswith("EXT-") for policy_id in policy_ids):
        failures.append("all_extension_policy_ids_must_start_with_EXT-")
    bases = {str(policy.get("base_policy")) for policy in policies}
    if "P1" not in bases:
        failures.append("same_budget_random_P1_policy_is_required")
    if not bases <= {"P1", "P2", "P3", "P4", "P5"}:
        failures.append("unsupported_base_policy")

    budgets = [float(value) for value in config.get("budgets", [])]
    if not budgets or any(not 0.0 < value <= 1.0 for value in budgets):
        failures.append("budgets_must_be_in_open_closed_interval_0_1")
    if budgets and all(value in PAPER_BUDGETS for value in budgets):
        warnings.append("no new budget value is exercised")
    repeats = int(config.get("mask_repeats", 0))
    if repeats <= 0 or repeats > 1000:
        failures.append("mask_repeats_must_be_between_1_and_1000")

    cost_ratio = int(config.get("cost_ratio", 0))
    if cost_ratio <= 0:
        failures.append("cost_ratio_must_be_positive")
    if cost_ratio in PAPER_COST_RATIOS:
        warnings.append("the configured cost ratio is already in the paper")
    metrics = [str(value) for value in config.get("metrics", [])]
    invalid_metrics = sorted(set(metrics) - ALLOWED_METRICS)
    if invalid_metrics:
        failures.append(f"unsupported_metrics:{invalid_metrics}")
    if "auprc" not in metrics:
        failures.append("auprc_is_required_for_model_selection_regret")

    return {
        "status": "PASS" if not failures else "FAIL",
        "extension_id": extension_id,
        "dataset_task_id": task_id,
        "counts": {
            "models": len(models),
            "policies": len(policies),
            "budgets": len(budgets),
            "mask_repeats": repeats,
            "metrics": len(metrics),
        },
        "paper_namespace_immutable": True,
        "failures": failures,
        "warnings": warnings,
    }


def plan_extension(
    config_or_path: dict[str, Any] | str | Path,
) -> dict[str, Any]:
    config = (
        config_or_path
        if isinstance(config_or_path, dict)
        else load_extension_config(config_or_path)
    )
    validation = validate_extension_config(config)
    if validation["status"] != "PASS":
        return validation
    model_count = len(config["models"])
    policy_count = len(config["policies"])
    budget_count = len(config["budgets"])
    repeats = int(config["mask_repeats"])
    metric_count = len(config["metrics"]) + 1
    return {
        "status": "PASS",
        "extension_id": config["extension_id"],
        "namespace": "extension",
        "paper_result_ids_modified": 0,
        "input_policy": {
            "dataset_download": "manual",
            "model_download": "manual_when_source_is_declared",
            "trained_from_scratch_models_need_no_model_file": True,
            "required_cli_roots": [
                "--data-root",
                "--model-root",
                "--run-root",
            ],
        },
        "execution": {
            "dataset_splits": 1,
            "model_fits": model_count,
            "logical_masks": policy_count * budget_count * repeats,
            "metric_rows": (
                model_count
                * policy_count
                * budget_count
                * repeats
                * metric_count
            ),
            "model_decision_rows": policy_count * budget_count * repeats,
            "threshold_decision_rows": (
                model_count * policy_count * budget_count * repeats
            ),
        },
        "new_axes": {
            "dataset": config["dataset"]["task_id"],
            "models": [
                model["id"]
                for model in config["models"]
                if model.get("new_model")
            ],
            "budgets": [
                float(value)
                for value in config["budgets"]
                if float(value) not in PAPER_BUDGETS
            ],
            "cost_ratio": (
                int(config["cost_ratio"])
                if int(config["cost_ratio"]) not in PAPER_COST_RATIOS
                else None
            ),
            "policy_parameters": {
                policy["id"]: {
                    "alpha": policy.get("alpha", 1.0),
                    "hybrid_lambda": policy.get("hybrid_lambda", 0.5),
                }
                for policy in config["policies"]
            },
        },
        "warnings": validation["warnings"],
    }


def _obtain_source(
    config: dict[str, Any],
    data_root: Path,
) -> tuple[Path, dict[str, Any]]:
    dataset = config["dataset"]
    source = dataset["source"]
    download_root = data_root / dataset["task_id"] / "downloads"
    download_root.mkdir(parents=True, exist_ok=True)
    target = download_root / str(source["filename"])
    if not target.is_file():
        raise FileNotFoundError(
            "Manual extension dataset is missing. Download "
            f"{source['filename']} from the declared provider and place it "
            f"at {target}"
        )
    actual_hash = _sha256_file(target)
    expected_hash = source.get("sha256")
    if expected_hash and actual_hash != str(expected_hash):
        raise ValueError(
            "Extension source checksum mismatch: "
            f"expected {expected_hash}, got {actual_hash}"
        )
    lock = {
        "schema_version": "1.0",
        "extension_id": config["extension_id"],
        "task_id": dataset["task_id"],
        "url": source["url"],
        "filename": source["filename"],
        "path": str(target),
        "bytes": target.stat().st_size,
        "sha256": actual_hash,
        "input_mode": "manual_file",
        "automatic_download_attempted": False,
        "predeclared_checksum": bool(expected_hash),
        "release_lock_status": (
            "LOCKED" if expected_hash else "OBSERVED_REVIEW_REQUIRED"
        ),
    }
    return target, lock


def _resolve_model_inputs(
    config: dict[str, Any],
    model_root: Path,
) -> tuple[dict[str, Path], dict[str, Any]]:
    extension_root = model_root / str(config["extension_id"])
    extension_root.mkdir(parents=True, exist_ok=True)
    resolved: dict[str, Path] = {}
    rows: list[dict[str, Any]] = []
    for model in config["models"]:
        model_id = str(model["id"])
        source = model.get("source")
        if not source:
            rows.append(
                {
                    "model_id": model_id,
                    "input_mode": str(
                        model.get("input_mode", "train_from_scratch")
                    ),
                    "manual_file_required": False,
                    "automatic_download_attempted": False,
                    "status": "NOT_REQUIRED",
                }
            )
            continue
        filename = str(source["filename"])
        path = extension_root / model_id / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            raise FileNotFoundError(
                "Manual extension model input is missing. Download "
                f"{filename} from the provider declared for {model_id} and "
                f"place it at {path}"
            )
        actual_hash = _sha256_file(path)
        expected_hash = str(source["sha256"])
        if actual_hash != expected_hash:
            raise ValueError(
                f"Extension model checksum mismatch for {model_id}: "
                f"expected {expected_hash}, got {actual_hash}"
            )
        resolved[model_id] = path
        rows.append(
            {
                "model_id": model_id,
                "input_mode": "manual_file",
                "manual_file_required": True,
                "automatic_download_attempted": False,
                "filename": filename,
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": actual_hash,
                "constructor_parameter": source["constructor_parameter"],
                "status": "LOCKED",
            }
        )
    return resolved, {
        "schema_version": "1.0",
        "extension_id": config["extension_id"],
        "model_root": str(model_root),
        "automatic_downloads": False,
        "models": rows,
    }


def _read_dataset(config: dict[str, Any], source_path: Path) -> pd.DataFrame:
    dataset = config["dataset"]
    source = dataset["source"]
    member = str(source.get("archive_member", ""))
    if source_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(source_path) as archive:
            candidates = [
                name
                for name in archive.namelist()
                if name.replace("\\", "/").endswith(member)
            ]
            if len(candidates) != 1:
                raise ValueError(
                    f"Expected one archive member ending with {member}, got {candidates}"
                )
            raw = archive.read(candidates[0])
        frame = pd.read_csv(BytesIO(raw), header=None)
    else:
        frame = pd.read_csv(source_path, header=None)
    columns = [str(value) for value in dataset["columns"]]
    if len(frame.columns) != len(columns):
        raise ValueError(
            f"Dataset column count mismatch: {len(frame.columns)} != {len(columns)}"
        )
    frame.columns = columns
    target = str(dataset["target_column"])
    frame[target] = pd.to_numeric(frame[target], errors="raise").astype("int8")
    if set(frame[target].unique()) != {0, 1}:
        raise ValueError("Extension target must contain exactly binary labels 0 and 1.")
    expected = dataset.get("expected", {})
    if expected.get("rows") is not None and len(frame) != int(expected["rows"]):
        raise ValueError(
            f"Dataset row count mismatch: {len(frame)} != {expected['rows']}"
        )
    if expected.get("positive_rows") is not None:
        positives = int(frame[target].sum())
        if positives != int(expected["positive_rows"]):
            raise ValueError(
                f"Dataset positive count mismatch: {positives} != "
                f"{expected['positive_rows']}"
            )
    if frame.drop(columns=[target]).isna().any().any() and not dataset.get(
        "allow_missing",
        False,
    ):
        raise ValueError("Unexpected missing feature values.")
    return frame


def _split_dataset(
    frame: pd.DataFrame,
    target: str,
    seed: int,
) -> dict[str, np.ndarray]:
    from sklearn.model_selection import train_test_split

    indices = np.arange(len(frame))
    labels = frame[target].to_numpy(dtype=np.int8)
    train, remainder = train_test_split(
        indices,
        test_size=0.40,
        random_state=seed,
        stratify=labels,
    )
    validation, evaluation = train_test_split(
        remainder,
        test_size=0.50,
        random_state=seed + 1,
        stratify=labels[remainder],
    )
    return {
        "train": np.sort(train),
        "validation": np.sort(validation),
        "evaluation": np.sort(evaluation),
    }


def _build_model(
    model: dict[str, Any],
    x_train: pd.DataFrame,
    seed: int,
    model_input: Path | None = None,
) -> Any:
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

    estimator_path = str(model["estimator"])
    module_name, class_name = estimator_path.rsplit(".", 1)
    if not module_name.startswith(ALLOWED_ESTIMATOR_PREFIXES):
        raise ValueError(f"Unsupported estimator namespace: {estimator_path}")
    estimator_class = getattr(importlib.import_module(module_name), class_name)
    parameters = dict(model.get("parameters", {}))
    if model_input is not None:
        parameter = str(model["source"]["constructor_parameter"])
        if parameter in parameters:
            raise ValueError(
                f"Model input parameter is already configured: {parameter}"
            )
        parameters[parameter] = str(model_input)
    if "random_state" in estimator_class().get_params() and "random_state" not in parameters:
        parameters["random_state"] = seed
    estimator = estimator_class(**parameters)

    numeric = [
        column
        for column in x_train.columns
        if pd.api.types.is_numeric_dtype(x_train[column])
    ]
    categorical = [
        column for column in x_train.columns if column not in numeric
    ]
    preprocessing = str(model.get("preprocessing", "tree_encoded"))
    transformers: list[tuple[str, Any, list[str]]] = []
    if preprocessing == "linear_sparse":
        if numeric:
            transformers.append(
                (
                    "num",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="mean")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    numeric,
                )
            )
        if categorical:
            transformers.append(
                (
                    "cat",
                    Pipeline(
                        [
                            (
                                "imputer",
                                SimpleImputer(strategy="most_frequent"),
                            ),
                            (
                                "encoder",
                                OneHotEncoder(handle_unknown="ignore"),
                            ),
                        ]
                    ),
                    categorical,
                )
            )
        sparse_threshold = 1.0
    elif preprocessing == "tree_encoded":
        if numeric:
            transformers.append(
                ("num", SimpleImputer(strategy="mean"), numeric)
            )
        if categorical:
            transformers.append(
                (
                    "cat",
                    Pipeline(
                        [
                            (
                                "imputer",
                                SimpleImputer(strategy="most_frequent"),
                            ),
                            (
                                "encoder",
                                OrdinalEncoder(
                                    handle_unknown="use_encoded_value",
                                    unknown_value=-1,
                                ),
                            ),
                        ]
                    ),
                    categorical,
                )
            )
        sparse_threshold = 0.0
    else:
        raise ValueError(
            f"Unsupported extension preprocessing: {preprocessing}"
        )
    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=sparse_threshold,
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("estimator", estimator),
        ]
    )


def _metric_direction(metric_id: str) -> str:
    if metric_id in {
        "brier",
        "ece10",
        "log_loss",
        "missed_detection_rate",
        "false_alarm_rate",
    }:
        return "lower"
    return "higher"


def _execute_extension(
    config: dict[str, Any],
    run_root: Path,
    data_root: Path,
    model_root: Path,
) -> dict[str, Any]:
    source_path, source_lock = _obtain_source(
        config,
        data_root,
    )
    atomic_write_json(run_root / "source_lock.json", source_lock)
    model_inputs, model_input_lock = _resolve_model_inputs(
        config,
        model_root,
    )
    atomic_write_json(
        run_root / "model_input_lock.json",
        model_input_lock,
    )
    frame = _read_dataset(config, source_path)
    dataset = config["dataset"]
    target = str(dataset["target_column"])
    features = frame.drop(columns=[target])
    labels = frame[target]
    split_seed = int(config.get("seed", 12012026))
    splits = _split_dataset(frame, target, split_seed)
    x_train = features.iloc[splits["train"]].reset_index(drop=True)
    y_train = labels.iloc[splits["train"]].reset_index(drop=True)
    x_validation = features.iloc[splits["validation"]].reset_index(drop=True)
    y_validation = labels.iloc[splits["validation"]].to_numpy(dtype=np.int8)
    x_evaluation = features.iloc[splits["evaluation"]].reset_index(drop=True)
    y_evaluation = labels.iloc[splits["evaluation"]].to_numpy(dtype=np.int8)

    split_rows = []
    for name, indices in splits.items():
        values = labels.iloc[indices]
        split_rows.append(
            {
                "extension_id": config["extension_id"],
                "task_id": dataset["task_id"],
                "partition": name,
                "rows": len(indices),
                "positive_rows": int(values.sum()),
                "negative_rows": int(len(values) - values.sum()),
            }
        )

    prediction_scores: dict[str, dict[str, np.ndarray]] = {}
    model_rows: list[dict[str, Any]] = []
    cost_ratio = int(config["cost_ratio"])
    for model in config["models"]:
        model_seed = _seed(config["extension_id"], model["id"], split_seed)
        pipeline = _build_model(
            model,
            x_train,
            model_seed,
            model_inputs.get(str(model["id"])),
        )
        started = time.perf_counter()
        pipeline.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - started
        validation_scores = pipeline.predict_proba(x_validation)[:, 1].astype(
            np.float64
        )
        evaluation_scores = pipeline.predict_proba(x_evaluation)[:, 1].astype(
            np.float64
        )
        if (
            not np.isfinite(validation_scores).all()
            or not np.isfinite(evaluation_scores).all()
            or np.any((evaluation_scores < 0.0) | (evaluation_scores > 1.0))
        ):
            raise ValueError(f"Invalid probability output: {model['id']}")
        threshold_info = _best_validation_threshold(
            y_validation,
            validation_scores,
            cost_ratio=cost_ratio,
        )
        prediction_scores[model["id"]] = {
            "validation": validation_scores,
            "evaluation": evaluation_scores,
            "threshold": float(threshold_info["deployment_threshold"]),
        }
        model_rows.append(
            {
                "extension_id": config["extension_id"],
                "task_id": dataset["task_id"],
                "model_id": model["id"],
                "new_model": bool(model.get("new_model")),
                "estimator": model["estimator"],
                "fit_status": "complete",
                "fit_seconds": fit_seconds,
                "validation_rows": len(validation_scores),
                "evaluation_rows": len(evaluation_scores),
                "deployment_threshold": threshold_info[
                    "deployment_threshold"
                ],
                "threshold_cost_ratio": cost_ratio,
            }
        )

    generator_id = str(config["policy_score_generator"])
    if generator_id not in prediction_scores:
        raise ValueError(
            f"Policy score generator is not a registered extension model: {generator_id}"
        )
    generator_scores = prediction_scores[generator_id]["evaluation"]

    metric_ids = list(dict.fromkeys([*config["metrics"], f"cost_utility_{cost_ratio}"]))
    reference: dict[tuple[str, str], float | None] = {}
    for model_id, values in prediction_scores.items():
        for metric_id in metric_ids:
            value, _ = _metric_result(
                metric_id,
                y_evaluation,
                values["evaluation"],
                threshold=float(values["threshold"]),
            )
            reference[(model_id, metric_id)] = value

    metric_rows: list[dict[str, Any]] = []
    decision_rows: list[dict[str, Any]] = []
    random_distortion: dict[tuple[float, int, str, str], float | None] = {}
    policies = sorted(
        config["policies"],
        key=lambda row: (str(row["base_policy"]) != "P1", str(row["id"])),
    )
    for policy in policies:
        base_policy = str(policy["base_policy"])
        for budget_value in config["budgets"]:
            budget = float(budget_value)
            propensity = policy_propensity_custom(
                base_policy,
                generator_scores,
                budget,
                epsilon=float(policy.get("epsilon", 0.0001)),
                alpha=float(policy.get("alpha", 1.0)),
                hybrid_lambda=float(policy.get("hybrid_lambda", 0.5)),
            )
            for repeat in range(int(config["mask_repeats"])):
                mask_seed = _seed(
                    config["extension_id"],
                    policy["id"],
                    budget,
                    repeat,
                )
                rng = np.random.default_rng(mask_seed)
                selected = rng.random(len(propensity)) < propensity
                observed_y = y_evaluation[selected]

                observed_auprc: dict[str, float] = {}
                for model_id, values in prediction_scores.items():
                    threshold = float(values["threshold"])
                    scores = values["evaluation"]
                    observed_scores = scores[selected]
                    for metric_id in metric_ids:
                        observed, reason = _metric_result(
                            metric_id,
                            observed_y,
                            observed_scores,
                            threshold=threshold,
                        )
                        direction = _metric_direction(metric_id)
                        signed = direction_adjusted_distortion(
                            observed,
                            reference[(model_id, metric_id)],
                            direction,
                        )
                        absolute = abs(signed) if signed is not None else None
                        random_key = (
                            budget,
                            repeat,
                            model_id,
                            metric_id,
                        )
                        if base_policy == "P1":
                            random_distortion[random_key] = absolute
                        comparator = random_distortion.get(random_key)
                        metric_rows.append(
                            {
                                "extension_id": config["extension_id"],
                                "task_id": dataset["task_id"],
                                "model_id": model_id,
                                "policy_id": policy["id"],
                                "base_policy": base_policy,
                                "budget": budget,
                                "mask_repeat": repeat,
                                "mask_seed": mask_seed,
                                "metric_id": metric_id,
                                "metric_direction": direction,
                                "reference_value": reference[
                                    (model_id, metric_id)
                                ],
                                "observed_value": observed,
                                "signed_distortion": signed,
                                "absolute_distortion": absolute,
                                "same_budget_excess_distortion": (
                                    absolute - comparator
                                    if absolute is not None
                                    and comparator is not None
                                    and base_policy != "P1"
                                    else (
                                        0.0
                                        if base_policy == "P1"
                                        and absolute is not None
                                        else None
                                    )
                                ),
                                "valid": reason is None,
                                "undefined_reason": reason,
                                "selected_rows": int(selected.sum()),
                                "observed_positive_rows": int(
                                    observed_y.sum()
                                ),
                                "observed_negative_rows": int(
                                    len(observed_y) - observed_y.sum()
                                ),
                                "expected_budget": float(propensity.mean()),
                                "realized_budget": float(selected.mean()),
                            }
                        )
                        if metric_id == "auprc" and observed is not None:
                            observed_auprc[model_id] = float(observed)

                    reference_threshold = _best_validation_threshold(
                        y_evaluation,
                        scores,
                        cost_ratio=cost_ratio,
                    )
                    if len(observed_y):
                        observed_threshold = _best_validation_threshold(
                            observed_y,
                            observed_scores,
                            cost_ratio=cost_ratio,
                        )
                        selected_threshold = float(
                            observed_threshold["deployment_threshold"]
                        )
                        selected_utility, utility_reason = _metric_result(
                            f"cost_utility_{cost_ratio}",
                            y_evaluation,
                            scores,
                            threshold=selected_threshold,
                        )
                        reference_utility = reference_threshold[
                            "validation_utility"
                        ]
                        threshold_regret = (
                            float(reference_utility - selected_utility)
                            if reference_utility is not None
                            and selected_utility is not None
                            else None
                        )
                    else:
                        selected_threshold = None
                        selected_utility = None
                        utility_reason = "empty_observed_support"
                        reference_utility = reference_threshold[
                            "validation_utility"
                        ]
                        threshold_regret = None
                    decision_rows.append(
                        {
                            "extension_id": config["extension_id"],
                            "task_id": dataset["task_id"],
                            "decision_type": "classification_threshold",
                            "model_id": model_id,
                            "policy_id": policy["id"],
                            "budget": budget,
                            "mask_repeat": repeat,
                            "cost_ratio": cost_ratio,
                            "selected_threshold": selected_threshold,
                            "reference_threshold": reference_threshold[
                                "deployment_threshold"
                            ],
                            "reference_utility": reference_utility,
                            "selected_utility_on_full_evaluation": selected_utility,
                            "regret": threshold_regret,
                            "valid": threshold_regret is not None,
                            "undefined_reason": utility_reason,
                        }
                    )

                reference_auprc = {
                    model_id: reference[(model_id, "auprc")]
                    for model_id in prediction_scores
                    if reference[(model_id, "auprc")] is not None
                }
                if reference_auprc and observed_auprc:
                    reference_winner = min(
                        reference_auprc,
                        key=lambda key: (-reference_auprc[key], key),
                    )
                    observed_winner = min(
                        observed_auprc,
                        key=lambda key: (-observed_auprc[key], key),
                    )
                    regret = (
                        reference_auprc[reference_winner]
                        - reference_auprc[observed_winner]
                    )
                    invalid_reason = None
                else:
                    reference_winner = None
                    observed_winner = None
                    regret = None
                    invalid_reason = "no_valid_model_ranking"
                decision_rows.append(
                    {
                        "extension_id": config["extension_id"],
                        "task_id": dataset["task_id"],
                        "decision_type": "model_selection",
                        "model_id": None,
                        "policy_id": policy["id"],
                        "budget": budget,
                        "mask_repeat": repeat,
                        "cost_ratio": None,
                        "selected_model_id": observed_winner,
                        "reference_model_id": reference_winner,
                        "regret": regret,
                        "valid": regret is not None,
                        "undefined_reason": invalid_reason,
                    }
                )

    output_root = run_root / "extension_outputs"
    output_root.mkdir(parents=True, exist_ok=True)
    split_frame = pd.DataFrame(split_rows)
    model_frame = pd.DataFrame(model_rows)
    metric_frame = pd.DataFrame(metric_rows)
    decision_frame = pd.DataFrame(decision_rows)
    for name, output in {
        "dataset_and_split_summary": split_frame,
        "model_coverage": model_frame,
        "metric_cells": metric_frame,
        "decision_cells": decision_frame,
    }.items():
        output.to_csv(
            output_root / f"{name}.csv",
            index=False,
            lineterminator="\n",
        )
        atomic_write_parquet(output_root / f"{name}.parquet", output)

    distortion_summary = (
        metric_frame.groupby(
            ["policy_id", "base_policy", "budget", "metric_id"],
            dropna=False,
        )
        .agg(
            rows=("metric_id", "size"),
            valid_rate=("valid", "mean"),
            mean_absolute_distortion=("absolute_distortion", "mean"),
            mean_signed_distortion=("signed_distortion", "mean"),
            mean_excess_distortion=(
                "same_budget_excess_distortion",
                "mean",
            ),
            mean_selected_rows=("selected_rows", "mean"),
            mean_realized_budget=("realized_budget", "mean"),
        )
        .reset_index()
    )
    decision_summary = (
        decision_frame.groupby(
            ["decision_type", "policy_id", "budget"],
            dropna=False,
        )
        .agg(
            rows=("decision_type", "size"),
            valid_rate=("valid", "mean"),
            mean_regret=("regret", "mean"),
            maximum_regret=("regret", "max"),
        )
        .reset_index()
    )
    distortion_summary.to_csv(
        output_root / "distortion_by_policy_budget.csv",
        index=False,
        lineterminator="\n",
    )
    decision_summary.to_csv(
        output_root / "model_and_threshold_regret.csv",
        index=False,
        lineterminator="\n",
    )
    atomic_write_parquet(
        output_root / "distortion_by_policy_budget.parquet",
        distortion_summary,
    )
    atomic_write_parquet(
        output_root / "model_and_threshold_regret.parquet",
        decision_summary,
    )
    return {
        "source_lock": source_lock,
        "model_input_lock": model_input_lock,
        "counts": {
            "dataset_rows": len(frame),
            "models": len(model_frame),
            "metric_rows": len(metric_frame),
            "decision_rows": len(decision_frame),
            "distortion_summary_rows": len(distortion_summary),
            "decision_summary_rows": len(decision_summary),
        },
        "outputs": {
            "root": str(output_root),
            "dataset_and_split_summary": str(
                output_root / "dataset_and_split_summary.csv"
            ),
            "model_coverage": str(output_root / "model_coverage.csv"),
            "distortion_by_policy_budget": str(
                output_root / "distortion_by_policy_budget.csv"
            ),
            "model_and_threshold_regret": str(
                output_root / "model_and_threshold_regret.csv"
            ),
        },
    }


def run_extension(
    config_path: str | Path,
    *,
    run_root: str | Path,
    data_root: str | Path,
    model_root: str | Path,
) -> dict[str, Any]:
    config = load_extension_config(config_path)
    validation = validate_extension_config(config)
    root = Path(run_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    resolved = {
        key: value for key, value in config.items() if not key.startswith("_")
    }
    atomic_write_json(root / "extension_config.resolved.json", resolved)
    plan = plan_extension(config)
    atomic_write_json(root / "extension_plan.json", plan)
    if validation["status"] != "PASS":
        report = {
            "status": "FAIL",
            "extension_id": config.get("extension_id"),
            "validation": validation,
            "paper_namespace_immutable": True,
        }
        atomic_write_json(root / "extension_verification.json", report)
        return report
    cache = Path(data_root).resolve()
    models = Path(model_root).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    input_policy = {
        "schema_version": "1.0",
        "mode": "extension",
        "data_root": str(cache),
        "model_root": str(models),
        "automatic_dataset_downloads": False,
        "automatic_model_downloads": False,
        "dataset_destination": str(
            cache
            / str(config["dataset"]["task_id"])
            / "downloads"
            / str(config["dataset"]["source"]["filename"])
        ),
        "model_destination_pattern": str(
            models
            / str(config["extension_id"])
            / "<model-id>"
            / "<filename>"
        ),
    }
    atomic_write_json(root / "extension_input_policy.json", input_policy)
    monitor: ResourceMonitor | None = None
    try:
        with ResourceMonitor(root) as monitor:
            result = _execute_extension(
                config,
                root,
                cache,
                models,
            )
        stage_resources = monitor.summary()
        resources = final_resource_report(
            root,
            [
                {
                    "name": "extension_execution",
                    "status": "PASS",
                    "resources": stage_resources,
                }
            ],
        )
        atomic_write_json(root / "resource_report.json", resources)
        source_locked = (
            result["source_lock"]["release_lock_status"] == "LOCKED"
        )
        report = {
            "status": "PASS",
            "extension_id": config["extension_id"],
            "namespace": "extension",
            "paper_namespace_immutable": True,
            "paper_result_ids_modified": 0,
            "input_policy": input_policy,
            "source_release_locked": source_locked,
            "release_eligible": source_locked,
            "validation": validation,
            "plan": plan,
            "counts": result["counts"],
            "outputs": {
                **result["outputs"],
                "resources": str(root / "resource_report.json"),
                "source_lock": str(root / "source_lock.json"),
                "model_input_lock": str(root / "model_input_lock.json"),
                "input_policy": str(root / "extension_input_policy.json"),
            },
            "resources": resources,
            "warnings": (
                []
                if source_locked
                else [
                    "The observed source checksum must be copied into the "
                    "extension config and independently rerun before release."
                ]
            ),
        }
    except Exception as exc:
        input_required = isinstance(exc, FileNotFoundError)
        report = {
            "status": "INPUT_REQUIRED" if input_required else "FAIL",
            "extension_id": config.get("extension_id"),
            "namespace": "extension",
            "paper_namespace_immutable": True,
            "paper_result_ids_modified": 0,
            "error": f"{type(exc).__name__}: {exc}",
            "validation": validation,
            "input_policy": input_policy,
        }
        if monitor is not None:
            stage_resources = monitor.summary()
            resources = final_resource_report(
                root,
                [
                    {
                        "name": "extension_execution",
                        "status": (
                            "INPUT_REQUIRED"
                            if input_required
                            else "FAIL"
                        ),
                        "resources": stage_resources,
                    }
                ],
            )
            atomic_write_json(root / "resource_report.json", resources)
            report["resources"] = resources
    atomic_write_json(root / "extension_verification.json", report)
    return report


def summarize_extension(run_root: str | Path) -> dict[str, Any]:
    root = Path(run_root).resolve()
    report_path = root / "extension_verification.json"
    if not report_path.is_file():
        return {
            "status": "FAIL",
            "error": f"Missing extension verification report: {report_path}",
        }
    return json.loads(report_path.read_text(encoding="utf-8"))
