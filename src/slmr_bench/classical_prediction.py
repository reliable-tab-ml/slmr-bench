from __future__ import annotations

from typing import Any

import pandas as pd


EXPECTED_VERSIONS = {
    "scikit-learn": "1.9.0",
    "lightgbm": "4.6.0",
    "xgboost": "3.3.0",
    "catboost": "1.2.10",
}


def split_feature_types(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric = [
        column
        for column in frame.columns
        if pd.api.types.is_numeric_dtype(frame[column])
    ]
    categorical = [column for column in frame.columns if column not in numeric]
    return numeric, categorical


def fit_predict_sklearn_like(
    model_id: str,
    seed: int,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_evaluation: pd.DataFrame,
    *,
    n_jobs: int = -1,
) -> tuple[list[float], dict[str, Any]]:
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        HistGradientBoostingClassifier,
        RandomForestClassifier,
    )
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

    if isinstance(n_jobs, bool) or not isinstance(n_jobs, int) or n_jobs == 0:
        raise ValueError("n_jobs must be a nonzero integer.")

    numeric, categorical = split_feature_types(x_train)
    parallel_model = model_id in {"C2", "C3", "C5", "C6"}
    if model_id == "C1":
        transformers: list[tuple[str, Any, list[str]]] = []
        if numeric:
            transformers.append(
                (
                    "num",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer()),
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
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore")),
                        ]
                    ),
                    categorical,
                )
            )
        estimator = LogisticRegression(max_iter=2000, random_state=seed)
    else:
        transformers = []
        if numeric:
            transformers.append(("num", SimpleImputer(), numeric))
        if categorical:
            transformers.append(
                (
                    "cat",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            (
                                "ordinal",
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
        if model_id == "C2":
            estimator = RandomForestClassifier(
                random_state=seed,
                n_jobs=n_jobs,
            )
        elif model_id == "C3":
            estimator = ExtraTreesClassifier(
                random_state=seed,
                n_jobs=n_jobs,
            )
        elif model_id == "C4":
            estimator = HistGradientBoostingClassifier(random_state=seed)
        elif model_id == "C5":
            from lightgbm import LGBMClassifier

            estimator = LGBMClassifier(
                random_state=seed,
                n_jobs=n_jobs,
                verbosity=-1,
            )
        elif model_id == "C6":
            from xgboost import XGBClassifier

            estimator = XGBClassifier(
                random_state=seed,
                n_jobs=n_jobs,
                eval_metric="logloss",
                verbosity=0,
            )
        else:
            raise ValueError(f"Unsupported sklearn-like model: {model_id}")

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=1.0,
    )
    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("estimator", estimator),
        ]
    )
    pipeline.fit(x_train, y_train)
    probabilities = pipeline.predict_proba(x_evaluation)
    feature_names = preprocessor.get_feature_names_out().astype(str).tolist()
    metadata = {
        "numeric_input_features": len(numeric),
        "categorical_input_features": len(categorical),
        "transformed_features": len(feature_names),
        "transformed_feature_names": feature_names,
        "requested_n_jobs": n_jobs if parallel_model else None,
    }
    scores = [
        float(row[1]) if len(row) > 1 else 0.0
        for row in probabilities
    ]
    return scores, metadata


def fit_predict_catboost(
    seed: int,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_evaluation: pd.DataFrame,
) -> tuple[list[float], dict[str, Any]]:
    from catboost import CatBoostClassifier

    numeric, categorical = split_feature_types(x_train)
    train_prepared = x_train.copy()
    evaluation_prepared = x_evaluation.copy()
    for column in numeric:
        median = train_prepared[column].median()
        train_prepared[column] = train_prepared[column].fillna(median)
        evaluation_prepared[column] = evaluation_prepared[column].fillna(median)
    for column in categorical:
        train_prepared[column] = (
            train_prepared[column].astype("string").fillna("__MISSING__")
        )
        evaluation_prepared[column] = (
            evaluation_prepared[column].astype("string").fillna("__MISSING__")
        )
    categorical_indices = [
        train_prepared.columns.get_loc(column) for column in categorical
    ]
    estimator = CatBoostClassifier(
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
    )
    estimator.fit(
        train_prepared,
        y_train,
        cat_features=categorical_indices,
    )
    probabilities = estimator.predict_proba(evaluation_prepared)
    metadata = {
        "numeric_input_features": len(numeric),
        "categorical_input_features": len(categorical),
        "transformed_features": len(train_prepared.columns),
        "transformed_feature_names": train_prepared.columns.astype(str).tolist(),
    }
    scores = [
        float(row[1]) if len(row) > 1 else 0.0
        for row in probabilities
    ]
    return scores, metadata


def fit_predict_classical(
    model_id: str,
    seed: int,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_evaluation: pd.DataFrame,
    *,
    n_jobs: int = -1,
) -> tuple[list[float], dict[str, Any]]:
    if model_id == "C7":
        return fit_predict_catboost(
            seed,
            x_train,
            y_train,
            x_evaluation,
        )
    return fit_predict_sklearn_like(
        model_id,
        seed,
        x_train,
        y_train,
        x_evaluation,
        n_jobs=n_jobs,
    )
