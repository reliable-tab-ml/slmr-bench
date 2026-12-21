from __future__ import annotations

from typing import Protocol, Any


class DatasetAdapter(Protocol):
    task_id: str
    def materialize(self) -> Any: ...
    def build_splits(self) -> Any: ...


class ModelAdapter(Protocol):
    model_id: str
    def fit(self, x: Any, y: Any) -> "ModelAdapter": ...
    def predict_proba(self, x: Any) -> Any: ...


class PolicyAdapter(Protocol):
    policy_id: str
    deployable: bool
    correction_eligible: bool
    def propensities(self, scores: Any, budget: float) -> Any: ...
