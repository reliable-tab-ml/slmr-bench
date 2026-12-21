from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import ConfigError, load_yaml


@dataclass(frozen=True)
class ResultTableSchema:
    table_id: str
    grain: str
    columns: tuple[str, ...]


@dataclass(frozen=True)
class ResultSchemaRegistry:
    status_values: tuple[str, ...]
    common_keys: tuple[str, ...]
    tables: tuple[ResultTableSchema, ...]
    rq_outputs: dict[str, ResultTableSchema]

    def table(self, table_id: str) -> ResultTableSchema:
        for schema in self.tables:
            if schema.table_id == table_id:
                return schema
        if table_id in self.rq_outputs:
            return self.rq_outputs[table_id]
        raise KeyError(table_id)


def load_result_schema(protocol_root: str | Path) -> ResultSchemaRegistry:
    data = load_yaml(Path(protocol_root) / "configs" / "result_schema.yaml")
    tables = data.get("tables")
    rq_outputs = data.get("rq_outputs")
    if not isinstance(tables, dict) or not isinstance(rq_outputs, dict):
        raise ConfigError("result_schema.yaml must define tables and rq_outputs mappings")
    return ResultSchemaRegistry(
        status_values=tuple(str(v) for v in data.get("status_values", [])),
        common_keys=tuple(str(v) for v in data.get("common_keys", [])),
        tables=tuple(
            ResultTableSchema(table_id=table_id, grain=str(spec["grain"]), columns=tuple(spec["columns"]))
            for table_id, spec in sorted(tables.items())
        ),
        rq_outputs={
            rq_id: ResultTableSchema(
                table_id=str(spec["table"]),
                grain=f"{rq_id}_summary",
                columns=tuple(spec["columns"]),
            )
            for rq_id, spec in sorted(rq_outputs.items())
        },
    )


@dataclass(frozen=True)
class ModelRunIndexRow:
    status: str
    seed: int
    package_version: str
    config_hash: str
    checkpoint_id: str | None
    checkpoint_sha256: str | None
    support_n: int | None
    prediction_n: int | None
    runtime_s: float | None
    peak_memory_mb: float | None
    prediction_sha256: str | None


@dataclass(frozen=True)
class MaskIndexRow:
    mask_seed: int
    expected_budget: float
    realized_budget: float
    selected_n: int
    observed_positive_n: int
    observed_negative_n: int
    propensity_sha256: str
    mask_sha256: str
    policy_score_generator: str
    is_logical_alias: bool
    alias_source_mask_id: str | None


@dataclass(frozen=True)
class MetricLongRow:
    reference_value: float | None
    observed_value: float | None
    signed_distortion: float | None
    absolute_distortion: float | None
    valid: bool
    undefined_reason: str | None
