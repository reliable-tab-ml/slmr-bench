from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any
import yaml


class ConfigError(ValueError):
    """Raised when a benchmark configuration is invalid."""


DEFAULT_ENV_OVERRIDES = {
    "SLMR_BENCH_OUTPUT_ROOT": "output_root",
    "SLMR_BENCH_PROTOCOL_ROOT": "protocol_root",
    "SLMR_BENCH_DEVICE": "device",
}


@dataclass(frozen=True)
class ResolvedConfig:
    path: Path
    profile: str
    output_root: Path
    protocol_root: Path
    device: str
    seed: int
    table_id: str
    raw: dict[str, Any]
    env_overrides: dict[str, str]


def load_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"Config not found: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigError(f"Config root must be a mapping: {p}")
    return data


def _apply_env_overrides(data: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    merged = dict(data)
    applied: dict[str, str] = {}
    for env_name, key in DEFAULT_ENV_OVERRIDES.items():
        value = os.environ.get(env_name)
        if value:
            merged[key] = value
            applied[env_name] = key
    return merged, applied


def _resolve_path(value: str | Path, *, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def validate_demo_config(data: dict[str, Any]) -> None:
    required = {"profile", "output_root", "device", "protocol_root"}
    missing = sorted(required - data.keys())
    if missing:
        raise ConfigError(f"Missing required keys: {missing}")
    if data["profile"] != "demo_cpu":
        raise ConfigError("Stage 01 demo config must use profile demo_cpu")
    if data["device"] not in {"auto", "cpu", "cuda"}:
        raise ConfigError("device must be auto, cpu, or cuda")
    if "seed" in data and not isinstance(data["seed"], int):
        raise ConfigError("seed must be an integer")
    if "table_id" in data and not isinstance(data["table_id"], str):
        raise ConfigError("table_id must be a string")


def load_config(path: str | Path) -> ResolvedConfig:
    config_path = Path(path).resolve()
    data, env_overrides = _apply_env_overrides(load_yaml(config_path))
    validate_demo_config(data)
    base_dir = config_path.parent
    protocol_root = _resolve_path(data["protocol_root"], base_dir=base_dir)
    output_root = _resolve_path(data["output_root"], base_dir=base_dir)
    if not protocol_root.is_dir():
        raise ConfigError(f"Protocol root not found: {protocol_root}")
    return ResolvedConfig(
        path=config_path,
        profile=str(data["profile"]),
        output_root=output_root,
        protocol_root=protocol_root,
        device=str(data["device"]),
        seed=int(data.get("seed", 0)),
        table_id=str(data.get("table_id", "stage01_demo_summary")),
        raw=data,
        env_overrides=env_overrides,
    )
