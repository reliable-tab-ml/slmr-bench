from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ResourceConfig:
    cpu_workers: int
    classical_n_jobs: int
    gpu_devices: tuple[str, ...]
    prediction_batch_size: int
    prediction_scheduler: str


def _positive_int(value: str, default: int) -> int:
    if value.strip().lower() == "auto":
        return default
    parsed = int(value)
    if parsed <= 0:
        raise ValueError("resource value must be positive")
    return parsed


def _n_jobs(value: str, default: int) -> int:
    if value.strip().lower() == "auto":
        return default
    parsed = int(value)
    if parsed == 0:
        raise ValueError("classical_n_jobs must be nonzero")
    return parsed


def _detected_gpus() -> tuple[str, ...]:
    try:
        import torch
        if torch.cuda.is_available():
            return tuple(f"cuda:{index}" for index in range(torch.cuda.device_count()))
    except Exception:
        pass
    return ()


def _prediction_scheduler(value: str) -> str:
    parsed = value.strip().lower().replace("_", "-")
    aliases = {
        "canonical": "canonical",
        "submitted": "canonical",
        "accelerated": "accelerated",
        "parallel": "accelerated",
    }
    if parsed not in aliases:
        raise ValueError(
            "prediction_scheduler must be canonical or accelerated"
        )
    return aliases[parsed]


def load_resources(config_path: Path | None = None) -> ResourceConfig:
    configured = {}
    if config_path is not None:
        configured = json.loads(Path(config_path).read_text(encoding="utf-8"))
    available_cpus = max(1, os.cpu_count() or 1)
    cpu_text = os.getenv("SLMR_CPU_WORKERS", str(configured.get("cpu_workers", "auto")))
    jobs_text = os.getenv("SLMR_CLASSICAL_N_JOBS", str(configured.get("classical_n_jobs", "auto")))
    gpu_text = os.getenv("SLMR_GPU_DEVICES", str(configured.get("gpu_devices", "auto")))
    batch_text = os.getenv(
        "SLMR_PREDICTION_BATCH_SIZE",
        str(configured.get("prediction_batch_size", {}).get("default", 32768)),
    )
    scheduler_text = os.getenv(
        "SLMR_PREDICTION_SCHEDULER",
        str(configured.get("prediction_scheduler", "canonical")),
    )
    if gpu_text.lower() == "auto":
        gpus = _detected_gpus()
    elif gpu_text.lower() == "cpu":
        gpus = ()
    else:
        gpus = tuple(
            (
                token.strip()
                if token.strip().startswith("cuda:")
                else f"cuda:{token.strip()}"
            )
            for token in gpu_text.split(",")
            if token.strip()
        )
    return ResourceConfig(
        cpu_workers=_positive_int(cpu_text, available_cpus),
        classical_n_jobs=_n_jobs(jobs_text, -1),
        gpu_devices=gpus,
        prediction_batch_size=_positive_int(batch_text, 32768),
        prediction_scheduler=_prediction_scheduler(scheduler_text),
    )


def resource_summary(config_path: Path | None = None) -> dict:
    return asdict(load_resources(config_path))
