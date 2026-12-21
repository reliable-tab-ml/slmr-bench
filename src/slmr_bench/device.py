from __future__ import annotations

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class DevicePlan:
    cpu_count: int
    cuda_available: bool
    cuda_device_count: int
    cuda_devices: tuple[str, ...]
    execution_gpu_lanes: tuple[str, ...]
    tfm_assignments: dict[str, str]
    mode: str
    cuda_visible_devices: str | None
    fallbacks: tuple[str, ...]
    profile: str = "full_auto"


def _detect_cuda_devices() -> list[str]:
    devices: list[str] = []
    try:
        import torch

        if torch.cuda.is_available():
            devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        devices = []
    return devices


def schedule_devices(profile: str = "full_auto") -> DevicePlan:
    allowed = {"full_auto", "full_cpu", "demo_cpu"}
    if profile not in allowed:
        raise ValueError(f"Unknown device profile: {profile}")
    cpu_count = os.cpu_count() or 1
    devices = _detect_cuda_devices()
    fallbacks: list[str] = []

    if profile in {"full_cpu", "demo_cpu"}:
        assignments = {"F1": "cpu", "F2": "cpu"}
        mode = profile
        if devices:
            fallbacks.append(f"{profile}: cuda visible but CPU profile requested")
    elif len(devices) >= 1:
        assignments = {"F1": "cuda:0", "F2": "cuda:0"}
        mode = "single_gpu_sequential"
        fallbacks.append(
            "F1 and F2 share cuda:0 under the frozen single-GPU policy"
        )
    else:
        assignments = {"F1": "cpu", "F2": "cpu"}
        mode = "full_auto_cpu_only"
        fallbacks.append("F1 assigned to cpu because cuda:0 is unavailable")
        fallbacks.append("F2 assigned to cpu because cuda:1 is unavailable")

    return DevicePlan(
        cpu_count=cpu_count,
        cuda_available=bool(devices),
        cuda_device_count=len(devices),
        cuda_devices=tuple(devices),
        execution_gpu_lanes=(
            ()
            if profile in {"full_cpu", "demo_cpu"} or not devices
            else ("cuda:0",)
        ),
        tfm_assignments=assignments,
        mode=mode,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        fallbacks=tuple(fallbacks),
        profile=profile,
    )


def detect_device_plan() -> DevicePlan:
    detected = _detect_cuda_devices()
    requested = os.environ.get("SLMR_GPU_DEVICES", "auto").strip().lower()
    if requested == "cpu":
        logical_devices: list[str] = []
    elif requested == "auto":
        logical_devices = ["cuda:0"] if detected else []
    else:
        logical_devices = [
            token.strip() if token.strip().startswith("cuda:") else f"cuda:{token.strip()}"
            for token in requested.split(",")
            if token.strip()
        ]
        unavailable = [
            device
            for device in logical_devices
            if int(device.split(":", 1)[1]) >= len(detected)
        ]
        if unavailable:
            raise RuntimeError(f"Requested CUDA devices are unavailable: {unavailable}")

    if not logical_devices:
        assignments = {"F1": "cpu", "F2": "cpu"}
        mode = "user_cpu" if requested == "cpu" else "auto_cpu"
    elif len(logical_devices) == 1:
        assignments = {"F1": logical_devices[0], "F2": logical_devices[0]}
        mode = "single_gpu_sequential"
    else:
        shared_queue = "shared_queue(" + ",".join(logical_devices) + ")"
        assignments = {"F1": shared_queue, "F2": shared_queue}
        mode = "multi_gpu_shared_queue"
    return DevicePlan(
        cpu_count=os.cpu_count() or 1,
        cuda_available=bool(detected),
        cuda_device_count=len(detected),
        cuda_devices=tuple(detected),
        execution_gpu_lanes=tuple(logical_devices),
        tfm_assignments=assignments,
        mode=mode,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        fallbacks=(),
        profile="environment_configured",
    )
