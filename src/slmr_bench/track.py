"""One-command orchestration for submitted-paper reproduction modes."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import json

from .hardware import (
    ResourceMonitor,
    final_resource_report,
    hardware_snapshot,
)
from .checkpoints import acquire_checkpoints, checkpoint_status
from .io import atomic_write_json
from .paper_contract import verify_paper_contract
from .pipeline import run_pipeline
from .continuation import (
    load_continuation_parent_track,
    preserve_continuation_parent_evidence,
)
from .result_bundle import create_result_bundle
from .options import SCIENTIFIC_TRACKS, run_supplementary, validate_request
from .verification import run_profile
from .data_acquisition import (
    fetch_all,
    prepare_all,
    status_all,
    verify_all,
)


PAPER_MODES = ("quick", "representative-raw", "semi-full", "full")
TERMINAL_MODULE_STATUSES = {
    "PASS",
    "FAIL",
    "INPUT_REQUIRED",
    "NOT_RUN_BY_MODE",
}


def _reproduction_modules(package: Path, track: str) -> list[dict[str, Any]]:
    contract = json.loads(
        (package / "configs" / "reproduction_modules.json").read_text(
            encoding="utf-8"
        )
    )
    modules = []
    for declared in contract["modules"]:
        scope = declared["mode_scope"][track]
        modules.append(
            {
                "id": declared["id"],
                "name": declared["name"],
                "verifies": declared["verifies"],
                "required_by_mode": scope is not None,
                "scope": scope,
                "status": (
                    "PENDING" if scope is not None else "NOT_RUN_BY_MODE"
                ),
                "status_reason": (
                    None
                    if scope is not None
                    else "outside the paper-defined scope of this mode"
                ),
            }
        )
    return modules


def _set_module_status(
    report: dict[str, Any],
    module_ids: set[str],
    status: str,
    reason: str,
) -> None:
    if status not in TERMINAL_MODULE_STATUSES:
        raise ValueError(f"Unsupported reproduction-module status: {status}")
    for module in report["modules"]:
        if module["id"] in module_ids and module["status"] == "PENDING":
            module["status"] = status
            module["status_reason"] = reason


def _finish_pending_modules(
    report: dict[str, Any],
    status: str,
    reason: str,
) -> None:
    pending = {
        module["id"]
        for module in report["modules"]
        if module["status"] == "PENDING"
    }
    _set_module_status(report, pending, status, reason)


def _merge_step_status(report: dict[str, Any], status: str) -> None:
    if status == "FAIL":
        report["status"] = "FAIL"
    elif status == "INPUT_REQUIRED" and report["status"] != "FAIL":
        report["status"] = "INPUT_REQUIRED"
    elif status != "PASS":
        report["status"] = "FAIL"


def _is_placeholder(value: str | Path | None) -> bool:
    if value is None:
        return False
    normalized = str(value).replace("\\", "/").lower()
    return normalized.startswith("/path/to/") or normalized.startswith(
        "path/to/"
    )


def resolve_validation_track_root(
    package_root: str | Path,
    track: str,
    run_root: str | Path | None = None,
) -> Path:
    if track not in PAPER_MODES:
        raise ValueError(
            "track must be quick, representative-raw, semi-full, or full"
        )
    package = Path(package_root).resolve()
    if run_root is not None and not _is_placeholder(run_root):
        return Path(run_root).resolve()
    return package / "runs" / f"official-{track}"


def validation_execution_root(track_root: str | Path, track: str) -> Path:
    root = Path(track_root).resolve()
    if track == "representative-raw":
        return root / "representative_raw"
    return root / track


def _paper_path(
    package: Path,
    requested: str | Path | None,
) -> Path | None:
    if requested is not None and not _is_placeholder(requested):
        return Path(requested).resolve()
    filename = "SLMR-Bench-Full-paper.pdf"
    candidates = (
        package / "paper" / filename,
        package / filename,
        package.parent / filename,
    )
    return next((path.resolve() for path in candidates if path.is_file()), None)


def _run_representative(
    package: Path,
    run_root: Path,
    data_root: Path,
) -> dict[str, Any]:
    run_root.mkdir(parents=True, exist_ok=True)
    with ResourceMonitor(run_root) as monitor:
        profile = run_profile(
            package,
            "representative_raw",
            raw_root=data_root,
            prepared_root=run_root / "prepared",
            reports_root=run_root / "reports",
        )
    stage = {
        "name": "representative_raw",
        "status": profile["status"],
        "counts": {
            "tasks": profile["task_count"],
            "passed": profile["passed"],
        },
        "resources": monitor.summary(),
    }
    resources = final_resource_report(run_root, [stage])
    atomic_write_json(run_root / "resource_report.json", resources)
    result = {
        **profile,
        "stages": [stage],
        "resources": resources,
        "report_path": str(
            run_root / "reports" / "representative_raw.json"
        ),
    }
    atomic_write_json(run_root / "verification_report.json", result)
    return result


def _bundle(run_root: Path) -> dict[str, Any]:
    return create_result_bundle(
        run_root,
        run_root.parent / f"{run_root.name}-review-bundle.zip",
    )


def _compact_resources(execution: dict[str, Any]) -> dict[str, Any]:
    resources = execution.get("resources") or {}
    gpu_peaks = resources.get("gpu_peaks") or []
    return {
        "elapsed_seconds": resources.get("total_stage_elapsed_seconds"),
        "peak_process_tree_rss_bytes": resources.get(
            "peak_process_tree_rss_bytes"
        ),
        "peak_device_wide_vram_mib": max(
            (
                int(item.get("peak_memory_used_mib") or 0)
                for item in gpu_peaks
            ),
            default=0,
        ),
        "peak_device_wide_gpu_percent": max(
            (
                int(item.get("peak_utilization_percent") or 0)
                for item in gpu_peaks
            ),
            default=0,
        ),
        "system_disk_read_bytes": resources.get(
            "total_system_disk_read_bytes"
        ),
        "system_disk_write_bytes": resources.get(
            "total_system_disk_write_bytes"
        ),
        "resource_report": resources.get("report"),
    }


def _execution_step(
    profile: str,
    execution: dict[str, Any],
) -> dict[str, Any]:
    failure = dict(execution.get("failure_summary") or {})
    stages = list(execution.get("stages") or [])
    stage_total = int(
        execution.get("stage_total")
        or failure.get("stage_total")
        or len(stages)
    )
    completed_stages = sum(
        stage.get("status") == "PASS" for stage in stages
    )
    return {
        "name": profile,
        "status": execution.get("status"),
        "report_path": execution.get("report_path"),
        "failed_stage": failure.get("stage"),
        "failed_stage_display_name": failure.get("display_name"),
        "failed_stage_index": failure.get("stage_index"),
        "stage_total": stage_total,
        "completed_stages": completed_stages,
        "remaining_not_run": failure.get("remaining_not_run", 0),
        "primary_blocker": failure.get("primary_blocker"),
        "additional_blocker_count": failure.get(
            "additional_blocker_count",
            0,
        ),
        "blockers": failure.get("blockers", []),
        "error": execution.get("error"),
        "resources": _compact_resources(execution),
        **(
            {"submitted_value_checks": execution["submitted_value_checks"]}
            if execution.get("submitted_value_checks")
            else {}
        ),
    }


def _execution_failure_action(
    execution: dict[str, Any],
) -> str:
    failure = dict(execution.get("failure_summary") or {})
    stage = str(failure.get("stage") or "unknown")
    blockers = [str(item) for item in failure.get("blockers", [])]
    if stage == "preflight" and any(
        item.startswith(("package_mismatch:", "python_mismatch:"))
        for item in blockers
    ):
        return (
            "The Full environment lock failed before scientific execution. "
            "Follow the exact Python 3.12 and CUDA 12.8 PyTorch setup in "
            "docs/REPRODUCTION_GUIDE.md, then rerun the same command."
        )
    return (
        f"The scientific pipeline failed at stage `{stage}`. Inspect "
        f"{execution.get('report_path')} for the recorded blockers and "
        "resource snapshot, then rerun the same command after correcting "
        "that stage."
    )


def run_validation_track(
    package_root: str | Path,
    track: str,
    *,
    run_root: str | Path | None = None,
    data_root: str | Path | None = None,
    checkpoint_root: str | Path | None = None,
    paper_pdf: str | Path | None = None,
    dry_run: bool = False,
    resume_from_stage: int | None = None,
    continuation_parent_package_root: str | Path | None = None,
    supplementary: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    if track not in PAPER_MODES:
        raise ValueError(
            "track must be quick, representative-raw, semi-full, or full"
        )
    validate_request(
        track,
        supplementary=supplementary,
        dry_run=dry_run,
        resume_from_stage=resume_from_stage,
        run_root=run_root,
    )
    if (
        continuation_parent_package_root is not None
        and resume_from_stage is None
    ):
        raise ValueError(
            "--continuation-parent-package-root requires "
            "--resume-from-stage 9"
        )
    package = Path(package_root).resolve()
    if resume_from_stage is not None and (
        track != "full"
        or resume_from_stage != 9
        or dry_run
        or run_root is None
    ):
        raise ValueError(
            "Stage continuation requires --track full, an explicit "
            "--run-root, --resume-from-stage 9, and no --dry-run"
        )
    ignored_placeholders = [
        name
        for name, value in {
            "run_root": run_root,
            "data_root": data_root,
            "checkpoint_root": checkpoint_root,
            "paper_pdf": paper_pdf,
        }.items()
        if _is_placeholder(value)
    ]
    root = resolve_validation_track_root(
        package,
        track,
        run_root,
    )
    root.mkdir(parents=True, exist_ok=True)
    parent_track: dict[str, Any] | None = None
    if resume_from_stage == 9:
        execution_root = root / "full"
        parent_track = load_continuation_parent_track(
            execution_root, resume_from_stage
        )
        preserve_continuation_parent_evidence(
            execution_root, resume_from_stage
        )
    cache = (
        Path(data_root).resolve()
        if data_root is not None and not _is_placeholder(data_root)
        else (
            Path(str(parent_track["data_root"])).resolve()
            if parent_track is not None and parent_track.get("data_root")
            else package / "data"
        )
    )
    checkpoints_root = (
        Path(checkpoint_root).resolve()
        if checkpoint_root is not None
        and not _is_placeholder(checkpoint_root)
        else (
            Path(str(parent_track["checkpoint_root"])).resolve()
            if parent_track is not None
            and parent_track.get("checkpoint_root")
            else package / "checkpoints"
        )
    )
    selected_paper = _paper_path(package, paper_pdf)
    hardware_contracts = json.loads(
        (package / "configs" / "hardware_profiles.json").read_text(
            encoding="utf-8"
        )
    )
    snapshot = hardware_snapshot(root)
    mode_contract = hardware_contracts["execution_modes"][track]
    hardware = {
        "status": "PASS",
        "track": track,
        "snapshot": snapshot,
        "mode_contract": mode_contract,
        "assessment": {
            "status": "RECORDED",
            "hardware_model_restriction": "none",
            "gpu_count_restriction": "none",
        },
    }
    atomic_write_json(root / "hardware_report.json", hardware)

    paper = verify_paper_contract(
        package,
        paper_pdf=selected_paper,
    )
    report: dict[str, Any] = {
        "schema_version": "1.0",
        "track": track,
        "status": "PASS",
        "execution_kind": (
            "dry_run"
            if dry_run
            else "continuation"
            if resume_from_stage is not None
            else "execution"
        ),
        "run_root": str(root),
        "data_root": str(cache),
        "checkpoint_root": str(checkpoints_root),
        "paper_pdf": str(selected_paper) if selected_paper is not None else None,
        "ignored_placeholder_arguments": ignored_placeholders,
        "hardware_restrictions": {
            "gpu_model": None,
            "gpu_count": None,
        },
        "hardware": hardware,
        "paper_contract": paper,
        "modules": _reproduction_modules(package, track),
        "steps": [],
        "bundles": [],
        "action_required": [],
        "notices": [],
        "manual_fallbacks": [],
    }
    if resume_from_stage is not None:
        report["continuation_request"] = {
            "resume_from_stage": resume_from_stage,
            "reused_stages": list(range(1, resume_from_stage)),
            "rerun_stages": list(range(resume_from_stage, 15)),
            "parent_track_status": parent_track.get("status")
            if parent_track is not None
            else None,
            "parent_package_root_override": (
                str(Path(continuation_parent_package_root).resolve())
                if continuation_parent_package_root is not None
                else None
            ),
        }
    _set_module_status(
        report,
        {"R10"},
        "PASS",
        "environment and hardware provenance recorded",
    )
    if paper["status"] != "PASS":
        report["status"] = "FAIL"
        _set_module_status(
            report,
            {"R0"},
            "FAIL",
            "submitted-paper or bundled-reference contract failed",
        )
        report["action_required"].append(
            "Provide the PDF of the final version of the paper, whose "
            "identity matches the contract."
        )
    else:
        _set_module_status(
            report,
            {"R0"},
            "PASS",
            "submitted-paper and bundled-reference contract passed",
        )
    if report["status"] != "PASS":
        _finish_pending_modules(
            report,
            "FAIL",
            "not executed because the R0 blocking contract failed",
        )
        report["report_path"] = str(root / "track_report.json")
        atomic_write_json(root / "track_report.json", report)
        return report

    if track == "quick":
        quick_root = root / "quick"
        quick = run_pipeline(
            package,
            "quick",
            run_root=quick_root,
            dry_run=dry_run,
        )
        report["steps"].append(_execution_step("quick", quick))
        _merge_step_status(report, quick["status"])
        report["bundles"].append(_bundle(quick_root))
    elif track == "representative-raw":
        if dry_run:
            report["status"] = "FAIL"
            report["action_required"].append(
                "Representative raw has no dry-run; run it without --dry-run."
            )
        else:
            representative_root = root / "representative_raw"
            representative = _run_representative(
                package,
                representative_root,
                cache / "representative_raw",
            )
            report["steps"].append(
                {
                    "name": "representative_raw",
                    "status": representative["status"],
                    "report_path": representative.get("report_path"),
                    "resources": _compact_resources(representative),
                }
            )
            _merge_step_status(report, representative["status"])
            report["bundles"].append(_bundle(representative_root))
    else:
        dataset_cache = cache / "datasets"
        if resume_from_stage is not None:
            data_inputs = dict(
                (parent_track or {}).get("input_preparation") or {}
            )
            data_inputs["continuation_status"] = (
                "REUSED_FROM_HASH_VERIFIED_PARENT"
            )
            checkpoints = dict(
                (parent_track or {}).get("checkpoint_status") or {}
            )
            if (
                data_inputs.get("status") != "PASS"
                or checkpoints.get("status") != "PASS"
            ):
                report["status"] = "FAIL"
                report["action_required"].append(
                    "The parent Full run does not record PASS input and "
                    "checkpoint status; continuation is refused."
                )
        elif dry_run:
            data_inputs = {
                "status": "SKIPPED_DRY_RUN",
                "cache_root": str(dataset_cache),
            }
            checkpoints = checkpoint_status(package, checkpoints_root)
        else:
            fetched = fetch_all(
                package / "protocol",
                dataset_cache,
                progress=True,
            )
            prepared = prepare_all(package / "protocol", dataset_cache)
            verified = verify_all(package / "protocol", dataset_cache)
            data_inputs = {
                "status": verified["status"],
                "fetch": fetched,
                "prepare": prepared,
                "verify": verified,
            }
            if verified["status"] != "PASS":
                actionable = status_all(
                    package / "protocol",
                    dataset_cache,
                )
                incomplete = [
                    item
                    for item in actionable["statuses"]
                    if item.get("terminal_status") != "complete"
                ]
                bosch_missing = any(
                    item.get("task_id") == "M06-T1"
                    for item in incomplete
                )
                non_bosch_incomplete = [
                    item
                    for item in incomplete
                    if item.get("task_id") != "M06-T1"
                ]
                atomic_write_json(
                    root / "reproduction_input_notice.json",
                    actionable,
                )
                report["manual_fallbacks"] = actionable.get(
                    "manual_fallbacks",
                    [],
                )
                invalid_inputs = [
                    item
                    for item in incomplete
                    if item.get("terminal_status")
                    not in {"blocked_external", "not_present"}
                ]
                if invalid_inputs or not incomplete:
                    report["status"] = "FAIL"
                    report["action_required"].append(
                        "One or more cached datasets failed identity, schema, "
                        "or materialization verification. See "
                        "reproduction_input_notice.json."
                    )
                elif bosch_missing and not non_bosch_incomplete:
                    report["status"] = "INPUT_REQUIRED"
                    notice = (
                        "M06-T1 Bosch is intentionally excluded from automatic "
                        "download. Manually place the three contracted Kaggle "
                        "archives in data/datasets/M06-T1/downloads/, consult "
                        "docs/REPRODUCTION_GUIDE.md, and rerun the same command."
                    )
                    report["notices"].append(notice)
                    print(f"[datasets] [NOTICE] {notice}", flush=True)
                elif non_bosch_incomplete:
                    report["status"] = "INPUT_REQUIRED"
                    report["notices"].append(
                        "Automatic acquisition did not complete for one or "
                        "more public-provider datasets. The task-specific "
                        "provider page, exact filename, byte size, SHA-256, "
                        "and cache destination were printed above and are "
                        "recorded in reproduction_input_notice.json. Complete "
                        "the manual fallback and rerun the same command."
                    )
            checkpoints = acquire_checkpoints(package, checkpoints_root)
        report["input_preparation"] = data_inputs
        atomic_write_json(root / "checkpoint_status.json", checkpoints)
        report["checkpoint_status"] = checkpoints
        if checkpoints["status"] != "PASS" and not dry_run:
            if report["status"] == "PASS":
                report["status"] = "INPUT_REQUIRED"
            report["notices"].append(
                "Automatic checkpoint acquisition needs provider action. "
                "Open the provider URL in checkpoint_status.json, accept "
                "terms or authenticate if requested, then rerun the same "
                "command."
            )
        if report["status"] == "PASS" or dry_run:
            profile = track
            execution_root = root / profile
            execution = run_pipeline(
                package,
                profile,
                run_root=execution_root,
                data_root=cache / "datasets",
                checkpoint_root=checkpoints_root,
                dry_run=dry_run,
                inputs_acquired=not dry_run,
                resume_from_stage=resume_from_stage,
                continuation_parent_package_root=(
                    continuation_parent_package_root
                ),
            )
            report["steps"].append(
                _execution_step(profile, execution)
            )
            _merge_step_status(report, execution["status"])
            report["bundles"].append(_bundle(execution_root))
            if execution["status"] != "PASS":
                report["failure_summary"] = execution.get(
                    "failure_summary",
                    {
                        "stage": None,
                        "blockers": [],
                        "verification_report": execution.get("report_path"),
                    },
                )
                report["action_required"].append(
                    _execution_failure_action(execution)
                )

    if dry_run:
        _finish_pending_modules(
            report,
            "NOT_RUN_BY_MODE",
            "planning-only invocation; scientific execution was not run",
        )
    elif report["status"] == "PASS":
        _finish_pending_modules(
            report,
            "PASS",
            "completed within the declared scope of this mode",
        )
    elif report["status"] == "INPUT_REQUIRED":
        _finish_pending_modules(
            report,
            "INPUT_REQUIRED",
            "not completed because a provider-controlled input is required",
        )
    else:
        _finish_pending_modules(
            report,
            "FAIL",
            "not completed because a scientific or integrity check failed",
        )
    if report["status"] == "FAIL" and not report["action_required"]:
        report["action_required"].append(
            "Inspect the failed step and its verification report, then rerun "
            "the same command; completed downloads are reused."
        )
    if (
        track in SCIENTIFIC_TRACKS
        and not dry_run
        and supplementary is not None
    ):
        # The option runs after the main computation and never changes it.
        # It decides for itself whether the main computation is complete.
        report["report_path"] = str(root / "track_report.json")
        atomic_write_json(root / "track_report.json", report)
        report["supplementary"] = run_supplementary(
            package,
            track,
            root,
            items=supplementary,
            data_root=cache / "datasets",
            checkpoint_root=checkpoints_root,
        )
    report["report_path"] = str(root / "track_report.json")
    atomic_write_json(root / "track_report.json", report)
    return report
