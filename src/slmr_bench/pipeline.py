"""End-to-end public verification profiles.

The pipeline keeps externally obtained datasets and checkpoints outside the
source tree.  Every computational stage writes to the selected run root.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import zipfile

import pandas as pd

from .data_acquisition import fetch_all, prepare_all, status_all, verify_all
from .io import atomic_write_json
from .reference import verify_reference_archive
from .stage00 import run_stage00
from .stage02 import run_stage02
from .stage03 import run_stage03
from .stage04 import run_stage04
from .stage05 import run_stage05
from .stage06 import run_stage06
from .stage07 import run_stage07
from .stage08 import run_stage08
from .stage09 import run_stage09
from .stage10 import run_stage10
from .paper_results import verify_paper_results
from .intermediate_gates import (
    verify_stage09_submitted_values,
    verify_stage10_submitted_values,
)
from .paper_contract import verify_paper_contract
from .paper_assets import sha256_file, validate_generated_pdf
from .hardware import ResourceMonitor, final_resource_report
from .edition import EDITION, EDITION_NOTE
from .submitted_value_checks import (
    ENVIRONMENT_VARIABLE as SUBMITTED_VALUE_CHECKS_VARIABLE,
    mode as submitted_value_checks_mode,
    record_only,
    summarize as summarize_submitted_value_checks,
    summary_lines as submitted_value_check_lines,
)
from .continuation import (
    CONTINUATION_VERSION,
    prepare_full_continuation,
)


STAGE_PLANS = {
    "quick": (
        "submitted_paper_contract",
        "reference_integrity",
        "paper_asset_generation",
    ),
    "semi-full": (
        "preflight",
        "data_fetch",
        "data_prepare",
        "data_verify",
        "partitions",
        "models_and_predictions",
        "policies_propensities_and_masks",
        "metrics_and_decisions",
        "corrections",
    ),
    "full": (
        "preflight",
        "data_fetch",
        "data_prepare",
        "data_verify",
        "partitions",
        "models_and_predictions",
        "policies_propensities_and_masks",
        "metrics_and_decisions",
        "corrections",
        "intervals_and_stability",
        "sensitivity_analysis",
        "family_aggregation",
        "publication_tables",
        "submitted_paper_reproduction",
    ),
}

STAGE_DISPLAY_NAMES = {
    "submitted_paper_contract": "Submitted-paper contract",
    "reference_integrity": "Bundled reference integrity",
    "paper_asset_generation": "Paper tables and figures",
    "preflight": "Protocol, environment, and execution matrix",
    "data_fetch": "Dataset acquisition status",
    "data_prepare": "Dataset preparation manifests",
    "data_verify": "Dataset identity and checksum verification",
    "partitions": "Raw parsing and row-level partitions",
    "models_and_predictions": "Nine models and prediction caches",
    "policies_propensities_and_masks": "Policies, propensities, and masks",
    "metrics_and_decisions": "Metrics and decision endpoints",
    "corrections": "Registered correction methods",
    "intervals_and_stability": "Intervals and stability analysis",
    "sensitivity_analysis": "Sensitivity analyses",
    "family_aggregation": "Family-level aggregation and inference",
    "publication_tables": "Publication tables",
    "submitted_paper_reproduction": "Submitted-paper result comparison",
}


def _stage_plan(profile: str, *, dry_run: bool) -> tuple[str, ...]:
    if profile not in STAGE_PLANS:
        raise ValueError("profile must be one of: quick, semi-full, full")
    if dry_run and profile in {"semi-full", "full"}:
        return ("preflight",)
    return STAGE_PLANS[profile]


def _progress_interval_seconds() -> float:
    raw = os.environ.get("SLMR_PROGRESS_INTERVAL_SECONDS", "30")
    try:
        value = float(raw)
    except ValueError:
        return 30.0
    return max(0.0, value)


def _elapsed_label(seconds: float) -> str:
    whole = max(0, int(seconds))
    hours, remainder = divmod(whole, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _stage_status(result: dict[str, Any]) -> str:
    for key in (
        "status",
        "stage02_status",
        "stage03_status",
        "stage04_status",
        "stage05_status",
        "stage06_status",
        "stage07_status",
        "stage08_status",
        "stage09_status",
        "stage10_status",
        "paper_reproduction_status",
    ):
        if key in result:
            return str(result[key])
    return "UNKNOWN"


def _stage_blockers(result: dict[str, Any]) -> list[str]:
    blockers: list[str] = []
    for key in ("root_causes", "blockers", "failures"):
        value = result.get(key, [])
        if isinstance(value, list):
            blockers.extend(str(item) for item in value)
        elif value:
            blockers.append(str(value))

    checks = result.get("checks")
    if isinstance(checks, dict):
        blockers.extend(
            f"check_failed:{name}"
            for name, passed in checks.items()
            if passed is False
        )

    environment = result.get("environment")
    if isinstance(environment, dict):
        if environment.get("checks", {}).get("python") is False:
            blockers.append(
                "python_mismatch:"
                f"expected={environment.get('python_expected')}:"
                f"actual={environment.get('python_actual')}"
            )
        packages = environment.get("packages")
        if isinstance(packages, dict):
            for package, detail in packages.items():
                if isinstance(detail, dict) and detail.get("match") is False:
                    blockers.append(
                        "package_mismatch:"
                        f"{package}:expected={detail.get('expected')}:"
                        f"actual={detail.get('actual')}"
                    )

    unique: list[str] = []
    for blocker in blockers:
        if blocker and blocker not in unique:
            unique.append(blocker)
    return unique


def _require_pass(name: str, result: dict[str, Any]) -> None:
    status = _stage_status(result)
    if status != "PASS":
        blockers = _stage_blockers(result)
        raise RuntimeError(
            f"{name} did not pass: status={status}; "
            f"blockers={blockers}"
        )


def _run_with_submitted_value_gate(
    operation: Callable[[], dict[str, Any]],
    gate: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    """Run one scientific stage and apply its registered numerical gate.

    Structural, categorical, decision, non-finite, and unregistered numerical
    drift remains fail-closed.  Numeric-only model-reduction drift explicitly
    classified as a registered warning is preserved in the stage report and
    does not become a blocker.
    """

    stage_result = operation()
    _require_pass("scientific_stage", stage_result)
    gate_result = gate()
    merged = dict(stage_result)
    merged["submitted_value_gate"] = gate_result
    merged["outputs"] = {
        **dict(stage_result.get("outputs", {})),
        **dict(gate_result.get("outputs", {})),
    }
    merged["checks"] = {
        **dict(stage_result.get("checks", {})),
        "submitted_values_within_registered_tolerance": (
            gate_result.get("status") == "PASS"
        ),
    }
    merged["blockers"] = [
        *list(stage_result.get("blockers", [])),
        *list(gate_result.get("blockers", [])),
    ]
    merged["warnings"] = [
        *list(stage_result.get("warnings", [])),
        *list(gate_result.get("warnings", [])),
    ]
    gate_passed = gate_result.get("status") == "PASS"
    if not gate_passed and record_only():
        # Record-only mode: the stage keeps its own status, the gate verdict
        # stays in the report (check and warnings), and the run continues.
        merged["blockers"] = list(stage_result.get("blockers", []))
        merged["warnings"] = [
            *merged["warnings"],
            *(
                f"submitted_value_gate_recorded_failure:{blocker}"
                for blocker in gate_result.get("blockers", [])
            ),
        ]
        merged["submitted_value_gate_recorded_failure"] = True
        merged["status"] = "PASS"
        return merged
    merged["status"] = "PASS" if gate_passed else "BLOCKED"
    return merged


def _record(
    report: dict[str, Any],
    name: str,
    operation: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    monitor: ResourceMonitor | None = None
    stage_plan = tuple(report.get("stage_plan") or ())
    stage_index = len(report["stages"]) + 1
    stage_total = len(stage_plan) or stage_index
    remaining_after = max(0, stage_total - stage_index)
    display_name = STAGE_DISPLAY_NAMES.get(name, name)
    started = time.monotonic()
    stop_heartbeat = threading.Event()
    heartbeat_thread: threading.Thread | None = None
    stage_prefix = f"[{stage_index:02d}/{stage_total:02d} {name}]"
    print(
        f"{stage_prefix} [START] {display_name} | "
        f"remaining_after={remaining_after}",
        file=sys.stderr,
        flush=True,
    )
    interval = _progress_interval_seconds()
    if interval > 0:
        def heartbeat() -> None:
            while not stop_heartbeat.wait(interval):
                print(
                    f"{stage_prefix} [RUNNING] "
                    f"elapsed={_elapsed_label(time.monotonic() - started)} | "
                    f"remaining_after={remaining_after}",
                    file=sys.stderr,
                    flush=True,
                )

        heartbeat_thread = threading.Thread(
            target=heartbeat,
            name=f"slmr-progress-{name}",
            daemon=True,
        )
        heartbeat_thread.start()
    active_stage_environment = {
        "SLMR_ACTIVE_STAGE_INDEX": str(stage_index),
        "SLMR_ACTIVE_STAGE_TOTAL": str(stage_total),
        "SLMR_ACTIVE_STAGE_NAME": name,
    }
    prior_stage_environment = {
        key: os.environ.get(key) for key in active_stage_environment
    }
    os.environ.update(active_stage_environment)
    try:
        with ResourceMonitor(
            Path(report["run_root"]),
            telemetry_path=(
                Path(report["run_root"])
                / "resource_samples.jsonl"
            ),
            context={
                "stage_index": stage_index,
                "stage_total": stage_total,
                "stage_name": name,
            },
        ) as monitor:
            result = operation()
    except Exception as exc:
        stop_heartbeat.set()
        if heartbeat_thread is not None:
            heartbeat_thread.join(timeout=1.0)
        blocker = f"{type(exc).__name__}: {exc}"
        report["stages"].append(
            {
                "name": name,
                "display_name": display_name,
                "stage_index": stage_index,
                "stage_total": stage_total,
                "remaining_after": remaining_after,
                "status": "FAIL",
                "counts": {},
                "outputs": {},
                "blockers": [blocker],
                "resources": (
                    monitor.summary() if monitor is not None else {}
                ),
            }
        )
        print(
            f"{stage_prefix} [FAIL] elapsed="
            f"{_elapsed_label(time.monotonic() - started)} | "
            f"remaining_not_run={remaining_after}",
            file=sys.stderr,
            flush=True,
        )
        print(f"  Reason: {blocker}", file=sys.stderr, flush=True)
        raise
    finally:
        for key, value in prior_stage_environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        stop_heartbeat.set()
        if heartbeat_thread is not None and heartbeat_thread.is_alive():
            heartbeat_thread.join(timeout=1.0)
    status = _stage_status(result)
    blockers = _stage_blockers(result)
    report["stages"].append(
        {
            "name": name,
            "display_name": display_name,
            "stage_index": stage_index,
            "stage_total": stage_total,
            "remaining_after": remaining_after,
            "status": status,
            "counts": result.get("counts", {}),
            "outputs": result.get("outputs", {}),
            "blockers": blockers,
            "resources": monitor.summary(),
        }
    )
    if status == "PASS":
        print(
            f"{stage_prefix} [PASS] elapsed="
            f"{_elapsed_label(time.monotonic() - started)} | "
            f"remaining={remaining_after}",
            file=sys.stderr,
            flush=True,
        )
        warnings = result.get("warnings", [])
        if isinstance(warnings, list):
            for warning in warnings[:5]:
                print(
                    f"  Warning: {warning}",
                    file=sys.stderr,
                    flush=True,
                )
            if len(warnings) > 5:
                print(
                    f"  Additional warnings: {len(warnings) - 5} "
                    "more in verification_report.json",
                    file=sys.stderr,
                    flush=True,
                )
    else:
        print(
            f"{stage_prefix} [FAIL] elapsed="
            f"{_elapsed_label(time.monotonic() - started)} | "
            f"remaining_not_run={remaining_after}",
            file=sys.stderr,
            flush=True,
        )
        for blocker in blockers[:3]:
            print(
                f"  Reason: {blocker}",
                file=sys.stderr,
                flush=True,
            )
        if len(blockers) > 3:
            print(
                f"  Additional reasons: {len(blockers) - 3} "
                "more in verification_report.json",
                file=sys.stderr,
                flush=True,
            )
    _require_pass(name, result)
    return result


def _quick_assets(package: Path, execution_root: Path) -> dict[str, Any]:
    archive_path = package / "reference" / "reference_results.zip"
    data_root = execution_root / "reference_tables"
    figure_root = execution_root / "figures"
    table_root = execution_root / "tables"
    data_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            target = (data_root / info.filename).resolve()
            if not target.is_relative_to(data_root.resolve()):
                raise RuntimeError(
                    f"unsafe reference archive member: {info.filename}"
                )
        archive.extractall(data_root)
    added_root = package / "reference" / "camera_ready_tables"
    for source in sorted(added_root.glob("*.csv")):
        (data_root / source.name).write_bytes(source.read_bytes())
    command = [
        sys.executable,
        str(package / "scripts" / "make_assets.py"),
        "--data",
        str(data_root),
        "--figures",
        str(figure_root),
        "--tables",
        str(table_root),
    ]
    process = subprocess.run(
        command,
        cwd=package,
        check=False,
        capture_output=True,
        text=True,
    )
    expected_tables = {
        "tab_datasets.tex",
        "tab_taskdoc.tex",
        "tab_model_coverage.tex",
        "tab_rq1.tex",
        "tab_rq1_metrics.tex",
        "tab_dist_brier.tex",
        "tab_dist_recall.tex",
        "tab_dist_cost_utility_10.tex",
        "tab_rq2.tex",
        "tab_rq2_cost.tex",
        "tab_rq3.tex",
        "tab_inference_headlines.tex",
        "tab_rq4_correction.tex",
        "tab_rq4_interval.tex",
        "tab_e2e.tex",
        "tab_realized_counts.tex",
        "tab_generator.tex",
        "tab_c5.tex",
        "headline_numbers.txt",
    }
    expected_figures = {
        "fig_rq1.pdf",
        "fig_rq2.pdf",
        "fig_rq3.pdf",
        "fig_rq4.pdf",
        "fig_e2e.pdf",
    }
    actual_tables = (
        {path.name for path in table_root.iterdir() if path.is_file()}
        if table_root.exists()
        else set()
    )
    actual_figures = (
        {path.name for path in figure_root.iterdir() if path.is_file()}
        if figure_root.exists()
        else set()
    )
    failures = []
    if process.returncode:
        failures.append(f"asset_generator_exit_{process.returncode}")
    failures.extend(
        f"missing_table:{name}"
        for name in sorted(expected_tables - actual_tables)
    )
    failures.extend(
        f"missing_figure:{name}"
        for name in sorted(expected_figures - actual_figures)
    )
    contract_path = package / "reference" / "paper_asset_contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    contract_checks: dict[str, bool] = {}
    contract_diagnostics: dict[str, Any] = {}
    generator_contract = contract.get("generator", {})
    generator_path = package / str(
        generator_contract.get("path", "scripts/make_assets.py")
    )
    generator_hash = (
        sha256_file(generator_path) if generator_path.is_file() else None
    )
    contract_checks["generator:source_sha256"] = (
        generator_hash == generator_contract.get("sha256")
    )
    contract_diagnostics["generator"] = {
        "path": str(generator_path),
        "expected_sha256": generator_contract.get("sha256"),
        "actual_sha256": generator_hash,
    }
    for name, expected in contract["tables"].items():
        path = table_root / name
        actual = (
            hashlib.sha256(
                path.read_text(encoding="utf-8")
                .replace("\r\n", "\n")
                .encode("utf-8")
            ).hexdigest()
            if path.is_file()
            else None
        )
        contract_checks[f"table:{name}"] = actual == expected
    for name, expected in contract["figures"].items():
        path = figure_root / name
        detail = validate_generated_pdf(path)
        reference_hash = (
            expected.get("reference_normalized_sha256")
            if isinstance(expected, dict)
            else expected
        )
        detail["reference_normalized_sha256"] = reference_hash
        detail["reference_byte_identity"] = (
            detail.get("normalized_sha256") == reference_hash
        )
        contract_diagnostics[f"figure:{name}"] = detail
        contract_checks[f"figure:{name}"] = detail["status"] == "PASS"
    failures.extend(
        f"paper_contract_mismatch:{name}"
        for name, passed in sorted(contract_checks.items())
        if not passed
    )
    return {
        "status": "PASS" if not failures else "FAIL",
        "counts": {
            "reference_tables": len(
                list(data_root.glob("*.csv"))
            ),
            "generated_tables": len(actual_tables),
            "generated_figures": len(actual_figures),
            "paper_contract_checks": len(contract_checks),
            "paper_contract_passed": sum(contract_checks.values()),
        },
        "outputs": {
            "reference_tables": str(data_root),
            "tables": str(table_root),
            "figures": str(figure_root),
        },
        "contract_diagnostics": contract_diagnostics,
        "failures": failures,
        "stdout": process.stdout,
        "stderr": process.stderr,
    }


def run_pipeline(
    package_root: str | Path,
    profile: str,
    *,
    run_root: str | Path | None = None,
    data_root: str | Path | None = None,
    checkpoint_root: str | Path | None = None,
    dry_run: bool = False,
    inputs_acquired: bool = False,
    resume_from_stage: int | None = None,
    continuation_parent_package_root: str | Path | None = None,
) -> dict[str, Any]:
    package = Path(package_root).resolve()
    if resume_from_stage is not None and (
        profile != "full"
        or resume_from_stage != 9
        or dry_run
    ):
        raise ValueError(
            "resume_from_stage is restricted to a non-dry-run Full "
            "continuation from Stage 9"
        )
    if (
        continuation_parent_package_root is not None
        and resume_from_stage is None
    ):
        raise ValueError(
            "continuation_parent_package_root requires a Stage 9 continuation"
        )
    stage_plan = _stage_plan(profile, dry_run=dry_run)
    execution_root = (
        Path(run_root).resolve()
        if run_root is not None
        else (package / "runs" / profile).resolve()
    )
    protocol_root = package / "protocol"
    cache_root = (
        Path(data_root).resolve()
        if data_root is not None
        else execution_root / "setup" / "run" / "cache" / "datasets"
    )
    if checkpoint_root is not None:
        os.environ["SLMR_CHECKPOINT_ROOT"] = str(Path(checkpoint_root).resolve())
    cache_existed_at_start = cache_root.exists() and any(cache_root.iterdir())

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "profile": profile,
        "generated_at_utc": _utc_now(),
        "package_root": str(package),
        "run_root": str(execution_root),
        "data_root": str(cache_root),
        "checkpoint_root": os.environ.get("SLMR_CHECKPOINT_ROOT"),
        "dry_run": bool(dry_run),
        "cache_state": (
            "warm_or_prepopulated" if cache_existed_at_start else "cold"
        ),
        "stage_plan": list(stage_plan),
        "stage_total": len(stage_plan),
        "stages": [],
        "edition": EDITION,
        "submitted_value_checks_mode": submitted_value_checks_mode(),
    }
    print(f"[slmr-bench] {EDITION_NOTE}", file=sys.stderr, flush=True)
    if record_only():
        print(
            "[slmr-bench] Submitted-value checks run in record-only mode "
            f"({SUBMITTED_VALUE_CHECKS_VARIABLE}=record): differences are "
            "written to setup/run/verification/submitted_value_checks/ and "
            "do not stop the run.",
            file=sys.stderr,
            flush=True,
        )
    report_path = execution_root / "verification_report.json"
    execution_root.mkdir(parents=True, exist_ok=True)
    continuation_context: dict[str, Any] | None = None
    if resume_from_stage == 9:
        try:
            continuation_context = prepare_full_continuation(
                execution_root,
                package,
                resume_from_stage,
                parent_package_root=continuation_parent_package_root,
            )
            report["stages"] = list(
                continuation_context["upstream_stages"]
            )
            report["continuation"] = {
                "status": "PASS",
                "resume_from_stage": resume_from_stage,
                "reused_stages": list(range(1, resume_from_stage)),
                "rerun_stages": list(range(resume_from_stage, 15)),
                "provenance_path": continuation_context[
                    "provenance_path"
                ],
                "provenance": continuation_context["provenance"],
            }
        except Exception as exc:
            blocker = f"{type(exc).__name__}: {exc}"
            report["status"] = "FAIL"
            report["error"] = blocker
            report["continuation"] = {
                "status": "FAIL",
                "resume_from_stage": resume_from_stage,
                "blockers": [blocker],
            }
            report["failure_summary"] = {
                "stage": "continuation_integrity",
                "display_name": "Prior Full run integrity",
                "stage_index": resume_from_stage,
                "stage_total": len(stage_plan),
                "remaining_not_run": len(stage_plan) - resume_from_stage + 1,
                "status": "FAIL",
                "primary_blocker": blocker,
                "additional_blocker_count": 0,
                "blockers": [blocker],
                "verification_report": str(report_path),
            }
            resource_path = execution_root / "resource_report.json"
            resources = final_resource_report(execution_root, [])
            atomic_write_json(resource_path, resources)
            report["resources"] = {
                "report": str(resource_path),
                **resources,
            }
            report["report_path"] = str(report_path)
            atomic_write_json(report_path, report)
            return report
    heartbeat_interval = _progress_interval_seconds()
    print(
        f"\n=== SCIENTIFIC PIPELINE: {profile.upper()} "
        f"({len(stage_plan)} stages) ===",
        file=sys.stderr,
        flush=True,
    )
    print(
        "Stage plan:",
        file=sys.stderr,
        flush=True,
    )
    for index, name in enumerate(stage_plan, start=1):
        reused = (
            " [REUSED: HASH-VERIFIED]"
            if resume_from_stage is not None and index < resume_from_stage
            else ""
        )
        print(
            f"  [{index:02d}/{len(stage_plan):02d} {name}] "
            f"{STAGE_DISPLAY_NAMES.get(name, name)}{reused}",
            file=sys.stderr,
            flush=True,
        )
    print(
        "Progress heartbeat: "
        + (
            f"every {heartbeat_interval:g} seconds"
            if heartbeat_interval > 0
            else "disabled"
        ),
        file=sys.stderr,
        flush=True,
    )

    try:
        if profile == "quick":
            _record(
                report,
                "submitted_paper_contract",
                lambda: verify_paper_contract(package),
            )
            _record(
                report,
                "reference_integrity",
                lambda: verify_reference_archive(
                    package / "reference" / "reference_results.zip"
                ),
            )
            _record(
                report,
                "paper_asset_generation",
                lambda: _quick_assets(package, execution_root),
            )
        elif profile in {"semi-full", "full"}:
            if resume_from_stage is None:
                _record(
                    report,
                    "preflight",
                    lambda: run_stage00(
                        execution_root,
                        protocol_root=protocol_root,
                        profile=profile,
                        strict_environment=not dry_run,
                    ),
                )
                if dry_run:
                    report["status"] = "PASS"
                    report["note"] = (
                        "Dry-run validates the complete execution matrix and "
                        "resource plan without acquiring data or fitting models."
                    )
                    resource_path = execution_root / "resource_report.json"
                    resources = final_resource_report(
                        execution_root,
                        report["stages"],
                    )
                    atomic_write_json(resource_path, resources)
                    report["resources"] = {
                        "report": str(resource_path),
                        **resources,
                    }
                    report["report_path"] = str(report_path)
                    atomic_write_json(report_path, report)
                    return report

                _record(
                    report,
                    "data_fetch",
                    (
                        lambda: status_all(protocol_root, cache_root)
                        if inputs_acquired
                        else fetch_all(
                            protocol_root,
                            cache_root,
                            progress=True,
                        )
                    ),
                )
                _record(
                    report,
                    "data_prepare",
                    lambda: prepare_all(protocol_root, cache_root),
                )
                _record(
                    report,
                    "data_verify",
                    lambda: verify_all(protocol_root, cache_root),
                )
                _record(
                    report,
                    "partitions",
                    lambda: run_stage02(
                        execution_root,
                        protocol_root,
                        execution_root / "setup" / "run",
                        execution_root / "setup" / "run" / "dataset_cards",
                        source_root=cache_root,
                    ),
                )
                _record(
                    report,
                    "models_and_predictions",
                    lambda: run_stage03(execution_root, protocol_root),
                )

                task_split_limit = 22 if profile == "semi-full" else None
                _record(
                    report,
                    "policies_propensities_and_masks",
                    lambda: run_stage04(
                        execution_root,
                        protocol_root,
                        max_task_splits=task_split_limit,
                    ),
                )
                primary_mask_rows = int(
                    len(
                        pd.read_parquet(
                            execution_root
                            / "setup"
                            / "run"
                            / "manifests"
                            / "stage04_mask_index.parquet",
                            filters=[("mask_scope", "==", "primary")],
                        )
                    )
                )
                mask_limit = (
                    primary_mask_rows if profile == "semi-full" else None
                )
                _record(
                    report,
                    "metrics_and_decisions",
                    lambda: run_stage05(
                        execution_root,
                        protocol_root,
                        max_masks=mask_limit,
                    ),
                )
            if resume_from_stage is None or resume_from_stage <= 9:
                correction_operation = lambda: run_stage06(
                    execution_root,
                    protocol_root,
                    max_masks=(mask_limit if resume_from_stage is None else None),
                )
                if profile == "full":
                    correction_operation = lambda: _run_with_submitted_value_gate(
                        lambda: run_stage06(
                            execution_root,
                            protocol_root,
                            max_masks=(
                                mask_limit
                                if resume_from_stage is None
                                else None
                            ),
                        ),
                        lambda: verify_stage09_submitted_values(
                            execution_root,
                            package,
                        ),
                    )
                _record(
                    report,
                    "corrections",
                    correction_operation,
                )

            if profile == "full":
                if resume_from_stage is None or resume_from_stage <= 10:
                    _record(
                        report,
                        "intervals_and_stability",
                        lambda: _run_with_submitted_value_gate(
                            lambda: run_stage07(
                                execution_root,
                                protocol_root,
                            ),
                            lambda: verify_stage10_submitted_values(
                                execution_root,
                                package,
                            ),
                        ),
                    )

                if resume_from_stage is None or resume_from_stage <= 11:
                    _record(
                        report,
                        "sensitivity_analysis",
                        lambda: run_stage08(
                            execution_root,
                            protocol_root,
                        ),
                    )
                if resume_from_stage is None or resume_from_stage <= 12:
                    _record(
                        report,
                        "family_aggregation",
                        lambda: run_stage09(execution_root, protocol_root),
                    )
                if resume_from_stage is None or resume_from_stage <= 13:
                    _record(
                        report,
                        "publication_tables",
                        lambda: run_stage10(execution_root, protocol_root),
                    )
                _record(
                    report,
                    "submitted_paper_reproduction",
                    lambda: verify_paper_results(
                        execution_root,
                        package,
                    ),
                )
        else:
            raise ValueError(
                "profile must be one of: quick, semi-full, full"
            )
        report["status"] = "PASS"
    except Exception as exc:
        report["status"] = "FAIL"
        report["error"] = f"{type(exc).__name__}: {exc}"
        failed = next(
            (
                stage
                for stage in reversed(report["stages"])
                if stage.get("status") != "PASS"
            ),
            None,
        )
        if failed is not None:
            failed_blockers = list(failed.get("blockers", []))
            report["failure_summary"] = {
                "stage": failed.get("name"),
                "display_name": failed.get("display_name"),
                "stage_index": failed.get("stage_index"),
                "stage_total": failed.get("stage_total"),
                "remaining_not_run": failed.get("remaining_after"),
                "status": failed.get("status"),
                "primary_blocker": (
                    failed_blockers[0] if failed_blockers else None
                ),
                "additional_blocker_count": max(
                    0,
                    len(failed_blockers) - 1,
                ),
                "blockers": failed_blockers,
                "verification_report": str(report_path),
            }
    if record_only():
        try:
            recorded = summarize_submitted_value_checks(execution_root)
        except Exception as exc:  # the record must not hide the run result
            recorded = {
                "mode": "record",
                "error": f"{type(exc).__name__}: {exc}",
            }
        report["submitted_value_checks"] = recorded
        for line in submitted_value_check_lines(recorded):
            print(f"[slmr-bench] {line}", file=sys.stderr, flush=True)
    resource_path = execution_root / "resource_report.json"
    resources = final_resource_report(execution_root, report["stages"])
    atomic_write_json(resource_path, resources)
    report["resources"] = {
        "report": str(resource_path),
        **resources,
    }
    if continuation_context is not None:
        continuation_result_path = (
            execution_root
            / "setup"
            / "run"
            / "continuation"
            / f"v{CONTINUATION_VERSION}"
            / "continuation_result.json"
        )
        continuation_result = {
            "schema_version": "1.0",
            "status": report["status"],
            "resume_from_stage": resume_from_stage,
            "reused_stages": list(range(1, resume_from_stage)),
            "executed_stages": [
                {
                    "stage_index": item.get("stage_index"),
                    "name": item.get("name"),
                    "status": item.get("status"),
                    "blockers": item.get("blockers", []),
                }
                for item in report["stages"][resume_from_stage - 1:]
            ],
            "parent_provenance_path": continuation_context[
                "provenance_path"
            ],
        }
        atomic_write_json(continuation_result_path, continuation_result)
        report["continuation"]["result_path"] = str(
            continuation_result_path
        )
    report["report_path"] = str(report_path)
    atomic_write_json(report_path, report)
    return report
