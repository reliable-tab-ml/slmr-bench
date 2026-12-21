from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import traceback

from .reference import verify_reference_archive
from .release import scan_release
from .resources import resource_summary
from .verification import run_profile
from .pipeline import run_pipeline
from .paper_results import verify_paper_results
from .paper_contract import verify_paper_contract
from .data_acquisition import (
    fetch_all,
    prepare_all,
    status_all,
    verify_all,
)
from .extension import (
    plan_extension,
    run_extension,
    summarize_extension,
    validate_extension_config,
)
from .hardware import (
    ResourceMonitor,
    final_resource_report,
    hardware_snapshot,
)
from .io import atomic_write_json
from .execution_logging import (
    ExecutionLogCapture,
    execution_log_metadata,
    execution_log_path,
)
from .result_bundle import create_result_bundle
from .checkpoints import acquire_checkpoints, checkpoint_status
from .track import (
    resolve_validation_track_root,
    run_validation_track,
    validation_execution_root,
)

from .submitted_value_checks import (
    summary_lines as submitted_value_check_lines,
)
from .options import (
    SupplementaryRequestError,
    parse_supplementary_items,
    run_supplementary_only,
    supplementary_summary_lines,
    validate_request,
)


PASS_SCOPE_SUMMARIES = {
    "quick": (
        "Quick scope passed: bundled reference and paper-asset integrity; "
        "raw data and model execution were not evaluated."
    ),
    "representative-raw": (
        "Representative-raw scope passed: three raw-to-partition paths; "
        "models and paper results were not evaluated."
    ),
    "semi-full": (
        "Semi-full scope passed: one split per task through registered "
        "models and corrections; full-paper reproduction was not evaluated."
    ),
    "full": (
        "Full scope passed: complete raw-to-paper execution and submitted-"
        "paper comparison."
    ),
}


def _root() -> Path:
    current = Path.cwd().resolve()
    if (current / "configs" / "profiles.json").is_file():
        return current
    source_checkout = Path(__file__).resolve().parents[2]
    if (source_checkout / "configs" / "profiles.json").is_file():
        return source_checkout
    raise RuntimeError(
        "Run this command from the SLMR-Bench repository root or set up an editable install."
    )


def _dataset_counts(result: dict) -> tuple[int, int]:
    preparation = result.get("input_preparation") or {}
    source = preparation.get("verify") or preparation.get("fetch") or {}
    counts = source.get("terminal_status_counts") or {}
    passed = int(counts.get("complete", 0))
    total = int(source.get("task_count", 0))
    if not total:
        total = sum(int(value) for value in counts.values())
    return passed, total


def _human_bytes(value: int | float | None) -> str:
    if value is None:
        return "not recorded"
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(size) < 1024.0 or unit == "TiB":
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} TiB"


def _print_track_summary(result: dict) -> None:
    title = str(result.get("track", "unknown")).upper()
    print(f"\n=== SLMR-BENCH {title} REPRODUCTION ===")
    print(f"Overall          : {result.get('status', 'UNKNOWN')}")
    print(
        "Paper contract   : "
        f"{result.get('paper_contract', {}).get('status', 'UNKNOWN')}"
    )
    print(
        "Hardware record  : "
        f"{result.get('hardware', {}).get('status', 'UNKNOWN')}"
    )
    recorded_checks = [
        step["submitted_value_checks"]
        for step in result.get("steps", [])
        if isinstance(step, dict) and step.get("submitted_value_checks")
    ]
    recorded_failures = sum(
        int(item.get("recorded_failures", 0) or 0)
        for item in recorded_checks
    )
    for item in recorded_checks:
        for line in submitted_value_check_lines(item):
            print(f"Record-only mode : {line}")
    if result.get("status") == "PASS" and recorded_failures:
        print(
            "Verdict scope    : Execution completed in record-only mode "
            "with recorded submitted-value failures; this is not a pass "
            "against the submitted values."
        )
    elif result.get("status") == "PASS":
        if result.get("execution_kind") == "dry_run":
            print(
                "Verdict scope    : Planning-only preflight passed; "
                "datasets, checkpoints, models, and scientific result "
                "comparison were not executed."
            )
        else:
            print(
                "Verdict scope    : "
                + PASS_SCOPE_SUMMARIES.get(
                    str(result.get("track")),
                    "Declared reproduction scope passed.",
                )
            )

    passed, total = _dataset_counts(result)
    if total:
        print(f"Datasets         : {passed}/{total} PASS")
    checkpoints = (
        result.get("checkpoint_status", {}).get("checkpoints") or []
    )
    if checkpoints and result.get("execution_kind") == "dry_run":
        print("Checkpoints      : NOT EVALUATED (dry-run)")
    elif checkpoints:
        checkpoint_passed = sum(
            row.get("status") == "PASS" for row in checkpoints
        )
        print(
            f"Checkpoints      : {checkpoint_passed}/"
            f"{len(checkpoints)} PASS"
        )

    steps = result.get("steps") or []
    if steps:
        print("\nExecution")
        for step in steps:
            status = step.get("status", "UNKNOWN")
            name = step.get("name", "unknown")
            print(f"  [{status}] {name}")
            if step.get("stage_total"):
                print(
                    f"    Completed     : "
                    f"{step.get('completed_stages', 0)}/"
                    f"{step['stage_total']} stages"
                )
            if step.get("failed_stage"):
                index = step.get("failed_stage_index")
                total = step.get("stage_total")
                stage_prefix = (
                    f"{int(index):02d}/{int(total):02d} "
                    if index and total
                    else ""
                )
                display = step.get("failed_stage_display_name")
                print(
                    f"    Failed stage : {stage_prefix}"
                    f"{step['failed_stage']}"
                    + (f" - {display}" if display else "")
                )
                print(
                    f"    Not run      : "
                    f"{step.get('remaining_not_run', 0)} stages"
                )
            blockers = list(step.get("blockers") or [])
            primary = step.get("primary_blocker") or (
                blockers[0] if blockers else None
            )
            if primary:
                print(f"    Root cause   : {primary}")
            additional = int(
                step.get("additional_blocker_count")
                or max(0, len(blockers) - (1 if primary else 0))
            )
            if additional:
                print(
                    f"    More details : {additional} additional reasons "
                    "in the JSON report"
                )
            if step.get("report_path"):
                print(f"    Report       : {step['report_path']}")

    resource_rows = [
        step.get("resources") or {}
        for step in steps
        if step.get("resources")
    ]
    if resource_rows:
        resources = resource_rows[-1]
        print("\nResource usage")
        elapsed = resources.get("elapsed_seconds")
        print(
            "  Stage elapsed  : "
            + (
                f"{float(elapsed):.2f} seconds"
                if elapsed is not None
                else "not recorded"
            )
        )
        print(
            "  Peak process   : "
            f"{_human_bytes(resources.get('peak_process_tree_rss_bytes'))}"
        )
        print(
            "  Peak GPU VRAM  : "
            f"{int(resources.get('peak_device_wide_vram_mib') or 0)} MiB"
        )
        print(
            "  Peak GPU util. : "
            f"{int(resources.get('peak_device_wide_gpu_percent') or 0)}%"
        )
        print(
            "  Disk read/write: "
            f"{_human_bytes(resources.get('system_disk_read_bytes'))} / "
            f"{_human_bytes(resources.get('system_disk_write_bytes'))}"
        )
        if resources.get("resource_report"):
            print(f"  Report         : {resources['resource_report']}")

    bundles = result.get("bundles") or []
    if bundles:
        print("\nReview bundles")
        for bundle in bundles:
            bundle_status = (
                "CREATED"
                if bundle.get("status") == "PASS"
                else bundle.get("status", "UNKNOWN")
            )
            print(
                f"  [{bundle_status}] "
                f"{bundle.get('bundle')}"
            )
            if bundle.get("bundle_sha256"):
                print(f"    SHA-256      : {bundle['bundle_sha256']}")

    actions = result.get("action_required") or []
    notices = result.get("notices") or []
    if notices:
        print("\nNotices")
        for notice in notices:
            print(f"  - {notice}")
    if actions:
        print("\nNext action")
        for action in actions:
            print(f"  - {action}")

    print("\nReports")
    print(f"  Track          : {result.get('report_path')}")
    execution_log = result.get("execution_log") or {}
    if execution_log.get("path"):
        print(f"  Execution log  : {execution_log['path']}")
    print("  Detailed JSON is preserved in the report above.")


def _validate_track_command(args: argparse.Namespace) -> str:
    parts = [
        "slmr-bench",
        "validate-track",
        "--track",
        str(args.track),
    ]
    for option, attribute in (
        ("--run-root", "run_root"),
        ("--data-root", "data_root"),
        ("--checkpoint-root", "checkpoint_root"),
        ("--paper-pdf", "paper_pdf"),
        (
            "--continuation-parent-package-root",
            "continuation_parent_package_root",
        ),
    ):
        value = getattr(args, attribute, None)
        if value is not None:
            parts.extend((option, str(value)))
    value = getattr(args, "supplementary", None)
    if value is not None:
        parts.append("--supplementary")
        if value != "all":
            parts.append(str(value))
    if getattr(args, "supplementary_only", False):
        parts.append("--supplementary-only")
    if args.dry_run:
        parts.append("--dry-run")
    if getattr(args, "resume_from_stage", None) is not None:
        parts.extend(
            ("--resume-from-stage", str(args.resume_from_stage))
        )
    if args.json:
        parts.append("--json")
    return " ".join(parts)


def _run_validate_track_command(
    root: Path,
    args: argparse.Namespace,
) -> int:
    try:
        supplementary = parse_supplementary_items(args.supplementary)
        validate_request(
            args.track,
            supplementary=supplementary,
            supplementary_only=args.supplementary_only,
            dry_run=args.dry_run,
            resume_from_stage=args.resume_from_stage,
            run_root=args.run_root,
        )
    except SupplementaryRequestError as exc:
        # A request that cannot be honoured ends here; nothing is written.
        print(f"slmr-bench validate-track: error: {exc}", file=sys.stderr)
        return 2
    track_root = resolve_validation_track_root(
        root,
        args.track,
        args.run_root,
    )
    execution_root = validation_execution_root(track_root, args.track)
    log_path = execution_log_path(track_root, args.track)
    result: dict | None = None
    status = "ERROR"
    exit_code = 1
    with ExecutionLogCapture(
        log_path,
        track=args.track,
        command=_validate_track_command(args),
        package_root=root,
        track_root=track_root,
    ) as capture:
        try:
            if args.supplementary_only:
                result = run_supplementary_only(
                    root,
                    args.track,
                    args.run_root,
                    items=supplementary,
                    data_root=args.data_root,
                    checkpoint_root=args.checkpoint_root,
                )
            else:
                result = run_validation_track(
                    root,
                    args.track,
                    run_root=args.run_root,
                    data_root=args.data_root,
                    checkpoint_root=args.checkpoint_root,
                    paper_pdf=args.paper_pdf,
                    dry_run=args.dry_run,
                    resume_from_stage=args.resume_from_stage,
                    continuation_parent_package_root=(
                        args.continuation_parent_package_root
                    ),
                    supplementary=supplementary,
                )
            result["execution_log"] = {
                "path": str(log_path),
                "captures": [
                    "stdout",
                    "stderr",
                    "progress",
                    "warnings",
                    "structured_stage_logs",
                ],
            }
            atomic_write_json(Path(result["report_path"]), result)
            if args.json:
                print(
                    json.dumps(
                        result,
                        indent=2,
                        ensure_ascii=False,
                        default=str,
                    )
                )
            elif args.supplementary_only:
                print(f"\nSupplementary-only run on {result['run_root']}")
                for line in supplementary_summary_lines(result["supplementary"]):
                    print(line)
                print(f"  Report         : {result['report_path']}")
            else:
                _print_track_summary(result)
                for line in supplementary_summary_lines(
                    result.get("supplementary") or {}
                ):
                    print(line)
            status = str(result.get("status", "PASS"))
            supplementary_status = str(
                (result.get("supplementary") or {}).get("status", "PASS")
            )
            exit_code = (
                (0 if supplementary_status == "PASS" else 1)
                if status == "PASS"
                else 2
                if status == "INPUT_REQUIRED"
                else 1
            )
        except Exception:
            traceback.print_exc()
        finally:
            capture.append_stage_logs(execution_root)
            capture.finish(status=status, exit_code=exit_code)

    if result is not None:
        result["execution_log"] = execution_log_metadata(log_path)
        atomic_write_json(Path(result["report_path"]), result)
    return exit_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="slmr-bench")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("profiles", help="list verification profiles")
    commands.add_parser("resources", help="show resolved CPU/GPU settings")
    reference = commands.add_parser("verify-reference", help="verify bundled result tables")
    reference.add_argument("--archive", type=Path)
    data = commands.add_parser("verify-data", help="run a raw-to-partition profile")
    data.add_argument("--profile", default="representative_raw")
    data.add_argument("--data-root", type=Path)
    data.add_argument("--output-root", type=Path)
    pipeline = commands.add_parser(
        "run",
        help="run quick, semi-full, or full end-to-end verification",
    )
    pipeline.add_argument(
        "--profile",
        choices=("quick", "semi-full", "full"),
        required=True,
    )
    pipeline.add_argument("--run-root", type=Path)
    pipeline.add_argument("--data-root", type=Path)
    pipeline.add_argument("--checkpoint-root", type=Path)
    pipeline.add_argument(
        "--dry-run",
        action="store_true",
        help="validate the execution matrix and resources only",
    )
    boundary = commands.add_parser("check-release", help="scan the package boundary")
    boundary.add_argument("--root", type=Path)
    paper = commands.add_parser(
        "verify-paper",
        help="project a completed full run and compare every submitted result",
    )
    paper.add_argument("--run-root", type=Path, required=True)
    reproduce = commands.add_parser(
        "reproduce",
        help="run a submitted-paper verification profile",
    )
    reproduce.add_argument(
        "--profile",
        choices=("quick", "representative-raw", "semi-full", "full"),
        required=True,
    )
    reproduce.add_argument("--run-root", type=Path)
    reproduce.add_argument("--data-root", type=Path)
    reproduce.add_argument("--checkpoint-root", type=Path)
    reproduce.add_argument("--dry-run", action="store_true")

    inputs = commands.add_parser(
        "inputs",
        help="inspect, acquire, or verify external paper inputs",
    )
    input_commands = inputs.add_subparsers(
        dest="inputs_command",
        required=True,
    )
    for name in ("status", "fetch", "verify"):
        item = input_commands.add_parser(name)
        item.add_argument("--data-root", type=Path)
    checkpoint_input = input_commands.add_parser(
        "checkpoints",
        help="check the two pinned foundation-model checkpoint files",
    )
    checkpoint_input.add_argument(
        "--checkpoint-root",
        type=Path,
    )
    checkpoint_input.add_argument("--status-only", action="store_true")

    contract = commands.add_parser(
        "paper-contract",
        help="verify the machine-readable submitted-paper contract",
    )
    contract.add_argument("--paper-pdf", type=Path)

    hardware = commands.add_parser(
        "hardware",
        help="record hardware and resource-control settings",
    )
    hardware.add_argument("--work-root", type=Path)
    hardware.add_argument(
        "--mode",
        choices=("quick", "representative-raw", "semi-full", "full"),
    )

    track = commands.add_parser(
        "validate-track",
        help=(
            "run one submitted-paper reproduction mode with its "
            "validation hardware contract"
        ),
    )
    track.add_argument(
        "--track",
        choices=("quick", "representative-raw", "semi-full", "full"),
        required=True,
    )
    track.add_argument("--run-root", type=Path)
    track.add_argument("--data-root", type=Path)
    track.add_argument("--checkpoint-root", type=Path)
    track.add_argument("--paper-pdf", type=Path)
    track.add_argument("--dry-run", action="store_true")
    track.add_argument(
        "--resume-from-stage",
        type=int,
        choices=(9,),
        help=(
            "reuse hash-verified Full Stages 1-8 and rerun corrected "
            "paper-contract Stages 9-14"
        ),
    )
    track.add_argument(
        "--continuation-parent-package-root",
        type=Path,
        help=(
            "resolve the immutable parent release package at this local "
            "path when its recorded package_root belongs to another host; "
            "valid only with --resume-from-stage 9"
        ),
    )
    track.add_argument(
        "--supplementary",
        nargs="?",
        const="all",
        default=None,
        metavar="ITEMS",
        help=(
            "after the main computation, compute the seven additional "
            "analyses (calibration, concentration, "
            "deterministic_stress, oracle_mnar, self_triggered, fairness, "
            "dedup) into <run-root>-supplementary/. Developer use: a "
            "comma-separated ITEMS list selects items"
        ),
    )
    track.add_argument(
        "--supplementary-only",
        action="store_true",
        help=(
            "skip the main computation and compute only the supplementary "
            "analyses (all seven, or the ITEMS given with --supplementary) "
            "on the finished run folder given by --run-root"
        ),
    )
    track.add_argument(
        "--json",
        action="store_true",
        help="print the complete machine-readable report to stdout",
    )

    bundle = commands.add_parser(
        "bundle-results",
        help="create a compact review bundle without raw or row-level data",
    )
    bundle.add_argument("--run-root", type=Path, required=True)
    bundle.add_argument("--output", type=Path)

    extend = commands.add_parser(
        "extend",
        help="validate or run an isolated binary-tabular extension",
    )
    extension_commands = extend.add_subparsers(
        dest="extension_command",
        required=True,
    )
    for name in ("validate", "plan"):
        item = extension_commands.add_parser(name)
        item.add_argument("config", type=Path)
    extension_run = extension_commands.add_parser("run")
    extension_run.add_argument("config", type=Path)
    extension_run.add_argument("--run-root", type=Path, required=True)
    extension_run.add_argument("--data-root", type=Path, required=True)
    extension_run.add_argument("--model-root", type=Path, required=True)
    extension_summary = extension_commands.add_parser("summarize")
    extension_summary.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args(argv)
    root = _root()

    if args.command == "validate-track":
        return _run_validate_track_command(root, args)

    if args.command == "profiles":
        result = json.loads((root / "configs" / "profiles.json").read_text(encoding="utf-8"))
    elif args.command == "resources":
        result = resource_summary(root / "configs" / "resources.json")
    elif args.command == "verify-reference":
        archive = args.archive or root / "reference" / "reference_results.zip"
        result = verify_reference_archive(archive)
    elif args.command == "verify-data":
        output = args.output_root
        result = run_profile(
            root,
            args.profile,
            raw_root=args.data_root,
            prepared_root=output / "prepared" if output else None,
            reports_root=output / "reports" if output else None,
        )
    elif args.command == "run":
        result = run_pipeline(
            root,
            args.profile,
            run_root=args.run_root,
            data_root=args.data_root,
            checkpoint_root=args.checkpoint_root,
            dry_run=args.dry_run,
        )
    elif args.command == "verify-paper":
        result = verify_paper_results(args.run_root, root)
    elif args.command == "reproduce":
        if args.profile == "representative-raw":
            run_root = (
                args.run_root.resolve()
                if args.run_root is not None
                else (root / "runs" / "representative_raw").resolve()
            )
            data_root = (
                args.data_root.resolve()
                if args.data_root is not None
                else run_root / "cache" / "raw"
            )
            run_root.mkdir(parents=True, exist_ok=True)
            with ResourceMonitor(run_root) as monitor:
                profile_result = run_profile(
                    root,
                    "representative_raw",
                    raw_root=data_root,
                    prepared_root=run_root / "prepared",
                    reports_root=run_root / "reports",
                )
            stage = {
                "name": "representative_raw",
                "status": profile_result["status"],
                "counts": {
                    "tasks": profile_result["task_count"],
                    "passed": profile_result["passed"],
                },
                "resources": monitor.summary(),
            }
            resources = final_resource_report(run_root, [stage])
            atomic_write_json(run_root / "resource_report.json", resources)
            result = {
                **profile_result,
                "stages": [stage],
                "resources": resources,
                "report_path": str(
                    run_root / "reports" / "representative_raw.json"
                ),
            }
            atomic_write_json(run_root / "verification_report.json", result)
        else:
            result = run_pipeline(
                root,
                args.profile,
                run_root=args.run_root,
                data_root=args.data_root,
                checkpoint_root=args.checkpoint_root,
                dry_run=args.dry_run,
            )
    elif args.command == "inputs":
        protocol_root = root / "protocol"
        data_root = (
            getattr(args, "data_root", None)
            or root / "data" / "datasets"
        )
        if args.inputs_command == "status":
            result = status_all(protocol_root, data_root)
        elif args.inputs_command == "fetch":
            result = fetch_all(protocol_root, data_root, progress=True)
        elif args.inputs_command == "verify":
            prepare_all(protocol_root, data_root)
            result = verify_all(protocol_root, data_root)
        else:
            if args.status_only:
                result = checkpoint_status(root, args.checkpoint_root)
            else:
                result = acquire_checkpoints(root, args.checkpoint_root)
    elif args.command == "paper-contract":
        result = verify_paper_contract(
            root,
            paper_pdf=args.paper_pdf,
        )
    elif args.command == "hardware":
        snapshot = hardware_snapshot(args.work_root or root)
        result = {
            "status": "PASS",
            "snapshot": snapshot,
            "requested_reproduction_mode": args.mode,
        }
        if args.mode:
            profiles = json.loads(
                (root / "configs" / "hardware_profiles.json").read_text(
                    encoding="utf-8"
                )
            )
            result["mode_contract"] = profiles["execution_modes"][args.mode]
    elif args.command == "bundle-results":
        result = create_result_bundle(
            args.run_root,
            args.output,
        )
    elif args.command == "extend":
        if args.extension_command == "validate":
            result = validate_extension_config(args.config)
        elif args.extension_command == "plan":
            result = plan_extension(args.config)
        elif args.extension_command == "run":
            result = run_extension(
                args.config,
                run_root=args.run_root,
                data_root=args.data_root,
                model_root=args.model_root,
            )
        else:
            result = summarize_extension(args.run_root)
    else:
        result = scan_release(args.root or root)

    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    status = result.get("status", "PASS")
    if status == "PASS":
        return 0
    return 2 if status == "INPUT_REQUIRED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
