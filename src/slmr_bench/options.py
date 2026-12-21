"""Post-run option ``supplementary``: the seven additional analyses.

The option is a set of items computed after the main computation from its
stored outputs. The rules, in the order they are enforced here:

* the option starts only when the main computation of the run folder is
  complete;
* the option reads the main run folder and never writes into it; every file
  of the main run folder is hashed before and after the option and the two
  inventories must be identical;
* results go to a sibling folder of the run root
  (``<run-root>-supplementary/``), one sub-folder per item;
* each item leaves its result tables, and a ``summary.json`` that names the
  item, the main run it read and the row counts;
* no item compares anything with submitted values, so nothing here can stop
  on such a comparison.

The same code path serves a run that computes the option right after the
main computation and a run that computes only the option on a finished folder
(``--supplementary-only``).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from typing import Any, Callable
import json
import sys
import time
import traceback

from .edition import EDITION
from .hashing import sha256_file, sha256_json
from .io import atomic_write_json
from .submitted_value_checks import RECORD


SUPPLEMENTARY = "supplementary"
SUPPLEMENTARY_ITEMS = (
    "calibration",
    "concentration",
    "deterministic_stress",
    "oracle_mnar",
    "self_triggered",
    "fairness",
    "dedup",
)

# Tracks that run the scientific stages; the option exists only there.
SCIENTIFIC_TRACKS = ("semi-full", "full")

OPTION_REPORT_VERSION = "option-report-v1"
ITEM_SUMMARY_VERSION = "option-item-summary-v1"
FINAL_COMPARISON_STAGE = "submitted_paper_reproduction"
EXCLUDED_FINGERPRINT_PARTS = {"cache", "__pycache__"}

# item -> (module, function). Imported only when the item runs.
ITEM_RUNNERS: dict[str, tuple[str, str]] = {
    "calibration": ("slmr_bench.supplementary_tables", "run_calibration"),
    "concentration": ("slmr_bench.supplementary_masks", "run_concentration"),
    "deterministic_stress": (
        "slmr_bench.supplementary_masks",
        "run_deterministic_stress",
    ),
    "oracle_mnar": ("slmr_bench.supplementary_masks", "run_oracle_mnar"),
    "self_triggered": ("slmr_bench.supplementary_masks", "run_self_triggered"),
    "fairness": ("slmr_bench.supplementary_tables", "run_fairness"),
    "dedup": ("slmr_bench.supplementary_tables", "run_dedup"),
}


class SupplementaryRequestError(ValueError):
    """A combination of track and option flags that is not accepted."""


@dataclass(frozen=True)
class OptionContext:
    """Everything one option item may read and the one place it may write.

    ``main_root`` is the execution root of the finished main computation
    (``<run-root>/<track>``): read-only. ``item_root`` is the item's own
    output folder and the only place the item writes to. ``data_root`` is the
    dataset cache (the folder that holds one sub-folder per task) and
    ``checkpoint_root`` the foundation-model checkpoint folder; only an item
    that fits models again needs them.
    """

    package_root: Path
    protocol_root: Path
    track: str
    option: str
    item: str
    main_root: Path
    item_root: Path
    data_root: Path | None = None
    checkpoint_root: Path | None = None


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _log(message: str) -> None:
    print(f"[slmr-bench] {message}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- request
def parse_supplementary_items(
    value: str | bool | None,
) -> tuple[str, ...] | None:
    """Resolve the ``--supplementary`` value to the items it selects.

    ``None`` or ``False`` means the option is off. ``True``, an empty string
    or ``all`` selects every item. A comma-separated list selects those items
    in the registered order.
    """

    if value is None or value is False:
        return None
    known = SUPPLEMENTARY_ITEMS
    if value is True:
        return known
    text = str(value).strip()
    if text in {"", "all"}:
        return known
    requested = [item.strip() for item in text.split(",") if item.strip()]
    unknown = [item for item in requested if item not in known]
    if unknown or not requested:
        raise SupplementaryRequestError(
            f"Unknown {SUPPLEMENTARY} item(s): {', '.join(unknown) or text!r}; "
            f"known items: {', '.join(known)}"
        )
    return tuple(item for item in known if item in requested)


def supplementary_root(track_root: str | Path) -> Path:
    """Sibling folder of the run root that holds the option's results."""

    root = Path(track_root).resolve()
    return root.parent / f"{root.name}-{SUPPLEMENTARY}"


def validate_request(
    track: str,
    *,
    supplementary: tuple[str, ...] | None = None,
    supplementary_only: bool = False,
    dry_run: bool = False,
    resume_from_stage: int | None = None,
    run_root: str | Path | None = None,
) -> None:
    """Refuse combinations that cannot be honoured.

    Nothing is silently ignored: a request this function accepts is carried
    out in full.
    """

    if track not in SCIENTIFIC_TRACKS:
        used = []
        if supplementary is not None:
            used.append("--supplementary")
        if supplementary_only:
            used.append("--supplementary-only")
        if used:
            raise SupplementaryRequestError(
                f"{', '.join(used)} is accepted only with --track semi-full "
                f"or --track full; track {track!r} runs no scientific stage "
                "that the option could act on"
            )
        return
    if supplementary_only:
        if run_root is None:
            raise SupplementaryRequestError(
                "--supplementary-only needs --run-root pointing at a finished "
                "main computation"
            )
        if dry_run or resume_from_stage is not None:
            raise SupplementaryRequestError(
                "--supplementary-only cannot be combined with --dry-run or "
                "--resume-from-stage"
            )
    elif supplementary is not None and dry_run:
        raise SupplementaryRequestError(
            "--supplementary needs a completed main computation and cannot be "
            "combined with --dry-run"
        )


# ---------------------------------------------------------------- main computation state
def main_computation_state(
    execution_root: str | Path,
    track: str,
) -> dict[str, Any]:
    """Say whether a run folder holds a complete main computation.

    Complete means: the pipeline report exists for this track, was not a dry
    run, and every stage passed. One exception follows from the record-only
    switch: when the submitted-value checks ran record-only, a final
    comparison stage that reports differences does not make the computation
    incomplete, because that stage computes nothing and only compares.
    """

    root = Path(execution_root).resolve()
    report_path = root / "verification_report.json"
    state: dict[str, Any] = {
        "complete": False,
        "execution_root": str(root),
        "report_path": str(report_path),
        "status": None,
        "reason": None,
    }
    if track not in SCIENTIFIC_TRACKS:
        state["reason"] = f"track {track!r} has no main computation for the option"
        return state
    if not report_path.is_file():
        state["reason"] = "verification_report.json is missing"
        return state
    report = json.loads(report_path.read_text(encoding="utf-8"))
    state["status"] = report.get("status")
    state["edition"] = report.get("edition")
    state["submitted_value_checks_mode"] = report.get(
        "submitted_value_checks_mode"
    )
    if report.get("profile") != track:
        state["reason"] = (
            f"the folder holds a {report.get('profile')!r} run, not {track!r}"
        )
        return state
    if report.get("dry_run"):
        state["reason"] = "the folder holds a dry run"
        return state
    stages = list(report.get("stages") or [])
    planned = list(report.get("stage_plan") or [])
    executed = [str(stage.get("name")) for stage in stages]
    if planned and executed != planned:
        state["reason"] = (
            f"{len(executed)} of {len(planned)} stages were executed"
        )
        return state
    not_passed = [
        str(stage.get("name"))
        for stage in stages
        if stage.get("status") != "PASS"
    ]
    if not not_passed and report.get("status") == "PASS":
        state["complete"] = True
        state["reason"] = "all stages passed"
        return state
    if (
        not_passed == [FINAL_COMPARISON_STAGE]
        and report.get("submitted_value_checks_mode") == RECORD
    ):
        state["complete"] = True
        state["final_comparison_recorded_differences"] = True
        state["reason"] = (
            "all computing stages passed; the final comparison with the "
            "submitted values reported differences in record-only mode"
        )
        return state
    state["reason"] = "stages not passed: " + ", ".join(not_passed or ["unknown"])
    return state


# ---------------------------------------------------------------- main outputs inventory
def fingerprint_main_outputs(execution_root: str | Path) -> dict[str, Any]:
    """Hash every file of the main run folder (dataset caches excluded)."""

    root = Path(execution_root).resolve()
    files: list[dict[str, Any]] = []
    total_bytes = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if set(relative.parts) & EXCLUDED_FINGERPRINT_PARTS:
            continue
        size = path.stat().st_size
        total_bytes += size
        files.append(
            {
                "path": relative.as_posix(),
                "bytes": size,
                "sha256": sha256_file(path),
            }
        )
    return {
        "file_count": len(files),
        "total_bytes": total_bytes,
        "aggregate_sha256": sha256_json(files),
        "files": files,
    }


def _fingerprint_difference(
    before: dict[str, Any],
    after: dict[str, Any],
) -> list[dict[str, Any]]:
    left = {item["path"]: item for item in before["files"]}
    right = {item["path"]: item for item in after["files"]}
    changes: list[dict[str, Any]] = []
    for path in sorted(set(left) | set(right)):
        if path not in right:
            changes.append({"path": path, "change": "removed"})
        elif path not in left:
            changes.append({"path": path, "change": "added"})
        elif left[path]["sha256"] != right[path]["sha256"]:
            changes.append({"path": path, "change": "modified"})
    return changes


# ---------------------------------------------------------------- running items
def _resolve_runner(item: str) -> Callable[[OptionContext], dict[str, Any]]:
    module_name, function_name = ITEM_RUNNERS[item]
    return getattr(import_module(module_name), function_name)


def _item_summaries(root: Path) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for item in SUPPLEMENTARY_ITEMS:
        path = root / item / "summary.json"
        if path.is_file():
            summaries[item] = json.loads(path.read_text(encoding="utf-8"))
    return summaries


def _run_item(context: OptionContext, position: int, total: int) -> dict[str, Any]:
    prefix = f"[{context.option}] [{position}/{total} {context.item}]"
    _log(f"{prefix} [START]")
    started_at = _utc_now()
    started = time.monotonic()
    context.item_root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "summary_version": ITEM_SUMMARY_VERSION,
        "option": context.option,
        "item": context.item,
        "track": context.track,
        "edition": EDITION,
        "main_run_root": str(context.main_root),
        "item_root": str(context.item_root),
        "started_at_utc": started_at,
    }
    try:
        result = dict(_resolve_runner(context.item)(context))
        summary.update(result)
        summary.setdefault("status", "PASS")
    except Exception as exc:  # one failing item must not hide the others
        summary["status"] = "FAIL"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        summary["traceback"] = traceback.format_exc()
    summary["finished_at_utc"] = _utc_now()
    summary["elapsed_seconds"] = round(time.monotonic() - started, 3)
    atomic_write_json(context.item_root / "summary.json", summary)
    detail = (
        f"rows={summary.get('rows')}"
        if summary["status"] == "PASS"
        else str(summary.get("error") or summary.get("reason") or "")
    )
    _log(
        f"{prefix} [{summary['status']}] "
        f"elapsed={summary['elapsed_seconds']:.1f}s | {detail}"
    )
    return summary


def _run_option(
    items: tuple[str, ...],
    *,
    package_root: Path,
    track: str,
    track_root: Path,
    execution_root: Path,
    data_root: Path | None,
    checkpoint_root: Path | None,
) -> dict[str, Any]:
    option = SUPPLEMENTARY
    root = supplementary_root(track_root)
    root.mkdir(parents=True, exist_ok=True)
    _log(f"[{option}] {len(items)} item(s); results in {root}")
    _log(f"[{option}] hashing the main run folder (before)")
    before = fingerprint_main_outputs(execution_root)
    executed: list[dict[str, Any]] = []
    for position, item in enumerate(items, start=1):
        executed.append(
            _run_item(
                OptionContext(
                    package_root=package_root,
                    protocol_root=package_root / "protocol",
                    track=track,
                    option=option,
                    item=item,
                    main_root=execution_root,
                    item_root=root / item,
                    data_root=data_root,
                    checkpoint_root=checkpoint_root,
                ),
                position,
                len(items),
            )
        )
    _log(f"[{option}] hashing the main run folder (after)")
    after = fingerprint_main_outputs(execution_root)
    changes = _fingerprint_difference(before, after)
    failed = [item["item"] for item in executed if item.get("status") != "PASS"]
    blockers = [f"item_failed:{item}" for item in failed]
    if changes:
        blockers.append(f"main_outputs_changed:{len(changes)}")
    report = {
        "report_version": OPTION_REPORT_VERSION,
        "option": option,
        "status": "PASS" if not blockers else "FAIL",
        "blockers": blockers,
        "track": track,
        "edition": EDITION,
        "generated_at_utc": _utc_now(),
        "main_run_root": str(execution_root),
        "option_root": str(root),
        "items_requested": list(items),
        "items_registered": list(SUPPLEMENTARY_ITEMS),
        "main_outputs": {
            "unchanged": not changes,
            "file_count": before["file_count"],
            "total_bytes": before["total_bytes"],
            "aggregate_sha256_before": before["aggregate_sha256"],
            "aggregate_sha256_after": after["aggregate_sha256"],
            "changes": changes,
        },
        # Every item summary present in the folder, also from earlier calls.
        "items": {
            name: {
                key: value
                for key, value in summary.items()
                if key != "traceback"
            }
            for name, summary in _item_summaries(root).items()
        },
        "report_path": str(root / "option_report.json"),
    }
    atomic_write_json(root / "option_report.json", report)
    atomic_write_json(root / "main_outputs_inventory.json", before)
    _log(
        f"[{option}] [{report['status']}] "
        f"main outputs unchanged={not changes} | "
        f"items passed={len(executed) - len(failed)}/{len(executed)}"
    )
    return report


def run_supplementary(
    package_root: str | Path,
    track: str,
    track_root: str | Path,
    *,
    items: tuple[str, ...] | None = None,
    data_root: str | Path | None = None,
    checkpoint_root: str | Path | None = None,
) -> dict[str, Any]:
    """Run the requested items of the option on the finished main computation."""

    package = Path(package_root).resolve()
    root = Path(track_root).resolve()
    execution_root = root / track
    state = main_computation_state(execution_root, track)
    result: dict[str, Any] = {
        "status": "PASS",
        "requested": list(items) if items is not None else None,
        "main_computation": state,
        "report": None,
        "blockers": [],
    }
    if items is None:
        return result
    if not state["complete"]:
        result["status"] = "FAIL"
        result["blockers"] = [f"main_computation_not_complete:{state['reason']}"]
        _log(
            f"[{SUPPLEMENTARY}] not started: the main computation is not "
            f"complete ({state['reason']})"
        )
        return result
    report = _run_option(
        items,
        package_root=package,
        track=track,
        track_root=root,
        execution_root=execution_root,
        data_root=Path(data_root).resolve() if data_root is not None else None,
        checkpoint_root=(
            Path(checkpoint_root).resolve()
            if checkpoint_root is not None
            else None
        ),
    )
    result["report"] = {
        key: value
        for key, value in report.items()
        if key not in {"items_registered"}
    }
    if report["status"] != "PASS":
        result["status"] = "FAIL"
        result["blockers"].extend(report["blockers"])
    return result


def run_supplementary_only(
    package_root: str | Path,
    track: str,
    run_root: str | Path,
    *,
    items: tuple[str, ...] | None = None,
    data_root: str | Path | None = None,
    checkpoint_root: str | Path | None = None,
) -> dict[str, Any]:
    """Compute the option on a finished run folder without touching it.

    ``items`` defaults to every item. Dataset and checkpoint locations
    default to the ones the main computation recorded.
    """

    package = Path(package_root).resolve()
    root = Path(run_root).resolve()
    execution_root = root / track
    if not execution_root.is_dir():
        raise SupplementaryRequestError(
            f"--supplementary-only: {execution_root} does not exist; "
            "--run-root must be the run root of a finished main computation "
            "of this track"
        )
    track_report_path = root / "track_report.json"
    track_report = (
        json.loads(track_report_path.read_text(encoding="utf-8"))
        if track_report_path.is_file()
        else {}
    )
    if data_root is None and track_report.get("data_root"):
        data_root = Path(str(track_report["data_root"])) / "datasets"
    if checkpoint_root is None and track_report.get("checkpoint_root"):
        checkpoint_root = Path(str(track_report["checkpoint_root"]))
    supplementary = run_supplementary(
        package,
        track,
        root,
        items=SUPPLEMENTARY_ITEMS if items is None else items,
        data_root=data_root,
        checkpoint_root=checkpoint_root,
    )
    report_path = root / "supplementary_only_report.json"
    result = {
        "schema_version": "1.0",
        "track": track,
        "status": supplementary["status"],
        "execution_kind": "supplementary_only",
        "edition": EDITION,
        "generated_at_utc": _utc_now(),
        "run_root": str(root),
        "data_root": str(data_root) if data_root is not None else None,
        "checkpoint_root": (
            str(checkpoint_root) if checkpoint_root is not None else None
        ),
        SUPPLEMENTARY: supplementary,
        "report_path": str(report_path),
    }
    atomic_write_json(report_path, result)
    return result


def supplementary_summary_lines(result: dict[str, Any]) -> list[str]:
    """Short human-readable lines for the end of a command."""

    lines: list[str] = []
    if not result or not result.get("requested"):
        return lines
    lines.append(f"Supplementary: {result.get('status')}")
    for blocker in result.get("blockers", []):
        lines.append(f"  blocker: {blocker}")
    report = result.get("report")
    if report:
        items = report.get("items") or {}
        passed = sum(1 for item in items.values() if item.get("status") == "PASS")
        lines.append(
            f"  items passed {passed}/{len(items)} | main outputs unchanged="
            f"{(report.get('main_outputs') or {}).get('unchanged')}"
        )
        lines.append(f"    results: {report.get('option_root')}")
        for name in report.get("items_requested", []):
            item = items.get(name) or {}
            lines.append(
                f"    {name}: {item.get('status')} rows={item.get('rows')}"
            )
    return lines
