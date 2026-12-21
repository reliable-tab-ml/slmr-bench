from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import json
import hashlib
import io
import os
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml

from slmr_bench.extension import (
    plan_extension,
    run_extension,
    validate_extension_config,
)
from slmr_bench.device import detect_device_plan
from slmr_bench.checkpoints import acquire_checkpoints
from slmr_bench.cli import _print_track_summary
from slmr_bench.data_acquisition import (
    _fetch_bosch,
    _fetch_mendeley,
    _fetch_openml,
    _http_download,
    _print_automatic_fallbacks,
    acquisition_summary,
    downloader_definition_for,
    fetch_all,
)
from slmr_bench.hardware import hardware_snapshot
from slmr_bench.execution_logging import (
    ExecutionLogCapture,
    execution_log_metadata,
)
from slmr_bench.paper_contract import verify_paper_contract
from slmr_bench.paper_assets import validate_generated_pdf
from slmr_bench.pipeline import _record, _stage_blockers, _stage_plan
from slmr_bench.result_bundle import create_result_bundle
from slmr_bench.registries import load_dataset_registry
from slmr_bench.seeds import _registry_path
from slmr_bench.stage00 import (
    _balanced_foundation_lanes,
    build_execution_matrix,
    _environment_summary,
)
from slmr_bench.stage03 import (
    _balanced_cell_lanes,
    _cell_base_record,
    _claim_shared_gpu_cell,
    _compare_prediction_metrics,
    _partition_scheduler_cells,
    _prediction_cache_key,
    _prediction_guard_contract,
    _shared_gpu_queue,
    default_stage03_paths,
    validate_prediction_frame,
)
from slmr_bench.stage04 import policy_propensity_custom
from slmr_bench.stage04 import (
    _stage03_passed,
    default_stage04_paths,
)
from slmr_bench.track import (
    checkpoint_status,
    resolve_validation_track_root,
    run_validation_track,
    validation_execution_root,
)
from slmr_bench.verification import run_profile


ROOT = Path(__file__).resolve().parents[1]


class PublicV120ContractTests(unittest.TestCase):
    def test_canonical_prediction_matrix_uses_submitted_model_lanes(self) -> None:
        device_plan = {
            "execution_gpu_lanes": ("cuda:0", "cuda:1"),
            "tfm_assignments": {
                "F1": "shared_queue(cuda:0,cuda:1)",
                "F2": "shared_queue(cuda:0,cuda:1)",
            },
        }
        matrix = build_execution_matrix(
            ROOT / "protocol",
            device_plan,
            prediction_scheduler="canonical",
        )
        self.assertEqual(
            set(matrix.loc[matrix["model_id"].eq("F1"), "planned_device_lane"]),
            {"cuda:0"},
        )
        self.assertEqual(
            set(matrix.loc[matrix["model_id"].eq("F2"), "planned_device_lane"]),
            {"cuda:1"},
        )
        self.assertEqual(
            set(
                matrix.loc[
                    matrix["model_id"].isin(["F1", "F2"]),
                    "planned_device_reason",
                ]
            ),
            {"submitted_canonical_model_lane"},
        )

    def test_one_gpu_canonical_matrix_keeps_both_foundation_models_on_gpu0(
        self,
    ) -> None:
        matrix = build_execution_matrix(
            ROOT / "protocol",
            {"execution_gpu_lanes": ("cuda:0",)},
            prediction_scheduler="canonical",
        )
        foundation = matrix[matrix["model_id"].isin(["F1", "F2"])]

        self.assertEqual(set(foundation["planned_device_lane"]), {"cuda:0"})
        self.assertEqual(
            set(foundation["planned_device_reason"]),
            {"submitted_canonical_model_lane"},
        )

    def test_source_has_no_undefined_names(self) -> None:
        from pyflakes.api import checkRecursive
        from pyflakes.reporter import Reporter

        stdout = io.StringIO()
        stderr = io.StringIO()
        checkRecursive(
            [str(ROOT / "src" / "slmr_bench")],
            Reporter(stdout, stderr),
        )
        diagnostics = (stdout.getvalue() + stderr.getvalue()).splitlines()
        undefined = [
            line for line in diagnostics if "undefined name" in line.lower()
        ]

        self.assertEqual(undefined, [], "\n".join(undefined))

    def test_foundation_resource_config_resolves_from_package_not_run_root(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            package = base / "package"
            protocol = package / "protocol"
            run_root = base / "runs" / "official-full" / "full"
            paths = default_stage03_paths(run_root, protocol)
            self.assertEqual(
                paths.resource_config_path,
                package / "configs" / "resources.json",
            )
            self.assertNotEqual(
                paths.resource_config_path,
                run_root / "configs" / "resources.json",
            )

    def test_validate_track_root_and_execution_root_are_mode_scoped(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory)
            full_root = resolve_validation_track_root(
                package,
                "full",
            )
            self.assertEqual(
                full_root,
                package / "runs" / "official-full",
            )
            self.assertEqual(
                validation_execution_root(full_root, "full"),
                full_root / "full",
            )
            representative_root = resolve_validation_track_root(
                package,
                "representative-raw",
            )
            self.assertEqual(
                validation_execution_root(
                    representative_root,
                    "representative-raw",
                ),
                representative_root / "representative_raw",
            )

    def test_execution_log_captures_console_and_structured_stage_logs(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            execution_root = root / "full"
            stage_log = (
                execution_root
                / "setup"
                / "run"
                / "logs"
                / "stage03_model_predictions.log"
            )
            stage_log.parent.mkdir(parents=True)
            stage_log.write_text(
                '{"event":"cell_attempt_failed","error":"exact failure"}\n',
                encoding="utf-8",
            )
            log_path = root / "logs" / "validate-track-full-test.log"
            mirrored_stdout = io.StringIO()
            mirrored_stderr = io.StringIO()
            with ExecutionLogCapture(
                log_path,
                track="full",
                command="slmr-bench validate-track --track full",
                package_root=ROOT,
                track_root=root,
                stdout=mirrored_stdout,
                stderr=mirrored_stderr,
            ) as capture:
                print("visible progress")
                print("visible warning", file=sys.stderr)
                capture.append_stage_logs(execution_root)
                capture.finish(status="FAIL", exit_code=1)
            payload = log_path.read_text(encoding="utf-8")
            self.assertIn("visible progress", payload)
            self.assertIn("visible warning", payload)
            self.assertIn("cell_attempt_failed", payload)
            self.assertIn("exact failure", payload)
            self.assertIn("Final status     : FAIL", payload)
            metadata = execution_log_metadata(log_path)
            self.assertEqual(metadata["bytes"], log_path.stat().st_size)
            self.assertEqual(len(metadata["sha256"]), 64)

    def test_transient_http_error_is_retried_then_downloaded(self) -> None:
        class Response(io.BytesIO):
            status = 200
            headers = {"Content-Type": "application/octet-stream"}

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                self.close()
                return False

        error = HTTPError(
            "https://example.invalid/payload",
            503,
            "Service Temporarily Unavailable",
            None,
            None,
        )
        with tempfile.TemporaryDirectory() as directory, patch(
            "slmr_bench.data_acquisition.urlopen",
            side_effect=[error, Response(b"payload")],
        ) as mocked_urlopen, patch(
            "slmr_bench.data_acquisition.time.sleep",
        ) as mocked_sleep:
            destination = Path(directory) / "payload.bin"
            _http_download(
                "https://example.invalid/payload",
                destination,
                attempts=3,
                label="test payload",
            )
            downloaded = destination.read_bytes()

        self.assertEqual(downloaded, b"payload")
        self.assertEqual(mocked_urlopen.call_count, 2)
        mocked_sleep.assert_called_once_with(1.0)

    def test_non_retryable_http_error_moves_directly_to_fallback(self) -> None:
        spec = next(
            item
            for item in load_dataset_registry(ROOT / "protocol")
            if item.task_id == "M05-T1"
        )
        contracts = json.loads(
            (ROOT / "configs" / "source_contracts.json").read_text(
                encoding="utf-8"
            )
        )
        contract = next(
            item
            for item in contracts["datasets"]
            if item["task_id"] == "M05-T1"
        )
        error = HTTPError(
            "https://data.mendeley.com/api/example",
            403,
            "Forbidden",
            None,
            None,
        )
        with tempfile.TemporaryDirectory() as directory, patch(
            "slmr_bench.data_acquisition.urlopen",
            side_effect=error,
        ) as mocked_urlopen, patch(
            "slmr_bench.data_acquisition.time.sleep",
        ) as mocked_sleep:
            result = _fetch_mendeley(
                spec,
                downloader_definition_for(spec),
                Path(directory),
                contract,
            )

        self.assertEqual(result["terminal_status"], "blocked_external")
        self.assertEqual(
            result["automatic_acquisition_policy"],
            "automatic_first_then_manual_fallback",
        )
        self.assertEqual(result["automatic_attempt_limit"], 3)
        self.assertIn("HTTP Error 403", result["blocker"])
        mocked_urlopen.assert_called_once()
        mocked_sleep.assert_not_called()

    def test_openml_contract_mismatch_moves_to_manual_fallback(self) -> None:
        spec = next(
            item
            for item in load_dataset_registry(ROOT / "protocol")
            if item.task_id == "M04-T1"
        )
        contracts = json.loads(
            (ROOT / "configs" / "source_contracts.json").read_text(
                encoding="utf-8"
            )
        )
        contract = next(
            item
            for item in contracts["datasets"]
            if item["task_id"] == "M04-T1"
        )

        def write_wrong_payload(
            _url: str,
            destination: Path,
            **_kwargs,
        ) -> tuple[int, str]:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"not-the-contracted-arff")
            return 200, "application/octet-stream"

        with tempfile.TemporaryDirectory() as directory, patch(
            "slmr_bench.data_acquisition._http_download",
            side_effect=write_wrong_payload,
        ):
            result = _fetch_openml(
                spec,
                downloader_definition_for(spec),
                Path(directory),
                contract,
            )

        self.assertEqual(result["terminal_status"], "blocked_external")
        self.assertIn("openml_download_contract_mismatch", result["blocker"])

    def test_m04_and_m05_reports_contain_exact_manual_fallbacks(self) -> None:
        specs = load_dataset_registry(ROOT / "protocol")
        results = [
            {
                "task_id": spec.task_id,
                "name": spec.name,
                "terminal_status": (
                    "blocked_external"
                    if spec.task_id in {"M04-T1", "M05-T1"}
                    else "complete"
                ),
                "blocker": (
                    "provider_unavailable"
                    if spec.task_id in {"M04-T1", "M05-T1"}
                    else None
                ),
                "automatic_acquisition_policy": (
                    "automatic_first_then_manual_fallback"
                    if spec.task_id in {"M04-T1", "M05-T1"}
                    else "automatic_with_contract_fallback"
                ),
                "automatic_attempt_limit": (
                    3 if spec.task_id in {"M04-T1", "M05-T1"} else 1
                ),
            }
            for spec in specs
        ]
        with tempfile.TemporaryDirectory() as directory:
            summary = acquisition_summary(
                ROOT / "protocol",
                Path(directory),
                results=results,
            )

        fallbacks = {
            item["task_id"]: item
            for item in summary["manual_fallbacks"]
        }
        self.assertEqual(set(fallbacks), {"M04-T1", "M05-T1"})
        self.assertEqual(
            fallbacks["M04-T1"]["provider_portal"],
            "https://www.openml.org/d/45536",
        )
        self.assertEqual(
            fallbacks["M04-T1"]["files"][0]["filename"],
            "openml_45536_v1.arff",
        )
        self.assertEqual(
            fallbacks["M05-T1"]["provider_portal"],
            "https://data.mendeley.com/datasets/rwh8kjzdch/2",
        )
        self.assertEqual(
            fallbacks["M05-T1"]["files"][0]["size_bytes"],
            61_407_900,
        )
        terminal = io.StringIO()
        with redirect_stderr(terminal):
            _print_automatic_fallbacks(summary["manual_fallbacks"])
        output = terminal.getvalue()
        self.assertIn("[MANUAL FALLBACK] M04-T1", output)
        self.assertIn("https://www.openml.org/d/45536", output)
        self.assertIn("[MANUAL FALLBACK] M05-T1", output)
        self.assertIn(
            "Resistance Spot Welding Insights A Dataset",
            output,
        )
        self.assertIn("rerun the same command", output)

    def test_dataset_progress_reports_terminal_origin_per_task(self) -> None:
        def fake_fetch(spec, _cache_root, _contract):
            return {
                "task_id": spec.task_id,
                "name": spec.name,
                "terminal_status": "complete",
                "materialization_status": "complete",
                "acquisition_origin": (
                    "downloaded_verified"
                    if spec.task_id == "M01-T1"
                    else "cached_verified"
                ),
            }

        terminal = io.StringIO()
        with tempfile.TemporaryDirectory() as directory, patch(
            "slmr_bench.data_acquisition.fetch_task",
            side_effect=fake_fetch,
        ), redirect_stderr(terminal):
            result = fetch_all(
                ROOT / "protocol",
                Path(directory),
                progress=True,
            )

        output = terminal.getvalue()
        self.assertEqual(result["status"], "PASS")
        self.assertIn("[PASS][DOWNLOADED]", output)
        self.assertIn("[PASS][CACHED]", output)
        self.assertIn("PASS=22", output)
        self.assertIn("INPUT_REQUIRED=0", output)

    def test_stage_blockers_expose_exact_environment_mismatch(self) -> None:
        blockers = _stage_blockers(
            {
                "status": "FAIL",
                "checks": {"environment_lock": False},
                "environment": {
                    "python_expected": "3.12",
                    "python_actual": "3.12",
                    "checks": {"python": True, "packages": False},
                    "packages": {
                        "torch": {
                            "expected": "2.11.0+cu128",
                            "actual": None,
                            "match": False,
                        }
                    },
                },
            }
        )
        self.assertIn("check_failed:environment_lock", blockers)
        self.assertIn(
            "package_mismatch:torch:expected=2.11.0+cu128:actual=None",
            blockers,
        )

    def test_stage_blockers_prioritize_recorded_root_cause(self) -> None:
        blockers = _stage_blockers(
            {
                "root_causes": [
                    "stage03_failed_cells=354:FileNotFoundError:"
                    "package/configs/resources.json"
                ],
                "blockers": ["stage03_failed_final_cells_present"],
            }
        )
        self.assertEqual(
            blockers[0],
            "stage03_failed_cells=354:FileNotFoundError:"
            "package/configs/resources.json",
        )

    def test_data_parser_lock_includes_xlrd_2_0_2(self) -> None:
        environment = json.loads(
            (ROOT / "configs" / "environment.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(
            environment["data_packages"]["xlrd"],
            "2.0.2",
        )
        self.assertIn(
            '"xlrd==2.0.2"',
            (ROOT / "pyproject.toml").read_text(encoding="utf-8"),
        )
        self.assertIn(
            "xlrd==2.0.2",
            (ROOT / "requirements" / "core.lock.txt").read_text(
                encoding="utf-8"
            ),
        )

    def test_preflight_rejects_missing_xlrd_before_partitions(self) -> None:
        from importlib import metadata

        real_version = metadata.version

        def version_without_xlrd(name: str) -> str:
            if name == "xlrd":
                raise metadata.PackageNotFoundError(name)
            return real_version(name)

        with patch(
            "slmr_bench.stage00.metadata.version",
            side_effect=version_without_xlrd,
        ):
            environment = _environment_summary(ROOT, strict=True)

        self.assertEqual(environment["status"], "FAIL")
        self.assertFalse(environment["checks"]["packages"])
        self.assertEqual(
            environment["packages"]["xlrd"],
            {
                "expected": "2.0.2",
                "actual": None,
                "match": False,
            },
        )

    def test_seed_registry_resolves_from_unpacked_working_root(self) -> None:
        with patch(
            "slmr_bench.seeds.__file__",
            r"C:\isolated-venv\Lib\site-packages\slmr_bench\seeds.py",
        ), patch(
            "slmr_bench.seeds.Path.cwd",
            return_value=ROOT,
        ):
            resolved = _registry_path()

        self.assertEqual(
            resolved,
            ROOT / "reference" / "frozen_seed_registry.parquet",
        )

    def test_paper_mode_stage_plans_have_stable_totals(self) -> None:
        self.assertEqual(len(_stage_plan("quick", dry_run=False)), 3)
        self.assertEqual(len(_stage_plan("semi-full", dry_run=False)), 9)
        self.assertEqual(len(_stage_plan("full", dry_run=False)), 14)
        self.assertEqual(
            _stage_plan("full", dry_run=True),
            ("preflight",),
        )

    def test_generated_pdf_validation_is_portable_but_structural(self) -> None:
        valid_payload = (
            b"%PDF-1.4\n"
            b"1 0 obj << /Type /Page /MediaBox [0 0 10 10] "
            b"/Contents 2 0 R >> endobj\n"
            + b"%" + b"x" * 1100
            + b"\n%%EOF\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first.pdf"
            second = root / "second.pdf"
            broken = root / "broken.pdf"
            first.write_bytes(valid_payload)
            second.write_bytes(
                valid_payload.replace(
                    b"1 0 obj",
                    b"9 0 obj",
                )
            )
            broken.write_bytes(b"%PDF-1.4\n%%EOF\n")
            first_result = validate_generated_pdf(first)
            second_result = validate_generated_pdf(second)
            broken_result = validate_generated_pdf(broken)

        self.assertEqual(first_result["status"], "PASS")
        self.assertEqual(second_result["status"], "PASS")
        self.assertNotEqual(
            first_result["sha256"],
            second_result["sha256"],
        )
        self.assertEqual(broken_result["status"], "FAIL")

    def test_foundation_cells_are_deterministically_work_balanced(self) -> None:
        tasks = [
            {
                "task_id": "T1",
                "n": 100,
                "p": 10,
                "split": {"repeats": 1},
            },
            {
                "task_id": "T2",
                "n": 60,
                "p": 10,
                "split": {"repeats": 1},
            },
            {
                "task_id": "T3",
                "n": 40,
                "p": 10,
                "split": {"repeats": 1},
            },
        ]
        models = [{"id": "F1"}, {"id": "F2"}]
        lanes = ("cuda:0", "cuda:1")
        first = _balanced_foundation_lanes(tasks, models, lanes)
        second = _balanced_foundation_lanes(tasks, models, lanes)
        loads = {lane: 0 for lane in lanes}
        for lane, work in first.values():
            loads[lane] += work

        self.assertEqual(first, second)
        self.assertEqual(set(lane for lane, _ in first.values()), set(lanes))
        self.assertLessEqual(
            abs(loads["cuda:0"] - loads["cuda:1"]),
            1000,
        )

    def test_classical_cells_use_deterministic_balanced_cpu_lanes(
        self,
    ) -> None:
        cells = [
            {
                "cell_id": f"cell-{index}",
                "task_order": index,
                "split_index": 0,
                "model_order": 0,
                "estimated_work_units": work,
            }
            for index, work in enumerate((1000, 600, 400, 300, 200))
        ]
        lane_names = ["cpu:classical:0", "cpu:classical:1"]
        first = _balanced_cell_lanes(cells, lane_names)
        second = _balanced_cell_lanes(cells, lane_names)
        loads = {
            lane: sum(
                int(cell["estimated_work_units"])
                for cell in lane_cells
            )
            for lane, lane_cells in first.items()
        }

        self.assertEqual(first, second)
        self.assertEqual(set(first), set(lane_names))
        self.assertLessEqual(
            abs(loads[lane_names[0]] - loads[lane_names[1]]),
            100,
        )

    def test_foundation_cells_use_one_dynamic_shared_gpu_queue(self) -> None:
        pending = _shared_gpu_queue(
            [
                {
                    "cell_id": "f1-large",
                    "task_order": 0,
                    "split_index": 0,
                    "model_order": 7,
                    "model_id": "F1",
                    "estimated_work_units": 1000,
                    "planned_device_lane": "cuda:0",
                },
                {
                    "cell_id": "f2-large",
                    "task_order": 0,
                    "split_index": 0,
                    "model_order": 8,
                    "model_id": "F2",
                    "estimated_work_units": 1000,
                    "planned_device_lane": "cuda:1",
                },
                {
                    "cell_id": "f1-medium",
                    "task_order": 1,
                    "split_index": 0,
                    "model_order": 7,
                    "model_id": "F1",
                    "estimated_work_units": 800,
                    "planned_device_lane": "cuda:0",
                },
                {
                    "cell_id": "f2-small",
                    "task_order": 2,
                    "split_index": 0,
                    "model_order": 8,
                    "model_id": "F2",
                    "estimated_work_units": 200,
                    "planned_device_lane": "cuda:1",
                },
            ]
        )
        position = 0
        claims = []
        for lane in ("cuda:0", "cuda:1", "cuda:1", "cuda:0"):
            cell, position = _claim_shared_gpu_cell(
                pending,
                position,
                lane,
            )
            self.assertIsNotNone(cell)
            claims.append(cell)

        self.assertEqual(
            [cell["cell_id"] for cell in claims],
            ["f1-large", "f2-large", "f1-medium", "f2-small"],
        )
        self.assertEqual(
            [cell["planned_device_lane"] for cell in claims],
            ["cuda:0", "cuda:1", "cuda:1", "cuda:0"],
        )
        self.assertEqual(
            {cell["planned_device_reason"] for cell in claims},
            {"dynamic_shared_gpu_queue"},
        )
        self.assertEqual(position, len(pending))

    def test_canonical_scheduler_owns_every_cell_without_overlap(self) -> None:
        records = [
            {
                "cell_id": "classical",
                "model_id": "C1",
                "estimated_work_units": 1,
            },
            {
                "cell_id": "foundation",
                "model_id": "F1",
                "estimated_work_units": 1,
            },
            {
                "cell_id": "high-memory",
                "model_id": "C2",
                "estimated_work_units": 10**12,
            },
        ]
        canonical, classical, foundation, high_memory = (
            _partition_scheduler_cells(records, "canonical")
        )

        self.assertEqual(canonical, records)
        self.assertEqual(classical, [])
        self.assertEqual(foundation, [])
        self.assertEqual(high_memory, [])

    def test_accelerated_scheduler_partition_is_complete_and_disjoint(
        self,
    ) -> None:
        records = [
            {
                "cell_id": "classical",
                "model_id": "C1",
                "estimated_work_units": 1,
            },
            {
                "cell_id": "foundation",
                "model_id": "F1",
                "estimated_work_units": 1,
            },
            {
                "cell_id": "high-memory",
                "model_id": "F2",
                "estimated_work_units": 10**12,
            },
        ]
        canonical, classical, foundation, high_memory = (
            _partition_scheduler_cells(records, "accelerated")
        )
        groups = [canonical, classical, foundation, high_memory]
        flattened = [
            str(cell["cell_id"])
            for group in groups
            for cell in group
        ]

        self.assertEqual(canonical, [])
        self.assertEqual(
            sorted(flattened),
            sorted(str(cell["cell_id"]) for cell in records),
        )
        self.assertEqual(len(flattened), len(set(flattened)))

    def test_cell_base_record_defines_stable_prediction_cache_key(
        self,
    ) -> None:
        paths = SimpleNamespace(
            root=Path("."),
            resource_config_path=Path("resources.json"),
        )
        spec = SimpleNamespace(task_id="M01-T1", fingerprint="task-fingerprint")
        model = SimpleNamespace(
            model_id="C1",
            name="Logistic regression",
            package="scikit-learn",
            requested_version="1.7.2",
            estimator="LogisticRegression",
            preprocessing_adapter="standard",
            support_cap=None,
            checkpoint_filename=None,
            checkpoint_sha256=None,
        )
        cell = {
            "cell_id": "cell-1",
            "family_id": "M01",
            "split_id": "M01-T1::split_00",
            "split_index": 0,
            "planned_device_lane": "cpu",
        }
        split_row = {"assignment_sha256": "split-hash"}
        resources = SimpleNamespace(
            classical_n_jobs=1,
            prediction_batch_size=128,
            prediction_scheduler="canonical",
        )
        checkpoint = {
            "checkpoint_path": None,
            "checkpoint_actual_sha256": None,
            "checkpoint_actual_size_bytes": None,
            "checkpoint_expected_size_bytes": None,
            "checkpoint_version_evidence": None,
            "checkpoint_mismatch": False,
            "checkpoint_status_detail": None,
        }
        raw_model = {"id": "C1", "params": {}}
        with (
            patch(
                "slmr_bench.stage03._installed_version",
                return_value="1.7.2",
            ),
            patch(
                "slmr_bench.stage03._checkpoint_probe",
                return_value=checkpoint,
            ),
            patch(
                "slmr_bench.stage03._actual_device",
                return_value=("cpu", None, False),
            ),
            patch(
                "slmr_bench.stage03.load_resources",
                return_value=resources,
            ),
        ):
            record = _cell_base_record(
                paths,
                cell,
                spec,
                model,
                raw_model,
                split_row,
                {"cuda_devices": []},
                "protocol-hash",
            )

        model_config_hash = hashlib.sha256(
            json.dumps(
                {
                    "model": raw_model,
                    "model_seed": record["model_seed"],
                    "resource_contract": {
                        "classical_n_jobs": 1,
                        "prediction_batch_size": 128,
                        "prediction_scheduler": "canonical",
                    },
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        self.assertEqual(record["model_config_sha256"], model_config_hash)
        self.assertEqual(
            record["cache_key_sha256"],
            _prediction_cache_key(
                "protocol-hash",
                "task-fingerprint",
                "split-hash",
                model_config_hash,
            ),
        )

    def test_prediction_frame_validation_has_no_cell_context_dependency(
        self,
    ) -> None:
        frame = pd.DataFrame(
            {
                "run_id": ["run", "run"],
                "cell_id": ["cell", "cell"],
                "task_id": ["M01-T1", "M01-T1"],
                "split_id": ["M01-T1::split_00", "M01-T1::split_00"],
                "split_index": [0, 0],
                "model_id": ["C1", "C1"],
                "row_id": ["row-1", "row-2"],
                "y_score": [0.1, 0.9],
                "y_pred": [0, 1],
            }
        )
        report = validate_prediction_frame(
            frame,
            expected_rows=2,
            expected_row_ids=["row-1", "row-2"],
        )

        self.assertEqual(report["row_id_mismatch"], 0)
        self.assertFalse(report["row_count_mismatch"])

    def test_prediction_guard_warns_small_drift_and_stops_large_drift(
        self,
    ) -> None:
        config = {
            "final_paper_tolerance": {
                "absolute": 1e-10,
                "relative": 1e-8,
            },
            "early_guard": {
                "warning_max_absolute_difference": 0.0001,
                "fatal_above_absolute_difference": 0.001,
            },
        }
        expected = [
            {
                "metric_id": "brier",
                "reference_metric_value": 0.2,
                "reference_metric_valid": True,
                "reference_undefined_reason": "",
            }
        ]
        warning = _compare_prediction_metrics(
            {
                "brier": {
                    "value": 0.20005,
                    "valid": True,
                    "undefined_reason": None,
                }
            },
            expected,
            config,
        )
        failure = _compare_prediction_metrics(
            {
                "brier": {
                    "value": 0.21,
                    "valid": True,
                    "undefined_reason": None,
                }
            },
            expected,
            config,
        )

        self.assertEqual(warning["status"], "WARNING")
        self.assertFalse(warning["fatal"])
        self.assertEqual(failure["status"], "FAIL")
        self.assertTrue(failure["fatal"])

    def test_prediction_guard_contract_covers_all_submitted_cells(
        self,
    ) -> None:
        config, cells = _prediction_guard_contract(str(ROOT))
        self.assertEqual(config["contract_rows"], 27_081)
        self.assertEqual(len(cells), 1_593)
        self.assertTrue(
            all(len(rows) == 17 for rows in cells.values())
        )
        self.assertTrue(
            all(
                len(
                    {
                        float(row["deployment_threshold"])
                        for row in rows
                    }
                )
                == 1
                for rows in cells.values()
            )
        )

    def test_prediction_guard_uses_submitted_validation_threshold_contract(
        self,
    ) -> None:
        _, cells = _prediction_guard_contract(str(ROOT))
        c1_rows = {
            str(row["metric_id"]): row
            for row in cells[
                ("M02-T1", "M02-T1::split_00", "C1")
            ]
        }
        f2_rows = {
            str(row["metric_id"]): row
            for row in cells[
                ("M02-T1", "M02-T1::split_00", "F2")
            ]
        }
        self.assertAlmostEqual(
            float(c1_rows["auprc"]["reference_metric_value"]),
            0.8003151115124769,
            places=15,
        )
        self.assertAlmostEqual(
            float(c1_rows["auprc"]["deployment_threshold"]),
            0.04,
            places=15,
        )
        self.assertAlmostEqual(
            float(
                f2_rows["balanced_accuracy"][
                    "reference_metric_value"
                ]
            ),
            0.9570773333333333,
            places=15,
        )
        self.assertAlmostEqual(
            float(
                f2_rows["balanced_accuracy"][
                    "deployment_threshold"
                ]
            ),
            0.08,
            places=15,
        )

    def test_stage04_accepts_strict_mode_specific_stage03_pass(self) -> None:
        for expected_cells in (198, 1_593):
            with self.subTest(expected_cells=expected_cells), (
                tempfile.TemporaryDirectory()
            ) as directory:
                root = Path(directory)
                paths = default_stage04_paths(root, ROOT / "protocol")
                paths.execution_matrix.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )
                pd.DataFrame(
                    {
                        "cell_id": [
                            f"cell-{index}"
                            for index in range(expected_cells)
                        ]
                    }
                ).to_parquet(paths.execution_matrix, index=False)
                verification_path = (
                    root
                    / "setup"
                    / "run"
                    / "verification"
                    / "stage03_model_predictions.json"
                )
                verification_path.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )
                counts = {
                    "model_cells_expected": expected_cells,
                    "model_cells_accounted": expected_cells,
                    "attempted_cells": expected_cells,
                    "terminal_statuses": expected_cells,
                    "complete_cells": expected_cells,
                    "prediction_files": expected_cells,
                    "validation_prediction_files": expected_cells,
                    "failed_cells": 0,
                    "blocked_external_cells": 0,
                    "unsupported_structural_cells": 0,
                    "prediction_hash_missing": 0,
                    "prediction_row_id_mismatches": 0,
                    "cache_hash_mismatches": 0,
                }
                verification_path.write_text(
                    json.dumps(
                        {
                            "stage03_status": "PASS",
                            "blockers": [],
                            "counts": counts,
                        }
                    ),
                    encoding="utf-8",
                )

                self.assertTrue(_stage03_passed(paths))
                counts["complete_cells"] = expected_cells - 1
                verification_path.write_text(
                    json.dumps(
                        {
                            "stage03_status": "PASS",
                            "blockers": [],
                            "counts": counts,
                        }
                    ),
                    encoding="utf-8",
                )
                self.assertFalse(_stage03_passed(paths))

    def test_stage_progress_reports_index_remaining_and_heartbeat(self) -> None:
        terminal = io.StringIO()
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ,
            {"SLMR_PROGRESS_INTERVAL_SECONDS": "0.01"},
        ), redirect_stderr(terminal):
            report = {
                "run_root": directory,
                "stage_plan": ["preflight", "data_fetch"],
                "stages": [],
            }

            def slow_pass() -> dict:
                time.sleep(0.04)
                return {"status": "PASS"}

            result = _record(report, "preflight", slow_pass)

        output = terminal.getvalue()
        self.assertEqual(result["status"], "PASS")
        self.assertIn("[01/02 preflight] [START]", output)
        self.assertIn("[01/02 preflight] [RUNNING]", output)
        self.assertIn("remaining_after=1", output)
        self.assertIn("[01/02 preflight] [PASS]", output)
        self.assertEqual(report["stages"][0]["stage_index"], 1)
        self.assertEqual(report["stages"][0]["stage_total"], 2)
        self.assertEqual(report["stages"][0]["remaining_after"], 1)

    def test_track_summary_is_concise_and_points_to_json(self) -> None:
        report = {
            "track": "full",
            "status": "FAIL",
            "paper_contract": {"status": "PASS"},
            "hardware": {"status": "PASS"},
            "input_preparation": {
                "verify": {
                    "task_count": 22,
                    "terminal_status_counts": {"complete": 22},
                }
            },
            "checkpoint_status": {
                "checkpoints": [
                    {"status": "PASS"},
                    {"status": "PASS"},
                ]
            },
            "steps": [
                {
                    "name": "full",
                    "status": "FAIL",
                    "failed_stage": "partitions",
                    "failed_stage_display_name": (
                        "Raw parsing and row-level partitions"
                    ),
                    "failed_stage_index": 5,
                    "stage_total": 14,
                    "completed_stages": 4,
                    "remaining_not_run": 9,
                    "primary_blocker": (
                        "A06-T1:source_row_parse_failed:"
                        "ImportError:xlrd missing"
                    ),
                    "additional_blocker_count": 7,
                    "blockers": [
                        "A06-T1:source_row_parse_failed:"
                        "ImportError:xlrd missing",
                        "derived_partition_check_failed",
                    ],
                    "report_path": "verification_report.json",
                    "resources": {
                        "elapsed_seconds": 12.5,
                        "peak_process_tree_rss_bytes": 1024,
                        "peak_device_wide_vram_mib": 256,
                        "peak_device_wide_gpu_percent": 40,
                        "system_disk_read_bytes": 2048,
                        "system_disk_write_bytes": 4096,
                        "resource_report": "resource_report.json",
                    },
                }
            ],
            "bundles": [],
            "notices": [],
            "action_required": ["Install the locked environment."],
            "report_path": "track_report.json",
            "execution_log": {"path": "validate-track-full-test.log"},
        }
        terminal = io.StringIO()
        with redirect_stdout(terminal):
            _print_track_summary(report)
        output = terminal.getvalue()
        self.assertIn("Datasets         : 22/22 PASS", output)
        self.assertIn("Checkpoints      : 2/2 PASS", output)
        self.assertIn("Completed     : 4/14 stages", output)
        self.assertIn("Failed stage : 05/14 partitions", output)
        self.assertIn("Not run      : 9 stages", output)
        self.assertIn("Root cause   : A06-T1", output)
        self.assertIn("More details : 7 additional reasons", output)
        self.assertIn("Stage elapsed  : 12.50 seconds", output)
        self.assertIn("Peak GPU VRAM  : 256 MiB", output)
        self.assertIn("track_report.json", output)
        self.assertIn("validate-track-full-test.log", output)
        self.assertNotIn('"paper_contract"', output)

    def test_full_dry_run_summary_cannot_claim_scientific_reproduction(
        self,
    ) -> None:
        report = {
            "track": "full",
            "status": "PASS",
            "execution_kind": "dry_run",
            "paper_contract": {"status": "PASS"},
            "hardware": {"status": "PASS"},
            "checkpoint_status": {
                "checkpoints": [
                    {"status": "NOT_PRESENT"},
                    {"status": "NOT_PRESENT"},
                ]
            },
            "steps": [
                {
                    "name": "full",
                    "status": "PASS",
                    "stage_total": 1,
                    "completed_stages": 1,
                }
            ],
            "bundles": [],
            "notices": [],
            "action_required": [],
        }
        terminal = io.StringIO()
        with redirect_stdout(terminal):
            _print_track_summary(report)
        output = terminal.getvalue()

        self.assertIn("Planning-only preflight passed", output)
        self.assertIn("NOT EVALUATED (dry-run)", output)
        self.assertNotIn("complete raw-to-paper execution", output)

    def test_reproduction_guide_has_complete_powershell_setup(self) -> None:
        guide = (ROOT / "docs" / "REPRODUCTION_GUIDE.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("### Windows PowerShell", guide)
        self.assertIn("### Windows Git Bash", guide)
        self.assertIn("py -3.12 -m venv .venv", guide)
        self.assertIn(r".\.venv\Scripts\Activate.ps1", guide)
        self.assertIn("source .venv/Scripts/activate", guide)
        self.assertIn(
            "torch==2.11.0 --index-url "
            "https://download.pytorch.org/whl/cu128",
            guide,
        )
        self.assertIn("xlrd.__version__ == '2.0.2'", guide)
        self.assertIn("SLMR_PROGRESS_INTERVAL_SECONDS", guide)
        self.assertIn("### What each command establishes", guide)
        self.assertIn(
            "slmr-bench validate-track --track representative-raw",
            guide,
        )
        self.assertIn(
            "SLMR_GPU_DEVICES=0 slmr-bench validate-track --track semi-full",
            guide,
        )
        self.assertIn(
            "SLMR_GPU_DEVICES=0 slmr-bench validate-track --track full",
            guide,
        )
        self.assertIn("one self-contained UTF-8", guide)
        self.assertIn("structured stage logs", guide)
        self.assertIn("Full has 14 scientific", guide)
        self.assertIn("blocking `pyflakes` undefined-name check", guide)
        self.assertIn('$env:SLMR_GPU_DEVICES = "0"', guide)

    def test_reproduction_module_contract_covers_r0_through_r10(
        self,
    ) -> None:
        contract = json.loads(
            (
                ROOT / "configs" / "reproduction_modules.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(
            [module["id"] for module in contract["modules"]],
            [f"R{index}" for index in range(11)],
        )
        self.assertEqual(
            set(contract["allowed_statuses"]),
            {"PASS", "FAIL", "INPUT_REQUIRED", "NOT_RUN_BY_MODE"},
        )
        for module in contract["modules"]:
            self.assertEqual(
                set(module["mode_scope"]),
                {"quick", "representative-raw", "semi-full", "full"},
            )

    def test_release_claims_only_implemented_extension_modules(self) -> None:
        status = json.loads(
            (ROOT / "RELEASE_STATUS.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            status["implemented_extension_modules"],
            ["dataset_extension", "model_extension"],
        )
        self.assertNotIn("unimplemented_future_use_modules", status)

    def test_submitted_paper_contract_is_complete(self) -> None:
        result = verify_paper_contract(ROOT)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["counts"]["numbered_tables"], 11)
        self.assertEqual(result["counts"]["unprinted_tables"], 7)
        self.assertEqual(result["counts"]["printed_figures"], 4)
        self.assertEqual(result["counts"]["headline_audits"], 1)
        self.assertEqual(result["counts"]["data_driven_figures"], 5)
        self.assertEqual(result["counts"]["conceptual_figures"], 2)
        self.assertEqual(result["counts"]["submitted_result_rows"], 33_667)
        self.assertGreaterEqual(result["counts"]["claims"], 80)

    def test_custom_policy_parameters_preserve_the_budget(self) -> None:
        scores = np.linspace(0.0, 1.0, 1001)
        primary = policy_propensity_custom(
            "P2",
            scores,
            0.15,
            alpha=1.0,
        )
        extension = policy_propensity_custom(
            "P2",
            scores,
            0.15,
            alpha=1.5,
        )
        self.assertAlmostEqual(float(primary.mean()), 0.15, places=6)
        self.assertAlmostEqual(float(extension.mean()), 0.15, places=6)
        self.assertFalse(np.allclose(primary, extension))

    def test_htru2_extension_is_isolated_and_plannable(self) -> None:
        path = ROOT / "extensions" / "htru2_adaboost.yaml"
        validation = validate_extension_config(path)
        plan = plan_extension(path)
        self.assertEqual(validation["status"], "PASS")
        self.assertEqual(plan["status"], "PASS")
        self.assertEqual(plan["paper_result_ids_modified"], 0)
        self.assertEqual(plan["execution"]["model_fits"], 2)
        self.assertEqual(plan["execution"]["logical_masks"], 40)
        self.assertEqual(plan["execution"]["metric_rows"], 320)
        self.assertEqual(plan["new_axes"]["budgets"], [0.15])
        self.assertEqual(plan["new_axes"]["cost_ratio"], 3)

    def test_extension_runner_executes_from_locked_manual_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_root = root / "data"
            download = (
                data_root
                / "EXT-TINY-T1"
                / "downloads"
                / "tiny.zip"
            )
            download.parent.mkdir(parents=True)
            rows = []
            for index in range(400):
                target = 1 if index % 5 == 0 else 0
                rows.append(
                    f"{index / 400:.6f},{(index % 17) / 17:.6f},{target}\n"
                )
            with zipfile.ZipFile(download, "w") as archive:
                archive.writestr("tiny.csv", "".join(rows))
            digest = hashlib.sha256(download.read_bytes()).hexdigest()
            config = {
                "schema_version": "1.0",
                "extension_id": "EXT-TINY-RUNTIME-001",
                "namespace": "extension",
                "seed": 12012026,
                "dataset": {
                    "task_id": "EXT-TINY-T1",
                    "family_id": "EXT-TINY",
                    "name": "Synthetic runtime contract",
                    "target_type": "binary_classification",
                    "target_column": "target",
                    "columns": ["x1", "x2", "target"],
                    "allow_missing": False,
                    "expected": {
                        "rows": 400,
                        "positive_rows": 80,
                        "features": 2,
                    },
                    "source": {
                        "url": "https://example.invalid/tiny.zip",
                        "filename": "tiny.zip",
                        "archive_member": "tiny.csv",
                        "sha256": digest,
                    },
                },
                "models": [
                    {
                        "id": "EXT-CONTROL-LOGREG",
                        "name": "Logistic control",
                        "estimator": (
                            "sklearn.linear_model.LogisticRegression"
                        ),
                        "preprocessing": "linear_sparse",
                        "new_model": False,
                        "parameters": {"max_iter": 200},
                    },
                    {
                        "id": "EXT-ADABOOST",
                        "name": "AdaBoost",
                        "estimator": (
                            "sklearn.ensemble.AdaBoostClassifier"
                        ),
                        "preprocessing": "tree_encoded",
                        "new_model": True,
                        "parameters": {"n_estimators": 5},
                    },
                ],
                "policy_score_generator": "EXT-CONTROL-LOGREG",
                "policies": [
                    {
                        "id": "EXT-P1-RANDOM",
                        "base_policy": "P1",
                        "alpha": 1.0,
                    },
                    {
                        "id": "EXT-P2-RISK",
                        "base_policy": "P2",
                        "alpha": 1.5,
                    },
                ],
                "budgets": [0.15],
                "mask_repeats": 2,
                "cost_ratio": 3,
                "metrics": ["auprc", "recall", "brier"],
            }
            config_path = root / "extension.yaml"
            config_path.write_text(
                yaml.safe_dump(config, sort_keys=False),
                encoding="utf-8",
            )
            result = run_extension(
                config_path,
                run_root=root / "run",
                data_root=data_root,
                model_root=root / "models",
            )
            self.assertEqual(result["status"], "PASS")
            self.assertTrue(result["release_eligible"])
            self.assertEqual(result["counts"]["dataset_rows"], 400)
            self.assertEqual(result["counts"]["metric_rows"], 32)
            self.assertEqual(result["counts"]["decision_rows"], 12)
            self.assertTrue((root / "run" / "resource_report.json").is_file())

    def test_extension_runner_never_downloads_missing_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = run_extension(
                ROOT / "extensions" / "htru2_adaboost.yaml",
                run_root=root / "run",
                data_root=root / "datasets",
                model_root=root / "models",
            )
        self.assertEqual(result["status"], "INPUT_REQUIRED")
        self.assertFalse(
            result["input_policy"]["automatic_dataset_downloads"]
        )
        self.assertFalse(
            result["input_policy"]["automatic_model_downloads"]
        )
        self.assertIn(
            "Manual extension dataset is missing",
            result["error"],
        )

    def test_hardware_policy_does_not_encode_user_environments(self) -> None:
        data = json.loads(
            (ROOT / "configs" / "hardware_profiles.json").read_text(
                encoding="utf-8"
            )
        )
        policy = data["validation_policy"]
        self.assertFalse(policy["hardware_model_restrictions"])
        self.assertFalse(policy["gpu_count_restrictions"])
        self.assertTrue(policy["independent_cell_multi_gpu_supported"])
        self.assertEqual(
            set(data["execution_modes"]),
            {"quick", "representative-raw", "semi-full", "full"},
        )
        self.assertTrue(data["execution_modes"]["full"]["accelerator_required"])

    def test_hardware_snapshot_has_resource_controls(self) -> None:
        snapshot = hardware_snapshot(ROOT)
        self.assertIn("logical_cpu_count", snapshot)
        self.assertIn("memory_total_bytes", snapshot)
        self.assertIn("gpus", snapshot)
        self.assertIn("prediction_batch_size", snapshot)
        self.assertIn("disk", snapshot)

    def test_independent_cell_multi_gpu_remains_available(self) -> None:
        with patch(
            "slmr_bench.device._detect_cuda_devices",
            return_value=["GPU 0", "GPU 1"],
        ), patch.dict(
            "os.environ",
            {"SLMR_GPU_DEVICES": "0,1"},
        ):
            plan = detect_device_plan()
        self.assertEqual(plan.mode, "multi_gpu_shared_queue")
        self.assertEqual(
            plan.tfm_assignments["F1"],
            "shared_queue(cuda:0,cuda:1)",
        )
        self.assertEqual(
            plan.tfm_assignments["F2"],
            "shared_queue(cuda:0,cuda:1)",
        )
        self.assertEqual(
            plan.execution_gpu_lanes,
            ("cuda:0", "cuda:1"),
        )

    def test_checkpoint_preflight_is_actionable_when_files_are_missing(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = checkpoint_status(ROOT, directory)
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(len(result["checkpoints"]), 2)
        self.assertTrue(
            all(row["accepted_locations"] for row in result["checkpoints"])
        )
        self.assertTrue(all(row["action"] for row in result["checkpoints"]))

    def test_checkpoint_acquisition_downloads_and_verifies_both_models(
        self,
    ) -> None:
        payloads = {"F1": b"checkpoint-f1", "F2": b"checkpoint-f2"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "package"
            (package / "configs").mkdir(parents=True)
            models = []
            for model_id, payload in payloads.items():
                filename = f"{model_id.lower()}.ckpt"
                models.append(
                    {
                        "id": model_id,
                        "name": model_id,
                        "checkpoint": {
                            "filename": filename,
                            "size_bytes": len(payload),
                            "sha256": hashlib.sha256(payload).hexdigest(),
                            "required_for_full_run": True,
                            "source": {
                                "provider": "huggingface_hub",
                                "repo_id": f"provider/{model_id}",
                                "revision": "main",
                                "url": f"https://example.invalid/{model_id}",
                                "automatic_download": True,
                            },
                        },
                    }
                )
            (package / "configs" / "models.json").write_text(
                json.dumps({"models": models}),
                encoding="utf-8",
            )

            def fake_download(
                repo_id: str,
                filename: str,
                revision: str,
                download_dir: Path,
            ) -> Path:
                model_id = repo_id.rsplit("/", 1)[-1]
                path = download_dir / filename
                path.write_bytes(payloads[model_id])
                return path

            terminal = io.StringIO()
            with patch(
                "slmr_bench.checkpoints._download_huggingface",
                side_effect=fake_download,
            ), redirect_stderr(terminal):
                result = acquire_checkpoints(package)

        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["downloaded_this_run"], 2)
        self.assertTrue(
            all(row["status"] == "PASS" for row in result["checkpoints"])
        )
        output = terminal.getvalue()
        self.assertEqual(output.count("[PASS][DOWNLOADED]"), 2)
        self.assertIn("PASS=2", output)
        self.assertIn("INPUT_REQUIRED=0", output)

    def test_bosch_acquisition_is_manual_only(self) -> None:
        spec = next(
            item
            for item in load_dataset_registry(ROOT / "protocol")
            if item.task_id == "M06-T1"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = _fetch_bosch(
                spec,
                downloader_definition_for(spec),
                root,
                {},
            )
            destination_created = (
                root / "M06-T1" / "downloads"
            ).is_dir()

        self.assertEqual(result["terminal_status"], "blocked_external")
        self.assertIn("manual_input_required", result["blocker"])
        self.assertEqual(
            result["automatic_acquisition_policy"],
            "manual_only",
        )
        self.assertEqual(result["automatic_attempt_limit"], 0)
        self.assertTrue(destination_created)

    def test_full_track_uses_package_local_paths_without_arguments(
        self,
    ) -> None:
        snapshot = {
            "selected_gpu_devices": "0",
            "gpus": [
                {
                    "index": 0,
                    "name": "Generic CUDA GPU",
                    "memory_total_mib": 32768,
                }
            ],
        }
        bundle = {
            "status": "PASS",
            "bundle": "review.zip",
            "bundle_sha256": "0" * 64,
        }
        with tempfile.TemporaryDirectory() as directory, patch(
            "slmr_bench.track.hardware_snapshot",
            return_value=snapshot,
        ), patch(
            "slmr_bench.track.fetch_all",
            return_value={"status": "PASS"},
        ), patch(
            "slmr_bench.track.prepare_all",
            return_value={"status": "PASS"},
        ), patch(
            "slmr_bench.track.verify_all",
            return_value={"status": "PASS"},
        ), patch(
            "slmr_bench.track.acquire_checkpoints",
            return_value={"status": "PASS", "checkpoints": []},
        ), patch(
            "slmr_bench.track.run_pipeline",
            return_value={"status": "PASS"},
        ) as pipeline, patch(
            "slmr_bench.track._bundle",
            return_value=bundle,
        ):
            result = run_validation_track(
                ROOT,
                "full",
                run_root=directory,
            )

        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["data_root"], str(ROOT / "data"))
        self.assertEqual(
            result["checkpoint_root"],
            str(ROOT / "checkpoints"),
        )
        self.assertIsNone(result["paper_pdf"])
        self.assertEqual(
            pipeline.call_args.kwargs["data_root"],
            ROOT / "data" / "datasets",
        )
        self.assertEqual(
            pipeline.call_args.kwargs["checkpoint_root"],
            ROOT / "checkpoints",
        )
        self.assertTrue(pipeline.call_args.kwargs["inputs_acquired"])

    def test_full_stage_failure_does_not_claim_an_input_failure(self) -> None:
        snapshot = {
            "selected_gpu_devices": "0",
            "gpus": [
                {
                    "index": 0,
                    "name": "Generic CUDA GPU",
                    "memory_total_mib": 32768,
                }
            ],
        }
        execution = {
            "status": "FAIL",
            "report_path": "verification_report.json",
            "error": "RuntimeError: preflight did not pass",
            "failure_summary": {
                "stage": "preflight",
                "status": "FAIL",
                "blockers": [
                    "package_mismatch:torch:"
                    "expected=2.11.0+cu128:actual=None"
                ],
            },
        }
        with tempfile.TemporaryDirectory() as directory, patch(
            "slmr_bench.track.hardware_snapshot",
            return_value=snapshot,
        ), patch(
            "slmr_bench.track.fetch_all",
            return_value={"status": "PASS"},
        ), patch(
            "slmr_bench.track.prepare_all",
            return_value={"status": "PASS"},
        ), patch(
            "slmr_bench.track.verify_all",
            return_value={"status": "PASS"},
        ), patch(
            "slmr_bench.track.acquire_checkpoints",
            return_value={"status": "PASS", "checkpoints": []},
        ), patch(
            "slmr_bench.track.run_pipeline",
            return_value=execution,
        ), patch(
            "slmr_bench.track._bundle",
            return_value={"status": "PASS", "bundle": "review.zip"},
        ):
            result = run_validation_track(
                ROOT,
                "full",
                run_root=directory,
            )
            input_notice_exists = (
                Path(directory) / "reproduction_input_notice.json"
            ).exists()

        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["steps"][0]["failed_stage"], "preflight")
        self.assertFalse(input_notice_exists)
        self.assertIn(
            "environment lock failed",
            result["action_required"][0],
        )
        self.assertNotIn(
            "reproduction_input_notice",
            result["action_required"][0],
        )

    def test_missing_bosch_is_input_required_not_experiment_failure(
        self,
    ) -> None:
        snapshot = {
            "selected_gpu_devices": "0",
            "gpus": [
                {
                    "index": 0,
                    "name": "Generic CUDA GPU",
                    "memory_total_mib": 32768,
                }
            ],
        }
        input_status = {
            "status": "FAIL",
            "statuses": [
                {
                    "task_id": "M06-T1",
                    "terminal_status": "blocked_external",
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory, patch(
            "slmr_bench.track.hardware_snapshot",
            return_value=snapshot,
        ), patch(
            "slmr_bench.track.fetch_all",
            return_value={"status": "FAIL"},
        ), patch(
            "slmr_bench.track.prepare_all",
            return_value={"status": "FAIL"},
        ), patch(
            "slmr_bench.track.verify_all",
            return_value={"status": "FAIL"},
        ), patch(
            "slmr_bench.track.status_all",
            return_value=input_status,
        ), patch(
            "slmr_bench.track.acquire_checkpoints",
            return_value={"status": "PASS", "checkpoints": []},
        ), patch(
            "slmr_bench.track.run_pipeline",
        ) as pipeline:
            result = run_validation_track(
                ROOT,
                "full",
                run_root=directory,
            )
            notice_exists = (
                Path(directory) / "reproduction_input_notice.json"
            ).is_file()

        self.assertEqual(result["status"], "INPUT_REQUIRED")
        modules = {row["id"]: row["status"] for row in result["modules"]}
        self.assertEqual(modules["R0"], "PASS")
        self.assertEqual(modules["R1"], "INPUT_REQUIRED")
        self.assertEqual(modules["R9"], "INPUT_REQUIRED")
        self.assertEqual(modules["R10"], "PASS")
        self.assertTrue(notice_exists)
        self.assertTrue(any("M06-T1" in text for text in result["notices"]))
        pipeline.assert_not_called()

    def test_track_records_hardware_without_model_or_count_gate(
        self,
    ) -> None:
        snapshot = {
            "selected_gpu_devices": "0,1",
            "gpus": [
                {
                    "index": 0,
                    "name": "Generic CUDA GPU A",
                    "memory_total_mib": 16384,
                },
                {
                    "index": 1,
                    "name": "Generic CUDA GPU B",
                    "memory_total_mib": 16384,
                },
            ],
        }
        bundle = {
            "status": "PASS",
            "bundle": "review.zip",
            "bundle_sha256": "0" * 64,
        }
        with tempfile.TemporaryDirectory() as directory, patch(
            "slmr_bench.track.hardware_snapshot",
            return_value=snapshot,
        ), patch(
            "slmr_bench.track.run_pipeline",
            return_value={"status": "PASS"},
        ) as pipeline, patch(
            "slmr_bench.track._bundle",
            return_value=bundle,
        ):
            result = run_validation_track(
                ROOT,
                "full",
                run_root=directory,
                dry_run=True,
            )
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(
            result["hardware"]["assessment"]["status"],
            "RECORDED",
        )
        pipeline.assert_called_once()

    def test_quick_and_representative_modes_remain_separate(self) -> None:
        snapshot = {
            "selected_gpu_devices": "0",
            "gpus": [
                {
                    "index": 0,
                    "name": "Generic CUDA GPU",
                    "memory_total_mib": 8192,
                }
            ],
        }
        bundle = {
            "status": "PASS",
            "bundle": "review.zip",
            "bundle_sha256": "0" * 64,
        }
        with tempfile.TemporaryDirectory() as directory, patch(
            "slmr_bench.track.hardware_snapshot",
            return_value=snapshot,
        ), patch(
            "slmr_bench.track.run_pipeline",
            return_value={"status": "PASS"},
        ) as pipeline, patch(
            "slmr_bench.track._run_representative",
            return_value={"status": "PASS"},
        ) as representative, patch(
            "slmr_bench.track._bundle",
            return_value=bundle,
        ) as bundler:
            quick = run_validation_track(
                ROOT,
                "quick",
                run_root=Path(directory) / "quick",
            )
            representative_result = run_validation_track(
                ROOT,
                "representative-raw",
                run_root=Path(directory) / "representative",
            )
        self.assertEqual(quick["status"], "PASS")
        self.assertEqual(
            [step["name"] for step in quick["steps"]],
            ["quick"],
        )
        self.assertEqual(representative_result["status"], "PASS")
        self.assertEqual(
            [step["name"] for step in representative_result["steps"]],
            ["representative_raw"],
        )
        pipeline.assert_called_once()
        representative.assert_called_once()
        self.assertEqual(bundler.call_count, 2)
        quick_modules = {
            row["id"]: row["status"] for row in quick["modules"]
        }
        self.assertEqual(quick_modules["R0"], "PASS")
        self.assertEqual(quick_modules["R1"], "NOT_RUN_BY_MODE")
        self.assertEqual(quick_modules["R2"], "PASS")
        self.assertEqual(quick_modules["R3"], "NOT_RUN_BY_MODE")
        self.assertEqual(quick_modules["R4"], "NOT_RUN_BY_MODE")
        self.assertEqual(quick_modules["R9"], "PASS")
        self.assertEqual(quick_modules["R10"], "PASS")
        representative_modules = {
            row["id"]: row["status"]
            for row in representative_result["modules"]
        }
        self.assertEqual(representative_modules["R0"], "PASS")
        self.assertEqual(representative_modules["R1"], "PASS")
        self.assertEqual(representative_modules["R2"], "PASS")
        self.assertEqual(representative_modules["R3"], "PASS")
        self.assertEqual(
            representative_modules["R4"],
            "NOT_RUN_BY_MODE",
        )
        self.assertEqual(representative_modules["R10"], "PASS")

    def test_representative_provider_access_is_input_required(self) -> None:
        spec = SimpleNamespace(
            task_id="A02-T1",
            family_id="A02",
            name="Representative provider task",
        )
        with tempfile.TemporaryDirectory() as directory, patch(
            "slmr_bench.verification.load_dataset_catalog",
            return_value={"A02-T1": spec},
        ), patch(
            "slmr_bench.verification.load_profile",
            return_value={"task_ids": ["A02-T1"]},
        ), patch(
            "slmr_bench.verification.acquire_archive",
            side_effect=URLError("provider unavailable"),
        ):
            root = Path(directory)
            result = run_profile(
                ROOT,
                "representative_raw",
                raw_root=root / "raw",
                prepared_root=root / "prepared",
                reports_root=root / "reports",
            )
        self.assertEqual(result["status"], "INPUT_REQUIRED")
        self.assertEqual(result["input_required"], 1)
        self.assertEqual(result["failed"], 0)
        self.assertEqual(result["tasks"][0]["status"], "INPUT_REQUIRED")

    def test_representative_parser_violation_is_scientific_failure(
        self,
    ) -> None:
        spec = SimpleNamespace(
            task_id="A02-T1",
            family_id="A02",
            name="Representative provider task",
        )
        with tempfile.TemporaryDirectory() as directory, patch(
            "slmr_bench.verification.load_dataset_catalog",
            return_value={"A02-T1": spec},
        ), patch(
            "slmr_bench.verification.load_profile",
            return_value={"task_ids": ["A02-T1"]},
        ), patch(
            "slmr_bench.verification.acquire_archive",
            return_value=(Path(directory) / "payload.zip", {}),
        ), patch(
            "slmr_bench.verification.parse_dataset",
            side_effect=ValueError("schema mismatch"),
        ):
            root = Path(directory)
            result = run_profile(
                ROOT,
                "representative_raw",
                raw_root=root / "raw",
                prepared_root=root / "prepared",
                reports_root=root / "reports",
            )
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["failed"], 1)
        self.assertEqual(result["input_required"], 0)
        self.assertEqual(result["tasks"][0]["status"], "FAIL")

    def test_review_bundle_excludes_raw_and_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "setup" / "run" / "verification").mkdir(parents=True)
            (root / "setup" / "run" / "predictions").mkdir(parents=True)
            (root / "verification_report.json").write_text(
                '{"status":"PASS"}',
                encoding="utf-8",
            )
            (
                root
                / "setup"
                / "run"
                / "verification"
                / "paper_reproduction.json"
            ).write_text('{"status":"PASS"}', encoding="utf-8")
            (
                root / "setup" / "run" / "predictions" / "rows.parquet"
            ).write_bytes(b"private-row-level-data")
            output = root.parent / f"{root.name}-bundle.zip"
            result = create_result_bundle(root, output)
            self.assertEqual(result["status"], "PASS")
            with zipfile.ZipFile(output) as archive:
                names = set(archive.namelist())
            self.assertIn("verification_report.json", names)
            self.assertIn(
                "setup/run/verification/paper_reproduction.json",
                names,
            )
            self.assertNotIn(
                "setup/run/predictions/rows.parquet",
                names,
            )

    def test_public_reference_is_only_the_publication_projection(self) -> None:
        expected = {
            "02_benchmark_registry.csv",
            "03_rq1_distortion_results.csv",
            "04_rq2_decision_results.csv",
            "05_rq3_stability_results.csv",
            "06_rq4_results.csv",
            "08_end_to_end_results.csv",
            "manifest.json",
        }
        with zipfile.ZipFile(
            ROOT / "reference" / "reference_results.zip"
        ) as archive:
            self.assertEqual(set(archive.namelist()), expected)
        forbidden = {
            "01_study_registry.csv",
            "07_registered_extensions_results.csv",
            "09_scientific_claim_registry.csv",
            "10_verification_lineage.csv",
            "11_metric_cell_results.parquet",
        }
        public_names = {
            path.name
            for path in ROOT.rglob("*")
            if path.is_file()
        }
        self.assertTrue(forbidden.isdisjoint(public_names))


if __name__ == "__main__":
    unittest.main()
