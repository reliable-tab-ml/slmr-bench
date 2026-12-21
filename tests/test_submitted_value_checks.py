"""The record-only switch for submitted-value checks.

By default (enforce) a failed check must stop the run; record mode must
keep going, keep the verdicts visible, and write the full comparison detail.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slmr_bench import paper_results, pipeline  # noqa: E402
from slmr_bench import submitted_value_checks as checks  # noqa: E402
from slmr_bench.config import ConfigError  # noqa: E402
from slmr_bench.edition import EDITION  # noqa: E402

VARIABLE = checks.ENVIRONMENT_VARIABLE


def _env(value: str | None):
    if value is None:
        cleared = {
            key: item for key, item in os.environ.items() if key != VARIABLE
        }
        return mock.patch.dict(os.environ, cleared, clear=True)
    return mock.patch.dict(os.environ, {VARIABLE: value})


class ModeTests(unittest.TestCase):
    def test_default_is_enforce(self) -> None:
        with _env(None):
            self.assertEqual(checks.mode(), "enforce")
            self.assertFalse(checks.record_only())

    def test_record_is_case_and_space_insensitive(self) -> None:
        with _env(" Record "):
            self.assertEqual(checks.mode(), "record")
            self.assertTrue(checks.record_only())

    def test_empty_value_is_enforce(self) -> None:
        with _env(""):
            self.assertEqual(checks.mode(), "enforce")

    def test_unknown_value_is_an_error(self) -> None:
        with _env("off"):
            with self.assertRaises(ConfigError):
                checks.mode()

    def test_enforce_summary_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as directory, _env(None):
            summary = checks.summarize(directory)
            self.assertEqual(summary["mode"], "enforce")
            self.assertEqual(checks.summary_lines(summary), [])
            self.assertEqual(list(Path(directory).rglob("*")), [])


class GateTests(unittest.TestCase):
    @staticmethod
    def _stage() -> dict:
        return {"status": "PASS", "outputs": {"a": "x"}, "checks": {"k": True}}

    @staticmethod
    def _gate(status: str) -> dict:
        return {
            "status": status,
            "blockers": [] if status == "PASS" else ["value:outside=3"],
            "warnings": [],
            "outputs": {"numerical_gate": "g.json"},
        }

    def test_enforce_blocks_on_gate_failure(self) -> None:
        with _env(None):
            merged = pipeline._run_with_submitted_value_gate(
                self._stage, lambda: self._gate("FAIL")
            )
        self.assertEqual(merged["status"], "BLOCKED")
        self.assertEqual(merged["blockers"], ["value:outside=3"])
        self.assertNotIn("submitted_value_gate_recorded_failure", merged)

    def test_record_continues_and_keeps_the_verdict(self) -> None:
        with _env("record"):
            merged = pipeline._run_with_submitted_value_gate(
                self._stage, lambda: self._gate("FAIL")
            )
        self.assertEqual(merged["status"], "PASS")
        self.assertEqual(merged["blockers"], [])
        self.assertTrue(merged["submitted_value_gate_recorded_failure"])
        self.assertFalse(
            merged["checks"]["submitted_values_within_registered_tolerance"]
        )
        self.assertIn(
            "submitted_value_gate_recorded_failure:value:outside=3",
            merged["warnings"],
        )

    def test_passing_gate_is_identical_in_both_modes(self) -> None:
        with _env(None):
            enforced = pipeline._run_with_submitted_value_gate(
                self._stage, lambda: self._gate("PASS")
            )
        with _env("record"):
            recorded = pipeline._run_with_submitted_value_gate(
                self._stage, lambda: self._gate("PASS")
            )
        self.assertEqual(enforced, recorded)
        self.assertEqual(enforced["status"], "PASS")


class RowCoverageTests(unittest.TestCase):
    def setUp(self) -> None:
        paper_results._ROW_COVERAGE_DIFFERENCES.clear()
        self.candidate = pd.DataFrame({"a": [1, 2, 3], "value": [0.1, 0.2, 0.3]})
        self.reference = pd.DataFrame(
            {"a": [1, 2, 4], "result_id": ["R1", "R2", "R4"]}
        )

    def test_enforce_raises_on_different_row_sets(self) -> None:
        with _env(None):
            with self.assertRaises(ConfigError):
                paper_results._attach_result_ids(
                    self.candidate, self.reference, ["a"]
                )
        self.assertEqual(paper_results._ROW_COVERAGE_DIFFERENCES, [])

    def test_record_keeps_matching_rows_and_lists_the_rest(self) -> None:
        with _env("record"):
            output = paper_results._attach_result_ids(
                self.candidate, self.reference, ["a"]
            )
        self.assertEqual(len(output), 3)
        ids = dict(zip(output["a"], output["result_id"]))
        self.assertEqual(ids[1], "R1")
        self.assertEqual(ids[2], "R2")
        self.assertTrue(str(ids[3]).startswith("UNMATCHED-"))
        difference = paper_results._ROW_COVERAGE_DIFFERENCES[0]
        self.assertEqual(
            [item["result_id"] for item in difference["missing"]], ["R4"]
        )
        self.assertEqual(len(difference["extra"]), 1)

    def test_same_row_sets_are_identical_in_both_modes(self) -> None:
        reference = pd.DataFrame(
            {"a": [1, 2, 3], "result_id": ["R1", "R2", "R3"]}
        )
        with _env(None):
            enforced = paper_results._attach_result_ids(
                self.candidate, reference, ["a"]
            )
        with _env("record"):
            recorded = paper_results._attach_result_ids(
                self.candidate, reference, ["a"]
            )
        pd.testing.assert_frame_equal(enforced, recorded)
        self.assertEqual(paper_results._ROW_COVERAGE_DIFFERENCES, [])

    def _compare(self):
        candidate = pd.DataFrame(
            {"result_id": ["R1", "R2", "UNMATCHED-x"], "value": [1.0, 2.5, 9.0]}
        )
        reference = pd.DataFrame(
            {"result_id": ["R1", "R2", "R4"], "value": [1.0, 2.0, 4.0]}
        )
        return paper_results._compare_table(
            "t.csv",
            candidate,
            reference,
            absolute_tolerance=1e-4,
            relative_tolerance=0.0,
        )

    def test_enforce_table_comparison_stops_at_row_identity(self) -> None:
        with _env(None):
            report, issues = self._compare()
        self.assertEqual(report["status"], "FAIL")
        self.assertIsNone(report["mismatch_cells"])
        self.assertEqual(issues, [])

    def test_record_table_comparison_covers_common_rows(self) -> None:
        with _env("record"):
            report, issues = self._compare()
        self.assertEqual(report["status"], "FAIL")
        self.assertFalse(report["row_identity_exact"])
        self.assertEqual(report["compared_common_rows"], 2)
        self.assertEqual(report["missing_result_ids"], 1)
        self.assertEqual(report["extra_result_ids"], 1)
        kinds = sorted(issue["mismatch_type"] for issue in issues)
        self.assertIn("row_missing_from_run", kinds)
        self.assertIn("row_not_in_submitted_results", kinds)
        numeric = [issue for issue in issues if issue["result_id"] == "R2"]
        self.assertEqual(len(numeric), 1)
        self.assertEqual(report["mismatch_cells"], 3)


class RecordTests(unittest.TestCase):
    def test_record_files_and_summary(self) -> None:
        passing = {
            "status": "PASS",
            "fatal": False,
            "warnings": [],
            "failures": [],
            "max_absolute_difference": 1e-9,
            "deployment_threshold": 0.4,
            "expected_deployment_threshold": 0.4,
            "deployment_threshold_absolute_difference": 0.0,
            "metric_comparisons": [
                {
                    "metric_id": "auprc",
                    "expected": 0.5,
                    "actual": 0.5,
                    "absolute_difference": 0.0,
                    "within_final_paper_tolerance": True,
                }
            ],
        }
        failing = {
            **passing,
            "status": "FAIL",
            "fatal": True,
            "failures": ["auprc:actual=0.6:expected=0.5:abs_diff=0.1"],
            "max_absolute_difference": 0.1,
        }
        candidate = pd.DataFrame({"k": ["a", "b"], "v": [1.0, 2.0], "f": ["x", "y"]})
        expected = pd.DataFrame({"k": ["a", "c"], "v": [1.5, 3.0], "f": ["x", "z"]})
        comparison = {
            "status": "FAIL",
            "outcome": "FAIL",
            "blockers": ["semantic_key_domain_mismatch"],
            "warnings": [],
            "actual_rows": 2,
            "expected_rows": 2,
            "missing_keys": 1,
            "extra_keys": 1,
            "columns": {"v": {"max_abs_diff": 0.5}},
        }
        with tempfile.TemporaryDirectory() as directory, _env("record"):
            root = Path(directory)
            checks.record_prediction_cell(
                root, task_id="T1", split_id="s0", model_id="C1",
                source="fit", guard=passing,
            )
            checks.record_prediction_cell(
                root, task_id="T1", split_id="s0", model_id="C2",
                source="fit", guard=failing,
            )
            checks.record_gate(
                root, stage_number=9, candidate=candidate, expected=expected,
                keys=("k",), numeric=("v",), exact=("f",),
                comparison=comparison,
            )
            checks.record_row_coverage(
                root,
                [
                    {
                        "scope": "semantic_result_coverage",
                        "keys": ["k"],
                        "missing": [{"result_id": "R9", "values": {"k": "c"}}],
                        "extra": [
                            {"result_id": "UNMATCHED-1", "values": {"k": "b"}}
                        ],
                    }
                ],
            )
            checks.record_paper_results(
                root,
                {
                    "status": "FAIL",
                    "outcome": "FAIL",
                    "counts": {"mismatch_cells": 7, "warning_cells": 0},
                    "tables": {},
                    "blockers": ["all_tables_pass"],
                    "outputs": {"mismatches": "m.csv"},
                },
            )
            summary = checks.summarize(root)
            base = checks.record_root(root)
            self.assertTrue((base / "prediction_guard_cells.parquet").is_file())
            self.assertTrue((base / "prediction_guard_metrics.parquet").is_file())
            rows = pd.read_parquet(base / "stage09_submitted_values_rows.parquet")
            self.assertEqual(
                sorted(rows["row_presence"]),
                ["actual_only", "both", "expected_only"],
            )
            coverage = pd.read_parquet(base / "result_row_coverage.parquet")
            self.assertEqual(
                sorted(coverage["presence"]), ["run_only", "submitted_only"]
            )
            stored = json.loads(
                checks.record_path(root).read_text(encoding="utf-8")
            )
        self.assertEqual(stored["edition"], EDITION)
        self.assertEqual(summary["mode"], "record")
        self.assertEqual(
            [item["check"] for item in summary["checks"]],
            [
                "prediction_guard",
                "stage09_submitted_values",
                "result_row_coverage",
                "paper_results",
            ],
        )
        self.assertEqual(summary["recorded_failures"], 3)
        self.assertEqual(summary["first_stop"]["check"], "prediction_guard")
        self.assertEqual(summary["first_stop"]["where"]["model_id"], "C2")
        guard = summary["checks"][0]
        self.assertEqual(guard["compared"], 2)
        self.assertEqual(guard["mismatches"], 1)
        self.assertEqual(guard["reference_verdict"], "STOP")
        text = " ".join(checks.summary_lines(summary))
        self.assertIn("NOT a pass", text)
        self.assertIn("stage 6", text)

    def test_only_final_comparison_failing_is_not_an_early_stop(self) -> None:
        with tempfile.TemporaryDirectory() as directory, _env("record"):
            checks.record_paper_results(
                directory,
                {
                    "status": "FAIL",
                    "counts": {"mismatch_cells": 2, "warning_cells": 0},
                    "tables": {},
                    "blockers": ["all_tables_pass"],
                    "outputs": {},
                },
            )
            summary = checks.summarize(directory)
        self.assertEqual(summary["recorded_failures"], 0)
        self.assertEqual(summary["first_stop"]["check"], "paper_results")


class PrintedSummaryTests(unittest.TestCase):
    """The printed track summary must not read as a pass after recorded failures."""

    @staticmethod
    def _printed(result: dict) -> str:
        import contextlib
        import io

        from slmr_bench import cli

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            cli._print_track_summary(result)
        return buffer.getvalue()

    @staticmethod
    def _result(recorded_failures: int | None) -> dict:
        step: dict = {"name": "full", "status": "PASS"}
        if recorded_failures is not None:
            step["submitted_value_checks"] = {
                "mode": "record",
                "recorded_failures": recorded_failures,
                "first_stop": (
                    {
                        "check": "prediction_guard",
                        "stage": 6,
                        "stage_name": "models_and_predictions",
                    }
                    if recorded_failures
                    else None
                ),
                "outputs": {"record": "setup/run/verification/x.json"},
            }
        return {"track": "full", "status": "PASS", "steps": [step]}

    def test_default_mode_prints_the_v150_verdict(self) -> None:
        text = self._printed(self._result(None))
        self.assertIn("Full scope passed", text)
        self.assertNotIn("Record-only mode", text)

    def test_recorded_failures_are_not_printed_as_a_pass(self) -> None:
        text = self._printed(self._result(2))
        self.assertNotIn("Full scope passed", text)
        self.assertIn("not a pass against the submitted values", text)
        self.assertIn("Recorded early failures: 2", text)
        self.assertIn("stage 6 models_and_predictions", text)

    def test_record_mode_without_failures_keeps_the_verdict(self) -> None:
        text = self._printed(self._result(0))
        self.assertIn("Full scope passed", text)
        self.assertIn("Recorded early failures: 0", text)


if __name__ == "__main__":
    unittest.main()
