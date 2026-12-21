from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from slmr_bench.intermediate_gates import (
    RQ3_KEYS,
    RQ3_NUMERIC,
    RQ4_EXACT,
    RQ4_KEYS,
    RQ4_NUMERIC,
    _compare_semantic_domain,
    _gate_report,
    _rq3_family_reference,
    _rq4_correction_reference,
)
from slmr_bench.paper_results import _load_reference_tables
from slmr_bench.pipeline import _run_with_submitted_value_gate


class IntermediateGateTests(unittest.TestCase):
    ROOT = Path(__file__).resolve().parents[1]

    def test_bundled_reference_supports_both_early_gate_domains(self) -> None:
        references = _load_reference_tables(
            self.ROOT / "reference" / "reference_results.zip"
        )
        rq4 = _rq4_correction_reference(references["06_rq4_results.csv"])
        rq4_report = _compare_semantic_domain(
            rq4,
            rq4.copy(),
            keys=RQ4_KEYS,
            numeric=RQ4_NUMERIC,
            exact=RQ4_EXACT,
            absolute_tolerance=1.0e-10,
            relative_tolerance=1.0e-8,
        )
        self.assertEqual(rq4_report["status"], "PASS")
        self.assertGreater(len(rq4), 0)

        rq3_reference = references["05_rq3_stability_results.csv"]
        family_keys = rq3_reference[
            rq3_reference["aggregation_level"].eq("family")
            & rq3_reference["endpoint"].eq("variance_decomposition")
        ][["family_id", "policy_id", "budget", "metric_id"]].rename(
            columns={"policy_id": "policy", "metric_id": "metric"}
        )
        rq3 = _rq3_family_reference(rq3_reference, family_keys)
        rq3_report = _compare_semantic_domain(
            rq3,
            rq3.copy(),
            keys=RQ3_KEYS,
            numeric=RQ3_NUMERIC,
            absolute_tolerance=1.0e-10,
            relative_tolerance=1.0e-8,
        )
        self.assertEqual(rq3_report["status"], "PASS")
        self.assertGreater(len(rq3), 0)

    def test_semantic_gate_requires_exact_keys_and_registered_numeric_values(
        self,
    ) -> None:
        expected = pd.DataFrame(
            {
                "key": ["a", "b"],
                "value": [0.1, 0.2],
                "decision": ["positive", "null"],
            }
        )
        actual = expected.copy()
        actual.loc[0, "value"] += 1.0e-12
        report = _compare_semantic_domain(
            actual,
            expected,
            keys=("key",),
            numeric=("value",),
            exact=("decision",),
            absolute_tolerance=1.0e-10,
            relative_tolerance=1.0e-8,
        )
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["missing_keys"], 0)
        self.assertEqual(report["extra_keys"], 0)

        actual.loc[0, "value"] = 0.11
        failed = _compare_semantic_domain(
            actual,
            expected,
            keys=("key",),
            numeric=("value",),
            exact=("decision",),
            absolute_tolerance=1.0e-10,
            relative_tolerance=1.0e-8,
        )
        self.assertEqual(failed["status"], "FAIL")
        self.assertEqual(
            failed["columns"]["value"][
                "finite_outside_registered_tolerance"
            ],
            1,
        )

    def test_stage_and_gate_results_are_one_fail_closed_stage(self) -> None:
        stage = {
            "stage06_status": "PASS",
            "checks": {"structure": True},
            "outputs": {"stage": "stage.json"},
            "blockers": [],
        }
        gate = {
            "status": "FAIL",
            "checks": {"submitted": False},
            "outputs": {"numerical_gate": "gate.json"},
            "blockers": ["effect:outside_registered_tolerance=1"],
        }
        result = _run_with_submitted_value_gate(
            lambda: stage,
            lambda: gate,
        )

        self.assertEqual(result["status"], "BLOCKED")
        self.assertFalse(
            result["checks"][
                "submitted_values_within_registered_tolerance"
            ]
        )
        self.assertEqual(result["outputs"]["numerical_gate"], "gate.json")
        self.assertEqual(
            result["blockers"],
            ["effect:outside_registered_tolerance=1"],
        )

    def test_registered_model_reduction_drift_warns_without_blocking(self) -> None:
        expected = pd.DataFrame(
            {
                "key": ["a"],
                "value": [0.25],
                "decision": ["supported"],
            }
        )
        actual = expected.copy()
        actual.loc[0, "value"] += 3.2e-6
        report = _compare_semantic_domain(
            actual,
            expected,
            keys=("key",),
            numeric=("value",),
            exact=("decision",),
            absolute_tolerance=1.0e-10,
            relative_tolerance=1.0e-8,
            model_reduction_warning_tolerance=1.0e-4,
        )
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(
            report["outcome"],
            "PASS_WITH_NUMERICAL_WARNINGS",
        )
        self.assertEqual(
            report["columns"]["value"][
                "finite_model_reduction_warning_cells"
            ],
            1,
        )
        self.assertEqual(
            report["columns"]["value"]["finite_blocking_cells"],
            0,
        )

    def test_model_reduction_drift_above_warning_boundary_blocks(self) -> None:
        expected = pd.DataFrame({"key": ["a"], "value": [0.25]})
        actual = expected.copy()
        actual.loc[0, "value"] += 1.1e-4
        report = _compare_semantic_domain(
            actual,
            expected,
            keys=("key",),
            numeric=("value",),
            absolute_tolerance=1.0e-10,
            relative_tolerance=1.0e-8,
            model_reduction_warning_tolerance=1.0e-4,
        )
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(
            report["columns"]["value"]["finite_blocking_cells"],
            1,
        )

    def test_exact_decision_change_is_never_a_warning(self) -> None:
        expected = pd.DataFrame(
            {"key": ["a"], "value": [0.25], "decision": ["supported"]}
        )
        actual = expected.copy()
        actual.loc[0, "value"] += 3.2e-6
        actual.loc[0, "decision"] = "negative"
        report = _compare_semantic_domain(
            actual,
            expected,
            keys=("key",),
            numeric=("value",),
            exact=("decision",),
            absolute_tolerance=1.0e-10,
            relative_tolerance=1.0e-8,
            model_reduction_warning_tolerance=1.0e-4,
        )
        self.assertEqual(report["status"], "FAIL")
        self.assertIn("decision:exact_mismatch=1", report["blockers"])

    def test_nonfinite_structure_is_a_blocking_numeric_mismatch(self) -> None:
        expected = pd.DataFrame({"key": ["a"], "value": [1.0]})
        actual = pd.DataFrame({"key": ["a"], "value": [float("inf")]})
        report = _compare_semantic_domain(
            actual,
            expected,
            keys=("key",),
            numeric=("value",),
            absolute_tolerance=1.0e-10,
            relative_tolerance=1.0e-8,
        )
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(
            report["columns"]["value"][
                "nonfinite_structure_mismatches"
            ],
            1,
        )

    def test_gate_output_path_is_run_relative(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference.zip"
            reference.write_bytes(b"reference")
            output = root / "setup" / "run" / "verification" / "gate.json"
            report = _gate_report(
                root_path=root,
                stage_number=9,
                comparison={
                    "status": "PASS",
                    "actual_rows": 1,
                    "expected_rows": 1,
                    "missing_keys": 0,
                    "extra_keys": 0,
                    "duplicate_actual_keys": 0,
                    "duplicate_expected_keys": 0,
                    "blockers": [],
                },
                reference_archive=reference,
                output_path=output,
                absolute_tolerance=1.0e-10,
                relative_tolerance=1.0e-8,
                model_reduction_warning_tolerance=1.0e-4,
            )
            self.assertEqual(
                report["outputs"]["numerical_gate"],
                str(output.relative_to(root)),
            )
            self.assertTrue(output.is_file())


if __name__ == "__main__":
    unittest.main()
