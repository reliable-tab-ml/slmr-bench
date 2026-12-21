from __future__ import annotations

import unittest

import pandas as pd

from slmr_bench.paper_results import (
    _compare_table,
    _rq2_full_label_not_evaluable_mask,
)


class Stage14ComparisonPolicyTests(unittest.TestCase):
    def compare(
        self,
        filename: str,
        candidate: pd.DataFrame,
        reference: pd.DataFrame,
    ) -> tuple[dict[str, object], list[dict[str, object]]]:
        return _compare_table(
            filename,
            candidate,
            reference,
            absolute_tolerance=1.0e-10,
            relative_tolerance=1.0e-8,
        )

    def compare_with_registered_warning(
        self,
        filename: str,
        candidate: pd.DataFrame,
        reference: pd.DataFrame,
    ) -> tuple[dict[str, object], list[dict[str, object]]]:
        return _compare_table(
            filename,
            candidate,
            reference,
            absolute_tolerance=1.0e-10,
            relative_tolerance=1.0e-8,
            model_reduction_warning_tolerance=1.0e-4,
        )

    def test_registered_small_model_reduction_delta_is_warning(self) -> None:
        reference = pd.DataFrame(
            [{"result_id": "R1", "effect": 0.25, "support_status": "supported"}]
        )
        candidate = reference.copy()
        candidate.loc[0, "effect"] += 3.2e-6
        report, issues = self.compare_with_registered_warning(
            "03_rq1_distortion_results.csv", candidate, reference
        )
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["numeric_mismatches"], 0)
        self.assertEqual(report["numeric_warning_cells"], 1)
        self.assertEqual(issues[0]["severity"], "WARNING")

    def test_registered_warning_never_downgrades_exact_decision(self) -> None:
        reference = pd.DataFrame(
            [{"result_id": "R1", "effect": 0.25, "support_status": "supported"}]
        )
        candidate = reference.copy()
        candidate.loc[0, "effect"] += 3.2e-6
        candidate.loc[0, "support_status"] = "negative"
        report, issues = self.compare_with_registered_warning(
            "03_rq1_distortion_results.csv", candidate, reference
        )
        self.assertEqual(report["status"], "FAIL")
        self.assertTrue(
            any(issue["mismatch_type"] == "exact" for issue in issues)
        )

    def test_registered_warning_never_downgrades_large_numeric_drift(self) -> None:
        reference = pd.DataFrame([{"result_id": "R1", "effect": 0.25}])
        candidate = reference.copy()
        candidate.loc[0, "effect"] += 1.1e-4
        report, issues = self.compare_with_registered_warning(
            "03_rq1_distortion_results.csv", candidate, reference
        )
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(issues[0]["severity"], "FAILURE")

    def test_rq1_model_derived_delta_is_final_failure(self) -> None:
        reference = pd.DataFrame(
            [{"result_id": "R1", "effect": 0.25}]
        )
        candidate = reference.copy()
        candidate.loc[0, "effect"] += 0.001
        report, issues = self.compare(
            "03_rq1_distortion_results.csv", candidate, reference
        )
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["warning_cells"], 0)
        self.assertEqual(issues[0]["severity"], "FAILURE")

    def test_rq1_delta_above_identity_tolerance_is_failure(self) -> None:
        reference = pd.DataFrame(
            [{"result_id": "R1", "effect": 0.25}]
        )
        candidate = reference.copy()
        candidate.loc[0, "effect"] += 0.0021
        report, issues = self.compare(
            "03_rq1_distortion_results.csv", candidate, reference
        )
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(issues[0]["severity"], "FAILURE")

    def test_integer_count_is_never_downgraded_to_warning(self) -> None:
        reference = pd.DataFrame(
            [{"result_id": "R1", "observed_label_count": 20}]
        )
        candidate = reference.copy()
        candidate.loc[0, "observed_label_count"] = 21
        report, issues = self.compare(
            "08_end_to_end_results.csv", candidate, reference
        )
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(issues[0]["severity"], "FAILURE")

    def test_rq3_tie_sensitive_pvalue_remains_final_failure(
        self,
    ) -> None:
        reference = pd.DataFrame(
            [
                {
                    "result_id": "R1",
                    "wilcoxon_p": 0.518,
                    "bh_fdr_q": 0.75,
                    "statistical_flag": False,
                }
            ]
        )
        candidate = reference.copy()
        candidate.loc[0, "wilcoxon_p"] = 0.552
        report, issues = self.compare(
            "05_rq3_stability_results.csv", candidate, reference
        )
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(issues[0]["rule"], "numeric_tolerance_exceeded")

        candidate.loc[0, "wilcoxon_p"] = 0.049
        report, issues = self.compare(
            "05_rq3_stability_results.csv", candidate, reference
        )
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(issues[0]["severity"], "FAILURE")

    def test_rq3_pvalue_requires_exact_registered_decision(self) -> None:
        reference = pd.DataFrame(
            [
                {
                    "result_id": "R1",
                    "wilcoxon_p": 0.518,
                    "bh_fdr_q": 0.75,
                    "statistical_flag": False,
                }
            ]
        )
        candidate = reference.copy()
        candidate.loc[0, "wilcoxon_p"] = 0.552
        candidate.loc[0, "statistical_flag"] = True
        report, issues = self.compare(
            "05_rq3_stability_results.csv", candidate, reference
        )
        self.assertEqual(report["status"], "FAIL")
        self.assertTrue(
            any(issue["severity"] == "FAILURE" for issue in issues)
        )

    def test_rq4_derived_boundary_change_is_hard_failure(self) -> None:
        reference = pd.DataFrame(
            [
                {
                    "result_id": "R1",
                    "result_type": "correction",
                    "effect": 0.0102,
                    "ci_low": 0.001,
                    "ci_high": 0.02,
                    "practical_flag": True,
                    "statistical_flag": True,
                    "support_status": "supported",
                }
            ]
        )
        candidate = pd.DataFrame(
            [
                {
                    "result_id": "R1",
                    "result_type": "correction",
                    "effect": 0.0099,
                    "ci_low": -0.001,
                    "ci_high": 0.02,
                    "practical_flag": False,
                    "statistical_flag": False,
                    "support_status": None,
                }
            ]
        )
        report, issues = self.compare(
            "06_rq4_results.csv", candidate, reference
        )
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["warning_cells"], 0)
        self.assertTrue(
            any(issue["severity"] == "FAILURE" for issue in issues)
        )

    def test_rq4_internally_inconsistent_decision_is_hard_failure(self) -> None:
        reference = pd.DataFrame(
            [
                {
                    "result_id": "R1",
                    "result_type": "correction",
                    "effect": 0.0102,
                    "ci_low": 0.001,
                    "ci_high": 0.02,
                    "practical_flag": True,
                    "statistical_flag": True,
                    "support_status": "supported",
                }
            ]
        )
        candidate = reference.copy()
        candidate.loc[0, "effect"] = 0.0099
        # The flag is deliberately left True even though the reproduced
        # effect is below the registered 0.01 boundary.
        report, issues = self.compare(
            "06_rq4_results.csv", candidate, reference
        )
        self.assertEqual(report["status"], "FAIL")
        self.assertTrue(
            any(issue["severity"] == "FAILURE" for issue in issues)
        )

    def test_rq4_interval_numeric_drift_is_final_failure(
        self,
    ) -> None:
        reference = pd.DataFrame(
            [
                {
                    "result_id": "R1",
                    "result_type": "interval",
                    "effect": 0.95,
                    "empirical_coverage": 0.95,
                    "coverage_gap": 0.0,
                    "interval_width": 0.2,
                }
            ]
        )
        candidate = reference.copy()
        candidate.loc[0, "effect"] += 0.0001
        candidate.loc[0, "empirical_coverage"] += 0.0001
        candidate.loc[0, "coverage_gap"] += 0.0001
        candidate.loc[0, "interval_width"] += 0.0001
        report, issues = self.compare(
            "06_rq4_results.csv", candidate, reference
        )
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["warning_cells"], 0)
        self.assertTrue(
            all(issue["severity"] == "FAILURE" for issue in issues)
        )

    def test_unregistered_null_change_is_hard_failure(self) -> None:
        reference = pd.DataFrame(
            [{"result_id": "R1", "support_status": "supported"}]
        )
        candidate = reference.copy()
        candidate.loc[0, "support_status"] = None
        report, issues = self.compare(
            "04_rq2_decision_results.csv", candidate, reference
        )
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(issues[0]["mismatch_type"], "null_structure")

    def test_rq2_full_label_cost_sensitivity_rule_is_domain_based(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "budget": 1.0,
                    "endpoint": "model_selection_regret_cost_utility_sensitivity",
                },
                {
                    "budget": 1.0,
                    "endpoint": "selective_label_classification_threshold_regret_cost_ratio_20_sensitivity",
                },
                {
                    "budget": 0.5,
                    "endpoint": "model_selection_regret_cost_utility_sensitivity",
                },
                {
                    "budget": 1.0,
                    "endpoint": "model_selection_regret_auprc_primary",
                },
            ]
        )
        self.assertEqual(
            _rq2_full_label_not_evaluable_mask(frame).tolist(),
            [True, True, False, False],
        )


if __name__ == "__main__":
    unittest.main()
