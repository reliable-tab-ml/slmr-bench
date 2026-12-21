from __future__ import annotations

import unittest

import numpy as np

from slmr_bench.paper_results import (
    _submitted_rq3_split_variance_fraction,
)
from slmr_bench.registries import MetricSpec
from slmr_bench.stage05 import DEPLOYMENT_THRESHOLD, compute_metric_set
from slmr_bench.stage06 import (
    _correction_row,
    _metric_values_from_weights,
    _submitted_rq4_baselines,
)


class SubmittedEstimandLineageTests(unittest.TestCase):
    @staticmethod
    def _recall_spec() -> dict[str, MetricSpec]:
        return {
            "recall": MetricSpec(
                metric_id="recall",
                family="classification",
                direction="higher",
                valid_range=(0.0, 1.0),
                undefined_if="no_positives",
            )
        }

    def test_registered_rq4_correction_metric_uses_fixed_threshold(self) -> None:
        self.assertEqual(DEPLOYMENT_THRESHOLD, 0.5)
        values = _metric_values_from_weights(
            np.asarray([0, 0, 1, 1], dtype=np.int8),
            np.asarray([0.10, 0.45, 0.49, 0.90], dtype=np.float64),
            np.ones(4, dtype=np.float64),
            self._recall_spec(),
            "observed_only",
            4,
        )
        self.assertTrue(values["recall"]["valid"])
        self.assertEqual(values["recall"]["value"], 0.5)

    def test_rq4_unweighted_baseline_does_not_use_weighted_binned_auprc(self) -> None:
        metric_specs = {
            "auprc": MetricSpec(
                metric_id="auprc",
                family="ranking",
                direction="higher",
                valid_range=(0.0, 1.0),
                undefined_if="no_positives",
            )
        }
        rows = 20_001
        y_score = np.linspace(0.0, 1.0, rows, dtype=np.float64)
        y_true = ((np.arange(rows) % 7) == 0).astype(np.int8)
        selected = (np.arange(rows) % 3) != 0
        reference, observed = _submitted_rq4_baselines(
            y_true,
            y_score,
            selected,
            metric_specs,
            ("auprc",),
        )
        exact_observed = compute_metric_set(
            y_true[selected],
            y_score[selected],
            metric_specs,
            DEPLOYMENT_THRESHOLD,
        )
        binned_observed = _metric_values_from_weights(
            y_true[selected],
            y_score[selected],
            np.ones(int(selected.sum()), dtype=np.float64),
            metric_specs,
            "observed_only",
            rows,
        )
        self.assertEqual(reference["auprc"]["valid"], True)
        self.assertEqual(
            observed["auprc"]["value"],
            exact_observed["auprc"]["value"],
        )
        self.assertNotEqual(
            observed["auprc"]["value"],
            binned_observed["auprc"]["value"],
        )

    def test_rq4_correction_uses_registered_stage05_baseline(self) -> None:
        row = _correction_row(
            {"task_id": "test-task"},
            "observed_only",
            "recall",
            {
                "value": 0.7,
                "valid": True,
                "undefined_reason": None,
                "direction": "higher",
            },
            0.8,
            0.6,
            0.2,
            True,
            None,
            {
                "ess": 4.0,
                "ess_fraction": 1.0,
                "weight_p99": 1.0,
                "clipped_fraction": 0.0,
            },
        )
        self.assertEqual(row["reference_metric_value"], 0.8)
        self.assertEqual(row["observed_metric_value"], 0.6)
        self.assertAlmostEqual(row["observed_error"], 0.2)
        self.assertAlmostEqual(row["corrected_error"], 0.1)
        self.assertAlmostEqual(row["error_delta"], 0.1)

    def test_submitted_rq3_variance_fraction_is_component_derived(self) -> None:
        self.assertEqual(
            _submitted_rq3_split_variance_fraction(1.0, 3.0),
            0.75,
        )
        self.assertIsNone(
            _submitted_rq3_split_variance_fraction(0.0, 0.0)
        )


if __name__ == "__main__":
    unittest.main()
