from __future__ import annotations

import unittest

import pandas as pd

from slmr_bench.config import ConfigError
from slmr_bench.paper_results import (
    RQ3_ENDPOINT_COLUMNS,
    RQ3_POPULATIONS,
    STATISTICAL_KEY_COLUMNS,
    _merge_registered_statistics,
    _project_rq3,
    _rq4_support_status,
    _rq3_population,
)


def _population_row() -> dict[str, object]:
    return {
        "rq": "RQ3",
        "aggregation_level": "population",
        "family_id": None,
        "population": "benchmark_wide_primary",
        "population_id": "benchmark_wide_primary",
        "population_role": "primary",
        "policy_id": "P1",
        "budget": 0.01,
        "metric_id": "auprc",
        "task_role_group": "primary",
        "endpoint": "auprc_winner_stability_across_masks",
        "endpoint_id": "auprc_winner_stability_across_masks",
        "stability_type": "across_masks",
        "effect": 0.85,
        "ci_low": 0.80,
        "ci_high": 0.90,
        "practical_flag": True,
        "primary_or_secondary": "primary",
        "analysis_tier": "frozen_protocol_primary",
        "main_eligible": True,
        "appendix_eligible": True,
    }


def _statistics_row() -> dict[str, object]:
    row = {
        key: _population_row()[key]
        for key in STATISTICAL_KEY_COLUMNS
    }
    row.update(
        {
            "sign_flip_p": 0.01,
            "wilcoxon_p": 0.02,
            "bh_fdr_q": 0.03,
            "statistical_flag": True,
        }
    )
    return row


class RegisteredStatisticalMergeTests(unittest.TestCase):
    @staticmethod
    def _rq3_population() -> pd.DataFrame:
        return pd.DataFrame([_population_row()]).drop(
            columns=["population_id", "endpoint_id"]
        )

    @staticmethod
    def _rq3_statistics() -> pd.DataFrame:
        return pd.DataFrame([_statistics_row()])

    @staticmethod
    def _rq3_reference() -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "result_id": "RQ3-test",
                    **_population_row(),
                    **{
                        key: value
                        for key, value in _statistics_row().items()
                        if key not in STATISTICAL_KEY_COLUMNS
                    },
                    "support_status": "supported",
                }
            ]
        ).drop(
            columns=["population_id", "endpoint_id", "task_role_group"]
        )

    @staticmethod
    def _empty_stability() -> pd.DataFrame:
        return pd.DataFrame()

    def test_actual_rq3_schema_without_provisional_statistics(self) -> None:
        population = pd.DataFrame([_population_row()]).drop(
            columns=["population_id", "endpoint_id"]
        )
        statistics = pd.DataFrame([_statistics_row()])
        reference = pd.DataFrame(
            [
                {
                    "result_id": "RQ3-test",
                    **_population_row(),
                    **{
                        key: value
                        for key, value in _statistics_row().items()
                        if key not in STATISTICAL_KEY_COLUMNS
                    },
                    "support_status": "supported",
                }
            ]
        ).drop(columns=["population_id", "endpoint_id", "task_role_group"])

        projected = _project_rq3(
            pd.DataFrame(), population, statistics, reference
        )

        self.assertEqual(projected.loc[0, "result_id"], "RQ3-test")
        self.assertEqual(projected.loc[0, "sign_flip_p"], 0.01)
        self.assertEqual(projected.loc[0, "wilcoxon_p"], 0.02)
        self.assertEqual(projected.loc[0, "bh_fdr_q"], 0.03)
        self.assertTrue(bool(projected.loc[0, "statistical_flag"]))
        self.assertEqual(projected.loc[0, "support_status"], "supported")

    def test_rq3_support_uses_interval_not_combined_bh_flag(self) -> None:
        population = self._rq3_population()
        population.loc[0, "effect"] = 0.61
        population.loc[0, "ci_low"] = 0.51
        population.loc[0, "practical_flag"] = False
        stats = self._rq3_statistics()
        stats.loc[0, "statistical_flag"] = False
        reference = self._rq3_reference()

        projected = _project_rq3(
            self._empty_stability(), population, stats, reference
        )

        self.assertFalse(bool(projected.loc[0, "statistical_flag"]))
        self.assertEqual(
            projected.loc[0, "support_status"], "statistical_only"
        )

    def test_rq3_bh_flag_does_not_replace_interval_support(self) -> None:
        population = self._rq3_population()
        population.loc[0, "effect"] = 0.41
        population.loc[0, "ci_low"] = 0.39
        population.loc[0, "practical_flag"] = False
        stats = self._rq3_statistics()
        stats.loc[0, "statistical_flag"] = True
        reference = self._rq3_reference()

        projected = _project_rq3(
            self._empty_stability(), population, stats, reference
        )

        self.assertTrue(bool(projected.loc[0, "statistical_flag"]))
        self.assertTrue(pd.isna(projected.loc[0, "support_status"]))

    def test_rq4_near_zero_effect_is_not_directional(self) -> None:
        for effect in (0.0, 1.0e-16, -1.0e-16):
            self.assertIsNone(
                _rq4_support_status(
                    effect,
                    practical=False,
                    statistical=True,
                )
            )

    def test_rq4_directional_support_classes(self) -> None:
        self.assertEqual(
            _rq4_support_status(-0.02, True, True), "negative"
        )
        self.assertEqual(
            _rq4_support_status(0.02, True, True), "supported"
        )
        self.assertEqual(
            _rq4_support_status(0.02, True, False), "practical_only"
        )
        self.assertEqual(
            _rq4_support_status(1.0e-6, False, True), "statistical_only"
        )

    def test_registered_values_replace_provisional_values(self) -> None:
        population = pd.DataFrame(
            [
                {
                    **_population_row(),
                    "sign_flip_p": 0.91,
                    "wilcoxon_p": 0.92,
                    "bh_fdr_q": 0.93,
                    "statistical_flag": False,
                }
            ]
        )
        merged = _merge_registered_statistics(
            population,
            pd.DataFrame([_statistics_row()]),
            context="test",
        )
        self.assertEqual(merged.loc[0, "sign_flip_p"], 0.01)
        self.assertEqual(merged.loc[0, "wilcoxon_p"], 0.02)
        self.assertEqual(merged.loc[0, "bh_fdr_q"], 0.03)
        self.assertTrue(bool(merged.loc[0, "statistical_flag"]))

    def test_registered_key_coverage_is_exact(self) -> None:
        population = pd.DataFrame([_population_row()])
        statistics = pd.DataFrame([_statistics_row()])
        statistics.loc[0, "budget"] = 0.02
        with self.assertRaisesRegex(
            ConfigError,
            "registered statistical key coverage differs",
        ):
            _merge_registered_statistics(
                population, statistics, context="test"
            )

    def test_duplicate_registered_key_is_rejected(self) -> None:
        population = pd.DataFrame([_population_row()])
        statistics = pd.DataFrame(
            [_statistics_row(), _statistics_row()]
        )
        with self.assertRaisesRegex(
            ConfigError,
            "registered statistical keys are not unique",
        ):
            _merge_registered_statistics(
                population, statistics, context="test"
            )

    def test_rq3_population_uses_only_auprc_stability_rows(self) -> None:
        stability = pd.DataFrame(
            [
                {
                    "family_id": "A01",
                    "policy": "P1",
                    "budget": 0.01,
                    "metric": "auprc",
                    "winner_stability_across_masks": 0.8,
                    "winner_stability_across_splits": 0.7,
                    "structurally_evaluable": True,
                },
                {
                    "family_id": "A01",
                    "policy": "P1",
                    "budget": 0.01,
                    "metric": "cost_utility_10",
                    "winner_stability_across_masks": 0.0,
                    "winner_stability_across_splits": 0.0,
                    "structurally_evaluable": True,
                },
            ]
        )
        seeds = pd.DataFrame(
            [
                {
                    "rq": "RQ3",
                    "population_id": population,
                    "endpoint_id": endpoint,
                    "policy_id": "P1",
                    "budget": 0.01,
                    "metric_id": "auprc",
                    "task_role_group": "primary",
                    "bootstrap_seed": index + 1,
                }
                for index, (population, endpoint) in enumerate(
                    (
                        (population, endpoint)
                        for population in RQ3_POPULATIONS
                        for endpoint in RQ3_ENDPOINT_COLUMNS
                    )
                )
            ]
        )

        population, _ = _rq3_population(stability, seeds)

        masks = population[
            population["endpoint"].eq(
                "auprc_winner_stability_across_masks"
            )
        ]
        self.assertEqual(len(masks), 3)
        finite = masks["effect"].dropna()
        self.assertEqual(len(finite), 2)
        self.assertTrue(finite.eq(0.8).all())


if __name__ == "__main__":
    unittest.main()
