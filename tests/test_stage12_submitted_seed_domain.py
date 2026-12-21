from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

from slmr_bench.config import ConfigError
from slmr_bench.stage09 import (
    FIXED_THRESHOLD_DIAGNOSTIC,
    SEED_KEY_COLUMNS,
    _submitted_population_source,
)


ROOT = Path(__file__).resolve().parents[1]


class SubmittedSeedDomainTests(unittest.TestCase):
    @staticmethod
    def _family_endpoint() -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "family_id": "M01",
                    "endpoint_id": FIXED_THRESHOLD_DIAGNOSTIC,
                    "policy_id": "P1",
                    "budget": 0.01,
                    "metric_id": "cost_utility_10",
                    "task_role_group": "primary",
                },
                {
                    "family_id": "M01",
                    "endpoint_id": FIXED_THRESHOLD_DIAGNOSTIC,
                    "policy_id": "P1",
                    "budget": 0.01,
                    "metric_id": "cost_utility_10",
                    "task_role_group": "sensitivity",
                },
            ]
        )

    @staticmethod
    def _seed(role: str = "primary") -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "rq": "RQ2",
                    "population_id": "benchmark_wide_primary",
                    "endpoint_id": FIXED_THRESHOLD_DIAGNOSTIC,
                    "policy_id": "P1",
                    "budget": 0.01,
                    "metric_id": "cost_utility_10",
                    "task_role_group": role,
                    "bootstrap_seed": 123,
                }
            ]
        )

    def test_sensitivity_diagnostic_is_preserved_but_not_inferred(
        self,
    ) -> None:
        original = self._family_endpoint()
        submitted, audit = _submitted_population_source(
            original,
            {"benchmark_wide_primary": ("M01",)},
            self._seed(),
        )
        self.assertEqual(len(original), 2)
        self.assertEqual(len(submitted), 1)
        self.assertEqual(
            set(submitted["task_role_group"]),
            {"primary"},
        )
        self.assertEqual(
            audit[
                "family_sensitivity_diagnostic_rows_preserved_for_audit"
            ],
            1,
        )
        self.assertTrue(audit["exact"])

    def test_missing_submitted_seed_fails_before_inference(self) -> None:
        empty = pd.DataFrame(
            columns=[*SEED_KEY_COLUMNS, "bootstrap_seed"]
        )
        with self.assertRaisesRegex(
            ConfigError,
            "Submitted statistical seed domain mismatch",
        ):
            _submitted_population_source(
                self._family_endpoint(),
                {"benchmark_wide_primary": ("M01",)},
                empty,
            )

    def test_extra_sensitivity_seed_fails_before_inference(self) -> None:
        seeds = pd.concat(
            [self._seed(), self._seed("sensitivity")],
            ignore_index=True,
        )
        with self.assertRaisesRegex(
            ConfigError,
            "Submitted statistical seed domain mismatch",
        ):
            _submitted_population_source(
                self._family_endpoint(),
                {"benchmark_wide_primary": ("M01",)},
                seeds,
            )

    def test_rq3_rows_are_owned_by_stage14_not_stage12(self) -> None:
        rq3 = pd.DataFrame(
            [
                {
                    "rq": "RQ3",
                    "population_id": "benchmark_wide_primary",
                    "endpoint_id": "auprc_winner_stability_across_masks",
                    "policy_id": "P1",
                    "budget": 0.01,
                    "metric_id": "auprc",
                    "task_role_group": "primary",
                    "bootstrap_seed": 456,
                }
            ]
        )
        submitted, audit = _submitted_population_source(
            self._family_endpoint(),
            {"benchmark_wide_primary": ("M01",)},
            pd.concat([self._seed(), rq3], ignore_index=True),
        )
        self.assertEqual(len(submitted), 1)
        self.assertEqual(audit["registered_seed_keys"], 1)
        self.assertEqual(audit["non_owner_seed_rows_ignored"], 1)
        self.assertEqual(audit["non_owner_seed_rows_by_rq"], {"RQ3": 1})
        self.assertTrue(audit["exact"])

    def test_complete_registry_matches_stage12_owned_domain(self) -> None:
        seeds = pd.read_parquet(
            ROOT / "reference" / "statistical_seed_registry.parquet"
        )
        stage12 = seeds[seeds["rq"].isin({"RQ1", "RQ2"})].copy()
        population_ids = sorted(stage12["population_id"].unique())
        populations = {
            population_id: (f"F{index:02d}",)
            for index, population_id in enumerate(
                population_ids,
                start=1,
            )
        }
        family_rows = stage12[
            [
                "population_id",
                "endpoint_id",
                "policy_id",
                "budget",
                "metric_id",
                "task_role_group",
            ]
        ].copy()
        family_rows["family_id"] = family_rows["population_id"].map(
            {
                population_id: families[0]
                for population_id, families in populations.items()
            }
        )
        submitted, audit = _submitted_population_source(
            family_rows.drop(columns=["population_id"]),
            populations,
            seeds,
        )
        self.assertEqual(len(submitted), 4_080)
        self.assertEqual(audit["computed_seed_keys"], 4_080)
        self.assertEqual(audit["registered_seed_keys"], 4_080)
        self.assertEqual(audit["non_owner_seed_rows_ignored"], 240)
        self.assertEqual(
            audit["non_owner_seed_rows_by_rq"],
            {"RQ3": 240},
        )
        self.assertTrue(audit["exact"])


if __name__ == "__main__":
    unittest.main()
