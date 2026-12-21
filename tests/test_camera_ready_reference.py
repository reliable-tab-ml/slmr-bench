from __future__ import annotations

from pathlib import Path
import unittest

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "reference" / "camera_ready_tables"
TARGETED = ["P2", "P3", "P4", "P5"]


class CameraReadyReferenceTests(unittest.TestCase):
    """The reference values that are not part of reference_results.zip."""

    def setUp(self) -> None:
        self.generator = pd.read_csv(TABLES / "10_generator_sensitivity.csv")

    def test_generator_reference_covers_the_seven_budgets(self) -> None:
        self.assertEqual(
            sorted(self.generator["budget"].unique()),
            [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5],
        )
        # two generators x two rosters x three endpoints x five policies
        # x seven budgets
        self.assertEqual(len(self.generator), 420)
        # a cell without any valid value of one family covers 15 families
        self.assertLessEqual(set(self.generator["family_n"]), {15, 16})

    def test_roster_exclusion_values_of_the_paper(self) -> None:
        targeted = self.generator[self.generator["policy_id"].isin(TARGETED)]
        wide = targeted.pivot_table(
            index=["generator", "endpoint", "policy_id", "budget"],
            columns="model_scope",
            values="population_mean",
        )
        change = (
            (wide["generator_excluded"] - wide["all_models"])
            .abs()
            .groupby(level=["generator", "endpoint"])
            .mean()
        )
        expected = {
            ("C1", "absolute_distortion"): "0.00120",
            ("C1", "model_selection_regret"): "0.00577",
            ("C5", "absolute_distortion"): "0.00046",
            ("C5", "model_selection_regret"): "0.00052",
        }
        for key, display in expected.items():
            self.assertEqual(f"{change[key]:.5f}", display, key)

    def test_rank_correlations_of_the_paper(self) -> None:
        at_ten = self.generator[
            self.generator["policy_id"].isin(TARGETED)
            & ((self.generator["budget"] - 0.10).abs() < 1e-12)
        ]
        expected = {
            ("C1", "all_models"): "-0.60",
            ("C5", "all_models"): "-0.80",
            ("C1", "generator_excluded"): "-0.80",
            ("C5", "generator_excluded"): "-0.80",
        }
        for (generator, scope), display in expected.items():
            rows = at_ten[
                (at_ten["generator"] == generator)
                & (at_ten["model_scope"] == scope)
            ]
            distortion = rows[
                rows["endpoint"] == "absolute_distortion"
            ].set_index("policy_id")["population_mean"]
            regret = rows[
                rows["endpoint"] == "model_selection_regret"
            ].set_index("policy_id")["population_mean"]
            correlation = distortion.rank().corr(regret.rank())
            self.assertEqual(f"{correlation:.2f}", display, (generator, scope))

    def test_source_table_sizes_cover_the_22_tasks(self) -> None:
        source = pd.read_csv(TABLES / "11_source_table_columns.csv")
        self.assertEqual(
            list(source.columns), ["task_id", "source_rows", "source_columns"]
        )
        self.assertEqual(len(source), 22)
        self.assertEqual(source["task_id"].nunique(), 22)
        self.assertTrue((source["source_columns"] > 0).all())


if __name__ == "__main__":
    unittest.main()
