from __future__ import annotations

import tempfile
import unittest
from io import StringIO
from pathlib import Path

import pandas as pd

from slmr_bench.stage07 import (
    _apply_registered_rq3_exchange_boundary,
    _load_winner_stability_units,
)


class Stage07WinnerValidityTests(unittest.TestCase):
    def test_registered_rq3_exchange_boundary_matches_csv_contract(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "family_id": "A01",
                    "winner_stability_across_masks": 0.6833333333333332,
                    "winner_stability_across_splits": 0.6111111111111112,
                    "between_split_variance": 0.125,
                }
            ]
        )
        columns = [
            "winner_stability_across_masks",
            "winner_stability_across_splits",
        ]
        expected = pd.read_csv(StringIO(frame[columns].to_csv(index=False)))

        actual = _apply_registered_rq3_exchange_boundary(frame)

        pd.testing.assert_frame_equal(actual[columns], expected, check_dtype=False)
        self.assertEqual(actual.iloc[0]["family_id"], "A01")
        self.assertEqual(float(actual.iloc[0]["between_split_variance"]), 0.125)

    def test_all_invalid_auprc_mask_is_not_assigned_a_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            decision_path = root / "decisions.parquet"
            rows = [
                {
                    "task_id": "A01-T1",
                    "split_id": "A01-T1::split_00",
                    "split_index": 0,
                    "mask_id": f"mask-{mask_repeat}",
                    "policy_id": "P1",
                    "budget": 0.1,
                    "mask_repeat": mask_repeat,
                    "decision_type": "model_ranking",
                    "selection_role": "primary",
                    "selection_metric_id": "auprc",
                    "observed_top_model_id": model_id,
                }
                for mask_repeat, model_id in [(0, None), (1, "C1")]
            ]
            pd.DataFrame(rows).to_parquet(decision_path, index=False)
            manifest = pd.DataFrame([{"decision_path": decision_path.name}])

            mask_units, split_units = _load_winner_stability_units(
                root,
                manifest,
                {"A01-T1": "A01"},
                16,
            )

            self.assertEqual(len(mask_units), 1)
            self.assertEqual(int(mask_units.iloc[0]["evaluable_winner_masks"]), 1)
            self.assertEqual(mask_units.iloc[0]["split_modal_winner"], "C1")
            self.assertEqual(float(mask_units.iloc[0]["winner_stability_across_masks"]), 1.0)
            self.assertEqual(split_units.iloc[0]["split_modal_winner"], "C1")

    def test_all_invalid_group_remains_non_evaluable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            decision_path = root / "decisions.parquet"
            pd.DataFrame(
                [
                    {
                        "task_id": "A01-T1",
                        "split_id": "A01-T1::split_00",
                        "split_index": 0,
                        "mask_id": "mask-0",
                        "policy_id": "P1",
                        "budget": 0.1,
                        "mask_repeat": 0,
                        "decision_type": "model_ranking",
                        "selection_role": "primary",
                        "selection_metric_id": "auprc",
                        "observed_top_model_id": None,
                    }
                ]
            ).to_parquet(decision_path, index=False)
            manifest = pd.DataFrame([{"decision_path": decision_path.name}])

            mask_units, _ = _load_winner_stability_units(
                root,
                manifest,
                {"A01-T1": "A01"},
                16,
            )

            self.assertEqual(int(mask_units.iloc[0]["evaluable_winner_masks"]), 0)
            self.assertIsNone(mask_units.iloc[0]["split_modal_winner"])
            self.assertTrue(pd.isna(mask_units.iloc[0]["winner_stability_across_masks"]))


if __name__ == "__main__":
    unittest.main()
