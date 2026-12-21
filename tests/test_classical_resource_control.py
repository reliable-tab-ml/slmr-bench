from __future__ import annotations

import unittest

import pandas as pd

from slmr_bench.classical_prediction import (
    fit_predict_sklearn_like,
)


class ClassicalResourceControlTests(unittest.TestCase):
    def setUp(self) -> None:
        self.x_train = pd.DataFrame(
            {
                "number": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                "category": ["a", "a", "b", "b", "c", "c"],
            }
        )
        self.y_train = pd.Series([0, 0, 0, 1, 1, 1])
        self.x_evaluation = self.x_train.iloc[[1, 4]].copy()

    def test_random_forest_accepts_user_n_jobs(self) -> None:
        scores, metadata = fit_predict_sklearn_like(
            "C2",
            17,
            self.x_train,
            self.y_train,
            self.x_evaluation,
            n_jobs=1,
        )
        self.assertEqual(len(scores), 2)
        self.assertEqual(metadata["requested_n_jobs"], 1)

    def test_zero_n_jobs_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "nonzero integer"):
            fit_predict_sklearn_like(
                "C2",
                17,
                self.x_train,
                self.y_train,
                self.x_evaluation,
                n_jobs=0,
            )

    def test_boolean_n_jobs_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "nonzero integer"):
            fit_predict_sklearn_like(
                "C2",
                17,
                self.x_train,
                self.y_train,
                self.x_evaluation,
                n_jobs=True,
            )


if __name__ == "__main__":
    unittest.main()
