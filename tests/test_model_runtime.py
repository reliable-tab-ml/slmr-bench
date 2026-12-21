from __future__ import annotations

import sys
import unittest
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slmr_bench.model_runtime import (
    TABICL_NORMALIZATION_ORDER,
    enforce_tabicl_normalization_order,
)


class TabICLRuntimeContractTests(unittest.TestCase):
    def _estimator(self) -> SimpleNamespace:
        generator = SimpleNamespace(
            ensemble_configs_=OrderedDict((("power", "ec-power"), ("none", "ec-none"))),
            feature_shuffles_=OrderedDict((("power", "fs-power"), ("none", "fs-none"))),
            class_shuffles_=OrderedDict((("power", "cs-power"), ("none", "cs-none"))),
            preprocessors_=OrderedDict((("power", "pp-power"), ("none", "pp-none"))),
        )
        return SimpleNamespace(
            ensemble_generator_=generator,
            model_kv_cache_=OrderedDict((("power", "kv-power"), ("none", "kv-none"))),
        )

    def test_declared_order_is_applied_consistently(self) -> None:
        estimator = self._estimator()

        observed = enforce_tabicl_normalization_order(estimator)

        self.assertIs(observed, estimator)
        generator = estimator.ensemble_generator_
        for attribute in (
            "ensemble_configs_",
            "feature_shuffles_",
            "class_shuffles_",
            "preprocessors_",
        ):
            self.assertEqual(
                tuple(getattr(generator, attribute)),
                TABICL_NORMALIZATION_ORDER,
            )
        self.assertEqual(
            tuple(estimator.model_kv_cache_),
            TABICL_NORMALIZATION_ORDER,
        )

    def test_reordering_preserves_group_values(self) -> None:
        estimator = self._estimator()
        before = dict(estimator.ensemble_generator_.ensemble_configs_)

        enforce_tabicl_normalization_order(estimator)

        self.assertEqual(
            dict(estimator.ensemble_generator_.ensemble_configs_),
            before,
        )

    def test_unfitted_estimator_is_rejected(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "not fitted"):
            enforce_tabicl_normalization_order(SimpleNamespace())

    def test_missing_declared_group_is_rejected(self) -> None:
        estimator = self._estimator()
        estimator.ensemble_generator_.preprocessors_.pop("power")

        with self.assertRaisesRegex(RuntimeError, "do not match"):
            enforce_tabicl_normalization_order(estimator)

    def test_duplicate_declared_group_is_rejected(self) -> None:
        estimator = self._estimator()

        with self.assertRaisesRegex(ValueError, "duplicates"):
            enforce_tabicl_normalization_order(estimator, ("none", "none"))


if __name__ == "__main__":
    unittest.main()
