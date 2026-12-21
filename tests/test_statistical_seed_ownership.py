from __future__ import annotations

from pathlib import Path
import unittest

import pandas as pd

from slmr_bench.config import ConfigError
from slmr_bench.paper_results import _rq3_seed_lookup
from slmr_bench.statistical_seeds import (
    EXPECTED_SEED_ROWS_BY_RQ,
    STAGE12_SEED_ROWS,
    STAGE14_SEED_ROWS,
    seed_partition,
    validate_statistical_seed_registry,
)


ROOT = Path(__file__).resolve().parents[1]


class StatisticalSeedOwnershipTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.seeds = pd.read_parquet(
            ROOT / "reference" / "statistical_seed_registry.parquet"
        )
        rq3 = cls.seeds[cls.seeds["rq"].eq("RQ3")]
        cls.stability_domain = rq3[
            ["policy_id", "budget"]
        ].drop_duplicates().rename(columns={"policy_id": "policy"})

    def test_global_and_consumer_domains_are_exact(self) -> None:
        audit = validate_statistical_seed_registry(self.seeds)
        self.assertEqual(
            audit["rows_by_rq"],
            EXPECTED_SEED_ROWS_BY_RQ,
        )
        self.assertEqual(
            len(seed_partition(self.seeds, {"RQ1", "RQ2"})),
            STAGE12_SEED_ROWS,
        )
        self.assertEqual(
            len(seed_partition(self.seeds, {"RQ3"})),
            STAGE14_SEED_ROWS,
        )

    def test_stage14_accepts_exact_rq3_domain(self) -> None:
        lookup = _rq3_seed_lookup(
            self.stability_domain,
            self.seeds,
        )
        self.assertEqual(len(lookup), STAGE14_SEED_ROWS)

    def test_stage14_rejects_missing_rq3_seed(self) -> None:
        truncated = self.seeds.drop(
            self.seeds[self.seeds["rq"].eq("RQ3")].index[0]
        )
        with self.assertRaisesRegex(
            ConfigError,
            "missing_count=1",
        ):
            _rq3_seed_lookup(self.stability_domain, truncated)

    def test_stage14_rejects_extra_rq3_seed(self) -> None:
        extra = self.seeds[
            self.seeds["rq"].eq("RQ3")
        ].iloc[[0]].copy()
        extra["policy_id"] = "UNREGISTERED"
        altered = pd.concat([self.seeds, extra], ignore_index=True)
        with self.assertRaisesRegex(
            ConfigError,
            "extra_count=1",
        ):
            _rq3_seed_lookup(self.stability_domain, altered)

    def test_global_audit_rejects_cross_rq_count_drift(self) -> None:
        altered = self.seeds.copy()
        rq3_index = altered[altered["rq"].eq("RQ3")].index[0]
        altered.loc[rq3_index, "rq"] = "RQ2"
        with self.assertRaisesRegex(
            ConfigError,
            "rows_by_rq",
        ):
            validate_statistical_seed_registry(altered)


if __name__ == "__main__":
    unittest.main()
