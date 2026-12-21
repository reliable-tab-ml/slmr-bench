from __future__ import annotations

import unittest
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from slmr_bench.config import ConfigError
from slmr_bench.paper_results import (
    _attach_result_ids,
    _submitted_rq1_family_projection,
)


class Stage14SubmittedProjectionTests(unittest.TestCase):
    def test_submitted_rq1_projection_excludes_only_absent_family_domain(
        self,
    ) -> None:
        archive = (
            Path(__file__).resolve().parents[1]
            / "reference"
            / "reference_results.zip"
        )
        with ZipFile(archive) as bundle:
            reference = pd.read_csv(
                BytesIO(bundle.read("03_rq1_distortion_results.csv"))
            )
        semantic = [
            "aggregation_level",
            "task_role",
            "population",
            "analysis_tier",
            "policy_id",
            "budget",
            "metric_id",
            "endpoint",
        ]
        family = reference[reference["aggregation_level"].eq("family")]
        complete_family = family.groupby("family_id").size().idxmax()
        registered_domain = family.loc[
            family["family_id"].eq(complete_family), semantic
        ]
        audit_parts = []
        for family_id, rows in family.groupby("family_id", sort=False):
            present = rows[semantic]
            absent = registered_domain.merge(
                present, how="left", on=semantic, indicator=True
            )
            absent = absent.loc[absent["_merge"].eq("left_only"), semantic]
            if not absent.empty:
                audit_parts.append(absent.assign(family_id=family_id))
        self.assertTrue(audit_parts)
        audit_rows = pd.concat(audit_parts, ignore_index=True).assign(
            family_effect=None,
            structurally_evaluable=False,
            status="not_evaluable",
        )
        self.assertTrue(
            _submitted_rq1_family_projection(audit_rows).empty
        )

    def test_rq1_excludes_only_strict_not_evaluable_audit_rows(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "family_id": "M01",
                    "family_effect": None,
                    "structurally_evaluable": False,
                    "status": "not_evaluable",
                },
                {
                    "family_id": "M02",
                    "family_effect": -0.125,
                    "structurally_evaluable": True,
                    "status": "complete",
                },
            ]
        )
        projected = _submitted_rq1_family_projection(frame)
        self.assertEqual(projected["family_id"].tolist(), ["M02"])
        self.assertEqual(projected["family_effect"].tolist(), [-0.125])

    def test_rq1_rejects_unprovenanced_null_effect(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "family_id": "M01",
                    "family_effect": None,
                    "structurally_evaluable": True,
                    "status": "complete",
                }
            ]
        )
        with self.assertRaises(ConfigError):
            _submitted_rq1_family_projection(frame)

    def test_semantic_coverage_error_reports_extra_key_values(self) -> None:
        reference = pd.DataFrame(
            [{"result_id": "R1", "family_id": "M01", "endpoint": "a"}]
        )
        candidate = pd.DataFrame(
            [
                {"family_id": "M01", "endpoint": "a"},
                {"family_id": "M01", "endpoint": "b"},
            ]
        )
        with self.assertRaisesRegex(ConfigError, "first_extra=.*endpoint.*b"):
            _attach_result_ids(
                candidate,
                reference,
                ["family_id", "endpoint"],
            )


if __name__ == "__main__":
    unittest.main()
