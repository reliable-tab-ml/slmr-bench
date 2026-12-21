from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from slmr_bench import __version__
from slmr_bench.registries import MetricSpec, load_dataset_registry
from slmr_bench.seeds import mask_seed, model_seed
from slmr_bench.stage00 import run_stage00
from slmr_bench.stage03 import _feature_columns
from slmr_bench.stage05 import (
    _best_validation_threshold,
    _model_ranking_decision_rows,
    _threshold_decision_rows,
)
from slmr_bench.stage09 import _decision_endpoint_id
from slmr_bench.paper_results import (
    PAPER_RESULT_ROWS,
    _compare_table,
    _correction_method_identity,
)


ROOT = Path(__file__).resolve().parents[1]


class PublicV110ContractTests(unittest.TestCase):
    def test_version_is_current(self) -> None:
        self.assertEqual(__version__, "1.7.0")

    def test_all_source_payloads_are_exactly_declared(self) -> None:
        data = json.loads(
            (ROOT / "configs" / "source_contracts.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(len(data["datasets"]), 22)
        files = [
            item
            for task in data["datasets"]
            for item in task["files"]
        ]
        self.assertEqual(len(files), 24)
        self.assertTrue(
            all(
                item["filename"]
                and int(item["size_bytes"]) > 0
                and len(item["sha256"]) == 64
                for item in files
            )
        )

    def test_seed_registry_covers_registered_cells(self) -> None:
        path = ROOT / "reference" / "frozen_seed_registry.parquet"
        frame = pd.read_parquet(path)
        self.assertEqual(
            int((frame["seed_type"] == "model").sum()),
            1_593,
        )
        self.assertEqual(
            int((frame["seed_type"] == "mask").sum()),
            283_200,
        )
        self.assertEqual(
            model_seed("M01-T1", "M01-T1::split_00", "C1"),
            1_696_274_206,
        )
        self.assertIsInstance(
            mask_seed(
                "M01-T1",
                "M01-T1::split_00",
                "P1",
                0.01,
                0,
                "C1",
            ),
            int,
        )

    def test_submitted_feature_contract_is_preserved(self) -> None:
        specs = {
            spec.task_id: spec
            for spec in load_dataset_registry(ROOT / "protocol")
        }
        common = {
            "row_id": ["r0"],
            "partition": ["train"],
            "target": [0],
            "x": [1.0],
        }
        m01 = pd.DataFrame({**common, "Time": [1], "__order_key__": [1]})
        m02 = pd.DataFrame({**common, "official_partition": ["train"]})
        m01_features = _feature_columns(m01, specs["M01-T1"])
        m02_features = _feature_columns(m02, specs["M02-T1"])
        self.assertNotIn("Time", m01_features)
        self.assertIn("__order_key__", m01_features)
        self.assertIn("official_partition", m02_features)

    def test_representative_m01_contract_excludes_both_time_keys(self) -> None:
        acquisition = json.loads(
            (ROOT / "configs" / "acquisition.json").read_text(
                encoding="utf-8"
            )
        )
        m01 = next(
            item
            for item in acquisition["datasets"]
            if item["task_id"] == "M01-T1"
        )
        self.assertEqual(
            set(m01["excluded_columns"]),
            {"Time", "parsed Time"},
        )
        self.assertEqual(m01["expected"]["features"], 590)

    def test_deployment_threshold_uses_validation_scores(self) -> None:
        result = _best_validation_threshold(
            np.array([0, 0, 1, 1], dtype=np.int8),
            np.array([0.05, 0.20, 0.60, 0.90], dtype=np.float64),
        )
        self.assertIsNone(result["undefined_reason"])
        self.assertGreater(result["threshold_grid_size"], 100)
        self.assertGreaterEqual(result["deployment_threshold"], 0.0)
        self.assertLessEqual(result["deployment_threshold"], 1.0)

    def test_threshold_regret_covers_submitted_cost_ratios(self) -> None:
        y_true = np.array([0, 0, 1, 1], dtype=np.int8)
        y_score = np.array([0.05, 0.20, 0.60, 0.90], dtype=np.float64)
        threshold_info = _best_validation_threshold(y_true, y_score)
        rows = _threshold_decision_rows(
            {},
            "C1",
            y_true,
            y_score,
            np.ones(len(y_true), dtype=bool),
            y_score,
            float(threshold_info["deployment_threshold"]),
            threshold_info,
        )
        self.assertEqual(
            {int(row["cost_ratio"]) for row in rows},
            {1, 5, 10, 20},
        )
        self.assertTrue(
            all(float(row["classification_threshold_regret"]) == 0.0 for row in rows)
        )

    def test_model_ranking_preserves_all_invalid_as_not_evaluable(self) -> None:
        models = ["C1", "C2"]
        values = {
            model: {"auprc": {"value": None}}
            for model in models
        }
        rows = _model_ranking_decision_rows(
            {},
            models,
            values,
            values,
            "auprc",
            {
                "auprc": MetricSpec(
                    "auprc", "ranking", "higher", (0.0, 1.0),
                    "no positive class",
                )
            },
            "primary",
        )
        self.assertEqual(len(rows), 1)
        self.assertIsNone(rows[0]["reference_top_model_id"])
        self.assertIsNone(rows[0]["observed_top_model_id"])
        self.assertIsNone(rows[0]["model_selection_regret"])
        self.assertEqual(rows[0]["undefined_reason"], "no_valid_model_ranking")

    def test_rq2_decision_endpoints_match_submitted_contract(self) -> None:
        self.assertEqual(
            _decision_endpoint_id("model_ranking", "primary", "auprc"),
            "model_selection_regret_auprc_primary",
        )
        self.assertEqual(
            _decision_endpoint_id(
                "classification_threshold",
                "primary",
                "cost_utility_10",
                10,
            ),
            "selective_label_classification_threshold_regret",
        )
        for ratio in (1, 5, 20):
            self.assertEqual(
                _decision_endpoint_id(
                    "classification_threshold",
                    "sensitivity",
                    "cost_utility_10",
                    ratio,
                ),
                (
                    "selective_label_classification_threshold_regret_"
                    f"cost_ratio_{ratio}_sensitivity"
                ),
            )

    def test_public_correction_identifier_is_consistent(self) -> None:
        protocol = yaml.safe_load(
            (ROOT / "protocol" / "configs" / "corrections.yaml").read_text(
                encoding="utf-8"
            )
        )
        ids = {str(item["id"]) for item in protocol["methods"]}
        self.assertIn("score_bin_expected_value", ids)
        input_to_public, input_to_rng_order = (
            _correction_method_identity(ROOT)
        )
        self.assertEqual(
            input_to_public["multiple_imputation_k5"],
            "score_bin_expected_value",
        )
        self.assertEqual(
            input_to_public["score_bin_expected_value"],
            "score_bin_expected_value",
        )
        self.assertEqual(
            input_to_rng_order["score_bin_expected_value"],
            "multiple_imputation_k5",
        )
        with zipfile.ZipFile(
            ROOT / "reference" / "reference_results.zip"
        ) as archive:
            rq2 = pd.read_csv(
                archive.open("04_rq2_decision_results.csv")
            )
            rq4 = pd.read_csv(
                archive.open("06_rq4_results.csv")
            )
            end_to_end = pd.read_csv(
                archive.open("08_end_to_end_results.csv")
            )
        self.assertIn(
            "score_bin_expected_value",
            set(rq4["correction_method_id"].dropna()),
        )
        self.assertIn(
            "fixed_threshold_optimization_gap_diagnostic",
            set(rq2["endpoint"]),
        )
        self.assertEqual(
            set(
                end_to_end["W1_W2_assignment_id"].dropna()
            ),
            {
                "M02-T1::M02-T1::split_00::W1W2_registered_v1"
            },
        )

    def test_statistical_seed_registry_covers_paper_projection(self) -> None:
        frame = pd.read_parquet(
            ROOT / "reference" / "statistical_seed_registry.parquet"
        )
        self.assertEqual(len(frame), 4_320)
        self.assertEqual(
            frame.groupby("rq", observed=True).size().to_dict(),
            {"RQ1": 2_240, "RQ2": 1_840, "RQ3": 240},
        )
        self.assertEqual(
            int(
                frame["endpoint_id"]
                .eq("fixed_threshold_optimization_gap_diagnostic")
                .sum()
            ),
            160,
        )
        fixed = frame[
            frame["endpoint_id"].eq(
                "fixed_threshold_optimization_gap_diagnostic"
            )
        ]
        self.assertEqual(
            set(fixed["task_role_group"]),
            {"primary"},
        )
        self.assertFalse(
            frame.duplicated(
                [
                    "rq",
                    "population_id",
                    "endpoint_id",
                    "policy_id",
                    "budget",
                    "metric_id",
                    "task_role_group",
                ]
            ).any()
        )

    def test_rq2_result_semantic_registry_is_complete_and_value_free(
        self,
    ) -> None:
        frame = pd.read_parquet(
            ROOT / "reference" / "result_semantic_registry.parquet"
        )
        self.assertEqual(len(frame), 5_920)
        self.assertEqual(
            list(frame.columns),
            [
                "result_id",
                "rq",
                "aggregation_level",
                "task_role_group",
            ],
        )
        self.assertFalse(frame["result_id"].duplicated().any())
        self.assertEqual(set(frame["rq"]), {"RQ2"})
        self.assertEqual(
            set(frame["task_role_group"]),
            {"primary", "sensitivity"},
        )

    def test_reference_inventory_matches_submitted_row_counts(self) -> None:
        with zipfile.ZipFile(
            ROOT / "reference" / "reference_results.zip"
        ) as archive:
            for name, expected_rows in PAPER_RESULT_ROWS.items():
                with archive.open(name) as handle:
                    frame = pd.read_csv(handle)
                self.assertEqual(len(frame), expected_rows)

    def test_result_comparison_enforces_numeric_and_exact_fields(self) -> None:
        reference = pd.DataFrame(
            {
                "result_id": ["R-1"],
                "effect": [0.25],
                "support_status": ["supported"],
            }
        )
        report, rows = _compare_table(
            "test.csv",
            reference.copy(),
            reference,
            absolute_tolerance=1e-10,
            relative_tolerance=1e-8,
        )
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(rows, [])
        changed = reference.copy()
        changed.loc[0, "effect"] = 0.251
        changed.loc[0, "support_status"] = "negative"
        report, rows = _compare_table(
            "test.csv",
            changed,
            reference,
            absolute_tolerance=1e-10,
            relative_tolerance=1e-8,
        )
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(
            {row["mismatch_type"] for row in rows},
            {"numeric", "exact"},
        )

    def test_submitted_paper_asset_contract_is_complete(self) -> None:
        contract = json.loads(
            (
                ROOT / "reference" / "paper_asset_contract.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(len(contract["tables"]), 19)
        self.assertEqual(len(contract["figures"]), 5)
        # The identity of the paper is stored in one place only.
        self.assertNotIn("submitted_pdf_sha256", contract)
        manifest = json.loads(
            (
                ROOT / "reference" / "paper_contract" / "manifest.json"
            ).read_text(encoding="utf-8")
        )
        self.assertRegex(manifest["paper"]["sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(manifest["paper"]["pages"], 12)

    def test_execution_matrix_profiles(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_root = Path(directory)
            full = run_stage00(
                run_root / "full",
                protocol_root=ROOT / "protocol",
                profile="full",
            )
            semi = run_stage00(
                run_root / "semi",
                protocol_root=ROOT / "protocol",
                profile="semi-full",
            )
        self.assertEqual(full["execution_matrix"]["rows"], 1_593)
        self.assertEqual(semi["execution_matrix"]["rows"], 198)
        self.assertEqual(full["status"], "PASS")
        self.assertEqual(semi["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
