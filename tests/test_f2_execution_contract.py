from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT / "configs" / "f2_execution_contract.json"
sys.path.insert(0, str(ROOT / "src"))

from slmr_bench.model_runtime import load_f2_execution_contract


class F2ExecutionContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.payload = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))

    def test_contract_has_no_cell_specific_settings(self) -> None:
        self.assertNotIn("cells", self.payload)
        self.assertNotIn("frozen_cell_count", self.payload)
        self.assertEqual(self.payload["apply_scope"], "all_cells")

    def test_declared_order_is_global(self) -> None:
        self.assertEqual(
            self.payload["normalization_order"],
            ["none", "power"],
        )
        self.assertEqual(
            self.payload["order_basis"],
            "declared_model_ensemble_order",
        )

    def test_large_prediction_batch_is_explicit(self) -> None:
        self.assertEqual(self.payload["prediction_batch_size"], 32768)

    def test_hash_derived_order_is_rejected(self) -> None:
        guard = self.payload["determinism_guard"]
        self.assertTrue(guard["preserve_declared_sequence"])
        self.assertTrue(guard["reject_hash_derived_order"])

    def test_runtime_loader_returns_one_policy(self) -> None:
        contract = load_f2_execution_contract(CONTRACT_PATH)
        self.assertEqual(contract.prediction_batch_size, 32768)
        self.assertEqual(contract.normalization_order, ("none", "power"))
        self.assertEqual(contract.apply_scope, "all_cells")

    def test_runtime_loader_rejects_cell_map(self) -> None:
        invalid = dict(self.payload)
        invalid["cells"] = [
            {
                "cell_id": "example",
                "normalization_order": ["power", "none"],
            }
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            path.write_text(json.dumps(invalid), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cell-specific"):
                load_f2_execution_contract(path)


if __name__ == "__main__":
    unittest.main()
