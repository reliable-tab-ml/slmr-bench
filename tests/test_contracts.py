from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slmr_bench.catalog import load_dataset_catalog
from slmr_bench.model_runtime import load_f2_execution_contract
from slmr_bench.reference import verify_reference_archive
from slmr_bench.release import scan_release
from slmr_bench.resources import load_resources


class PublicContractTests(unittest.TestCase):
    def test_benchmark_registry_has_22_tasks(self) -> None:
        payload = json.loads((ROOT / "configs" / "benchmark.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["task_count"], 22)
        self.assertEqual(len(payload["tasks"]), 22)
        self.assertEqual(len({task["task_id"] for task in payload["tasks"]}), 22)

    def test_acquisition_profile_is_implemented(self) -> None:
        catalog = load_dataset_catalog(ROOT / "configs" / "acquisition.json")
        self.assertEqual(set(catalog), {"A02-T1", "M03-T1", "M01-T1"})

    def test_f2_uses_one_global_order(self) -> None:
        contract = load_f2_execution_contract(ROOT / "configs" / "f2_execution_contract.json")
        self.assertEqual(contract.normalization_order, ("none", "power"))
        self.assertEqual(contract.apply_scope, "all_cells")

    def test_reference_archive(self) -> None:
        result = verify_reference_archive(ROOT / "reference" / "reference_results.zip")
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(len(result["tables"]), 6)

    def test_release_boundary(self) -> None:
        self.assertEqual(scan_release(ROOT)["status"], "PASS")

    def test_release_boundary_ignores_runtime_environment(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "README.md").write_text("public release\n", encoding="utf-8")
            environment = root / ".venv" / "lib"
            environment.mkdir(parents=True)
            (environment / "dependency.md").write_text(
                "mas" + "ter artifact_" + "workbench /home/" + "ubuntu\n",
                encoding="utf-8",
            )
            result = scan_release(root)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["files_checked"], 1)

    def test_release_boundary_still_checks_public_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "README.md").write_text(
                "artifact_" + "workbench\n",
                encoding="utf-8",
            )
            result = scan_release(root)
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["files_checked"], 1)
        self.assertEqual(len(result["findings"]), 1)

    def test_release_boundary_allows_only_the_run_identifier_of_the_paper(self) -> None:
        family = "SLMR-RUN-" + "AUTH"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "allowed.md").write_text(
                f"seed string: {family}-01|task|split|P2|0.1|0\n{family}-01\n'{family}-01'\n",
                encoding="utf-8",
            )
            result = scan_release(root)
            self.assertEqual(result["status"], "PASS")
            for position, text in enumerate(
                (family, f"{family}-02", f"{family}-011", f"{family}-01a", f"{family}-01-x", f"{family}-1")
            ):
                (root / f"forbidden_{position}.md").write_text(text + "\n", encoding="utf-8")
            result = scan_release(root)
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(
            sorted(finding["file"] for finding in result["findings"]),
            [f"forbidden_{position}.md" for position in range(6)],
        )

    def test_seed_identifier_of_new_masks_is_the_allowed_one(self) -> None:
        from slmr_bench import release, seeds

        self.assertEqual(seeds.DERIVED_SEED_RUN_ID, release.PAPER_SEED_RUN_ID)

    def test_resource_defaults(self) -> None:
        config = load_resources(ROOT / "configs" / "resources.json")
        self.assertGreater(config.cpu_workers, 0)
        self.assertNotEqual(config.classical_n_jobs, 0)
        self.assertGreater(config.prediction_batch_size, 0)
        self.assertEqual(config.prediction_scheduler, "canonical")


if __name__ == "__main__":
    unittest.main()
