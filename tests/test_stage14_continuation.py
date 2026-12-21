from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import slmr_bench.cli as cli_module
from slmr_bench.continuation import (
    CONTINUATION_VERSION,
    FULL_STAGE_NAMES,
    SCIENTIFIC_CONTRACT_ROOTS,
    SUPPORTED_RESUME_STAGES,
    UPSTREAM_MANIFEST_FILES,
    UPSTREAM_VERIFICATION_FILES,
    ContinuationIntegrityError,
    _path_hash_pairs,
    _validate_parent_pipeline_report,
    _verify_release_manifest,
    _verify_scientific_contract_unchanged,
    load_continuation_parent_track,
    prepare_full_continuation,
    preserve_continuation_parent_evidence,
)
from slmr_bench.hashing import sha256_file
from slmr_bench.pipeline import run_pipeline
from slmr_bench.stage08 import (
    STATUS_ABSTAIN,
    STATUS_COMPLETE,
    STATUS_NOT_EVALUABLE,
    _registered_calibration_state,
    _validation_prediction_path,
    _preservation_checks,
)


class Stage11PreservationTests(unittest.TestCase):
    def test_validation_prediction_path_contract_is_available_to_end_to_end(self) -> None:
        path = _validation_prediction_path(
            Path("root"), "M01-T1", "M01-T1::split_00", "F1"
        )
        self.assertEqual(
            path.as_posix(),
            "root/setup/run/derived/stage06/validation_predictions/"
            "M01-T1/M01-T1__split_00/F1.parquet",
        )

    def test_submitted_calibration_registration_boundary_is_preserved(self) -> None:
        self.assertEqual(
            _registered_calibration_state("raw"),
            (STATUS_COMPLETE, None),
        )
        expected_reason = "validation_prediction_scores_not_materialized_by_stage03"
        for method in ("platt", "isotonic"):
            self.assertEqual(
                _registered_calibration_state(method),
                (STATUS_NOT_EVALUABLE, expected_reason),
            )

    def test_optional_null_states_are_preserved(self) -> None:
        calibration = pd.DataFrame(
            {
                "status": [STATUS_COMPLETE, STATUS_NOT_EVALUABLE],
                "not_evaluable_preserved": [False, True],
            }
        )
        end_to_end = pd.DataFrame(
            [
                {
                    "dataset_id": "M01-T1",
                    "status": STATUS_COMPLETE,
                    "abstained": False,
                    "conditional_scope": False,
                    "W2_utility": 0.3,
                    "utility_change": -0.2,
                    "oracle_action_regret": 0.1,
                    "harmful_action": True,
                },
                {
                    "dataset_id": "M02-T1",
                    "status": STATUS_ABSTAIN,
                    "abstained": True,
                    "conditional_scope": False,
                    "W2_utility": np.nan,
                    "utility_change": np.nan,
                    "oracle_action_regret": np.nan,
                    "harmful_action": np.nan,
                },
                {
                    "dataset_id": "M06-T1",
                    "status": STATUS_NOT_EVALUABLE,
                    "abstained": False,
                    "conditional_scope": True,
                    "W2_utility": np.nan,
                    "utility_change": np.nan,
                    "oracle_action_regret": np.nan,
                    "harmful_action": np.nan,
                },
            ]
        )
        checks = _preservation_checks(
            calibration,
            end_to_end,
            invalid_to_zero_replacements=0,
        )
        self.assertTrue(all(checks.values()), checks)


class Stage9ContinuationContractTests(unittest.TestCase):
    @staticmethod
    def _write_manifest(root: Path) -> None:
        lines: list[str] = []
        for path in sorted(item for item in root.rglob("*") if item.is_file()):
            if path.name == "MANIFEST.sha256":
                continue
            relative = str(path.relative_to(root)).replace("\\", "/")
            lines.append(f"{sha256_file(path)}  {relative}")
        (root / "MANIFEST.sha256").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )

    @classmethod
    def _write_minimal_package(cls, root: Path, version: str) -> Path:
        root.mkdir(parents=True)
        (root / "pyproject.toml").write_text(
            f'[project]\nname = "slmr-bench"\nversion = "{version}"\n',
            encoding="utf-8",
        )
        for directory in SCIENTIFIC_CONTRACT_ROOTS:
            path = root / directory / "identity.txt"
            path.parent.mkdir(parents=True)
            path.write_text("unchanged scientific contract\n", encoding="utf-8")
        cls._write_manifest(root)
        return root

    @staticmethod
    def _parent_pipeline_report(package_root: Path) -> dict[str, object]:
        stages = [
            {
                "stage_index": index,
                "name": name,
                "status": "PASS",
                "blockers": [],
            }
            for index, name in enumerate(FULL_STAGE_NAMES[:8], start=1)
        ]
        stages.append(
            {
                "stage_index": 9,
                "name": FULL_STAGE_NAMES[8],
                "status": "FAIL",
                "blockers": ["paper_rule_correction_required"],
            }
        )
        return {
            "profile": "full",
            "dry_run": False,
            "package_root": str(package_root),
            "stages": stages,
        }

    @staticmethod
    def _track_report() -> dict[str, object]:
        return {
            "track": "full",
            "status": "FAIL",
            "steps": [{"name": "full", "status": "FAIL"}],
        }

    @classmethod
    def _write_execution_fixture(
        cls,
        base: Path,
        parent_package: Path,
    ) -> tuple[Path, Path]:
        track_root = base / "official-full"
        execution = track_root / "full"
        verification_root = execution / "setup" / "run" / "verification"
        manifest_root = execution / "setup" / "run" / "manifests"
        declared_root = execution / "setup" / "run" / "derived" / "fixture"
        verification_root.mkdir(parents=True)
        manifest_root.mkdir(parents=True)
        declared_root.mkdir(parents=True)

        for name in UPSTREAM_VERIFICATION_FILES:
            (verification_root / name).write_text(
                json.dumps({"status": "PASS", "blockers": []}),
                encoding="utf-8",
            )
        for index, name in enumerate(UPSTREAM_MANIFEST_FILES, start=1):
            artifact = declared_root / f"artifact-{index:02d}.bin"
            artifact.write_bytes(f"submitted-{index}".encode("utf-8"))
            relative = str(artifact.relative_to(execution)).replace("\\", "/")
            pd.DataFrame(
                {"path": [relative], "sha256": [sha256_file(artifact)]}
            ).to_parquet(manifest_root / name, index=False)

        (verification_root / "stage06_corrections.json").write_text(
            json.dumps({"status": "PASS", "blockers": []}), encoding="utf-8"
        )
        pd.DataFrame({"superseded": [True]}).to_parquet(
            manifest_root / "stage06_correction_manifest.parquet", index=False
        )
        (execution / "verification_report.json").write_text(
            json.dumps(cls._parent_pipeline_report(parent_package)),
            encoding="utf-8",
        )
        (track_root / "track_report.json").write_text(
            json.dumps(cls._track_report()), encoding="utf-8"
        )
        return execution, declared_root

    def test_continuation_contract_is_stage9_only(self) -> None:
        self.assertEqual(CONTINUATION_VERSION, "1.7.0")
        self.assertEqual(SUPPORTED_RESUME_STAGES, (9,))

    def test_parent_validation_reuses_exact_first_eight_stages(self) -> None:
        report = self._parent_pipeline_report(Path("parent"))
        reused = _validate_parent_pipeline_report(report, 9)
        self.assertEqual(len(reused), 8)
        self.assertEqual(tuple(item["name"] for item in reused), FULL_STAGE_NAMES[:8])

    def test_parent_validation_rejects_changed_stage_or_status(self) -> None:
        report = self._parent_pipeline_report(Path("parent"))
        report["stages"][3]["name"] = "different"
        with self.assertRaises(ContinuationIntegrityError):
            _validate_parent_pipeline_report(report, 9)
        report = self._parent_pipeline_report(Path("parent"))
        report["stages"][7]["status"] = "FAIL"
        with self.assertRaises(ContinuationIntegrityError):
            _validate_parent_pipeline_report(report, 9)

    def test_manifest_path_hash_pair_discovery(self) -> None:
        frame = pd.DataFrame(
            {
                "path": ["a.parquet"],
                "sha256": ["a" * 64],
                "other_path": ["b.parquet"],
                "other_sha256": ["b" * 64],
            }
        )
        self.assertEqual(
            _path_hash_pairs(frame),
            [("a.parquet", "a" * 64), ("b.parquet", "b" * 64)],
        )

    def test_release_manifest_is_strict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = root / "payload.txt"
            payload.write_text("submitted\n", encoding="utf-8")
            digest = hashlib.sha256(payload.read_bytes()).hexdigest()
            (root / "MANIFEST.sha256").write_text(
                f"{digest}  payload.txt\n", encoding="utf-8"
            )
            self.assertEqual(_verify_release_manifest(root)["files_verified"], 1)
            payload.write_text("changed\n", encoding="utf-8")
            with self.assertRaises(ContinuationIntegrityError):
                _verify_release_manifest(root)

    def test_scientific_contract_change_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            parent = self._write_minimal_package(base / "parent", "1.4.7")
            current = self._write_minimal_package(
                base / "current", CONTINUATION_VERSION
            )
            self.assertGreater(
                _verify_scientific_contract_unchanged(parent, current)["files"],
                0,
            )
            (current / "protocol" / "identity.txt").write_text(
                "changed\n", encoding="utf-8"
            )
            with self.assertRaises(ContinuationIntegrityError):
                _verify_scientific_contract_unchanged(parent, current)

    def test_pipeline_rejects_other_resume_stage_and_non_full_mode(self) -> None:
        with self.assertRaisesRegex(ValueError, "Stage 9"):
            run_pipeline(Path("."), "full", resume_from_stage=14)
        with self.assertRaisesRegex(ValueError, "Stage 9"):
            run_pipeline(Path("."), "semi-full", resume_from_stage=9)
        with self.assertRaisesRegex(ValueError, "requires a Stage 9"):
            run_pipeline(
                Path("."),
                "full",
                continuation_parent_package_root=Path("parent"),
            )

    def test_cli_accepts_and_records_parent_package_relocation(self) -> None:
        with patch.object(
            cli_module, "_run_validate_track_command", return_value=0
        ) as runner:
            result = cli_module.main(
                [
                    "validate-track",
                    "--track",
                    "full",
                    "--run-root",
                    "run-root",
                    "--resume-from-stage",
                    "9",
                    "--continuation-parent-package-root",
                    "parent-package",
                ]
            )
        self.assertEqual(result, 0)
        args = runner.call_args.args[1]
        self.assertEqual(
            args.continuation_parent_package_root,
            Path("parent-package"),
        )
        rendered = cli_module._validate_track_command(args)
        self.assertIn(
            "--continuation-parent-package-root parent-package", rendered
        )

    def test_preserved_parent_reports_are_reusable_after_live_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            parent = self._write_minimal_package(base / "parent", "1.4.7")
            execution, _ = self._write_execution_fixture(base, parent)
            preserved = preserve_continuation_parent_evidence(execution, 9)
            self.assertEqual(preserved["status"], "PASS")
            (execution / "verification_report.json").write_text(
                json.dumps({"profile": "full", "stages": []}),
                encoding="utf-8",
            )
            self.assertEqual(
                load_continuation_parent_track(execution, 9),
                self._track_report(),
            )

    def test_prepare_accepts_exact_stage1_to_8_parent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            parent = self._write_minimal_package(base / "parent", "1.4.7")
            current = self._write_minimal_package(
                base / "current", CONTINUATION_VERSION
            )
            execution, _ = self._write_execution_fixture(base, parent)
            result = prepare_full_continuation(execution, current, 9)
            self.assertEqual(len(result["upstream_stages"]), 8)
            self.assertEqual(
                result["provenance"]["rerun_scientific_stages"],
                list(range(9, 15)),
            )
            self.assertTrue(
                result["provenance"]["checks"][
                    "reused_declared_files_match_hashes"
                ]
            )

    def test_prepare_accepts_strictly_verified_relocated_parent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            parent = self._write_minimal_package(base / "parent", "1.4.7")
            current = self._write_minimal_package(
                base / "current", CONTINUATION_VERSION
            )
            execution, _ = self._write_execution_fixture(base, parent)
            report_path = execution / "verification_report.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            reported_root = "/unavailable/linux/slmr-bench-1.4.7"
            report["package_root"] = reported_root
            report_path.write_text(json.dumps(report), encoding="utf-8")

            result = prepare_full_continuation(
                execution,
                current,
                9,
                parent_package_root=parent,
            )
            provenance = result["provenance"]
            self.assertEqual(
                provenance["reported_parent_package_root"], reported_root
            )
            self.assertEqual(
                provenance["resolved_parent_package_root"],
                str(parent.resolve()),
            )
            self.assertTrue(
                provenance["parent_package_root_override_supplied"]
            )
            self.assertTrue(provenance["parent_package_relocated"])
            self.assertEqual(
                provenance["parent_package_manifest"]["sha256"],
                sha256_file(parent / "MANIFEST.sha256"),
            )
            self.assertTrue(
                provenance["checks"][
                    "resolved_parent_package_manifest_pass"
                ]
            )

    def test_prepare_rejects_missing_recorded_parent_without_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            parent = self._write_minimal_package(base / "parent", "1.4.7")
            current = self._write_minimal_package(
                base / "current", CONTINUATION_VERSION
            )
            execution, _ = self._write_execution_fixture(base, parent)
            report_path = execution / "verification_report.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["package_root"] = "/unavailable/linux/package"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(
                ContinuationIntegrityError, "package metadata is missing"
            ):
                prepare_full_continuation(execution, current, 9)

    def test_prepare_rejects_tampered_relocated_parent_package(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            parent = self._write_minimal_package(base / "parent", "1.4.7")
            current = self._write_minimal_package(
                base / "current", CONTINUATION_VERSION
            )
            execution, _ = self._write_execution_fixture(base, parent)
            report_path = execution / "verification_report.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["package_root"] = "/unavailable/linux/package"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            (parent / "protocol" / "identity.txt").write_text(
                "tampered\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(
                ContinuationIntegrityError, "package manifest mismatch"
            ):
                prepare_full_continuation(
                    execution,
                    current,
                    9,
                    parent_package_root=parent,
                )

    def test_prepare_rejects_changed_contract_after_relocation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            parent = self._write_minimal_package(base / "parent", "1.4.7")
            current = self._write_minimal_package(
                base / "current", CONTINUATION_VERSION
            )
            execution, _ = self._write_execution_fixture(base, parent)
            report_path = execution / "verification_report.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["package_root"] = "/unavailable/linux/package"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            (current / "protocol" / "identity.txt").write_text(
                "changed contract\n", encoding="utf-8"
            )
            self._write_manifest(current)
            with self.assertRaisesRegex(
                ContinuationIntegrityError, "scientific contract changed"
            ):
                prepare_full_continuation(
                    execution,
                    current,
                    9,
                    parent_package_root=parent,
                )

    def test_prepare_rejects_tampered_declared_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            parent = self._write_minimal_package(base / "parent", "1.4.7")
            current = self._write_minimal_package(
                base / "current", CONTINUATION_VERSION
            )
            execution, declared_root = self._write_execution_fixture(base, parent)
            (declared_root / "artifact-01.bin").write_bytes(b"tampered")
            with self.assertRaisesRegex(
                ContinuationIntegrityError, "declared file hash mismatch"
            ):
                prepare_full_continuation(execution, current, 9)


if __name__ == "__main__":
    unittest.main()
