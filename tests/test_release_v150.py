from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import slmr_bench
from slmr_bench.pipeline import STAGE_DISPLAY_NAMES, STAGE_PLANS
from slmr_bench.stage_layout import (
    derived_stage_relative,
    derived_stage_root,
    resolve_derived_reference,
)


ROOT = Path(__file__).resolve().parents[1]


class PublicV150ReleaseTests(unittest.TestCase):
    def test_release_version_is_final(self) -> None:
        self.assertEqual(slmr_bench.__version__, "1.7.0")
        status = json.loads((ROOT / "RELEASE_STATUS.json").read_text(encoding="utf-8"))
        self.assertEqual(status["package_version"], "1.7.0")
        self.assertEqual(status["package_status"], "public_release")

    def test_new_derived_directories_follow_pipeline_numbers(self) -> None:
        expected = {2: 5, 3: 6, 4: 7, 5: 8, 6: 9, 7: 10, 8: 11, 9: 12, 10: 13}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for implementation, pipeline in expected.items():
                self.assertEqual(
                    derived_stage_root(root, implementation),
                    root / "setup" / "run" / "derived" / f"stage{pipeline:02d}",
                )
                self.assertEqual(
                    derived_stage_relative(implementation).as_posix(),
                    f"setup/run/derived/stage{pipeline:02d}",
                )

    def test_legacy_derived_directories_remain_readable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            legacy = root / "setup" / "run" / "derived" / "stage03"
            target = legacy / "predictions" / "cell.parquet"
            target.parent.mkdir(parents=True)
            target.write_bytes(b"test")
            self.assertEqual(derived_stage_root(root, 3), legacy)
            self.assertEqual(
                resolve_derived_reference(
                    root,
                    "setup/run/derived/stage06/predictions/cell.parquet",
                ),
                target,
            )

    def test_stage_11_public_name_is_sensitivity_analysis(self) -> None:
        self.assertEqual(STAGE_PLANS["full"][10], "sensitivity_analysis")
        self.assertEqual(STAGE_DISPLAY_NAMES["sensitivity_analysis"], "Sensitivity analyses")

    def test_release_guide_has_no_monitoring_tool_or_candidate_history(self) -> None:
        guide = (ROOT / "docs" / "REPRODUCTION_GUIDE.md").read_text(encoding="utf-8")
        self.assertNotIn("nvitop", guide.lower())
        self.assertNotIn("validation-candidate", guide.lower())
        self.assertNotIn("v1.4.17", guide)


if __name__ == "__main__":
    unittest.main()
