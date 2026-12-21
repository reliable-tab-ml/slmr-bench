"""The supplementary option framework, its request rules and the inputs of the
preprocessing that the option and the main computation share.

The option must never change the main run folder; requests that cannot be
honoured are refused before anything is written.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slmr_bench import cli, options, pipeline, stage02, stage03  # noqa: E402
from slmr_bench import submitted_value_checks as checks  # noqa: E402
from slmr_bench.edition import EDITION  # noqa: E402
from slmr_bench.registries import load_dataset_registry  # noqa: E402
from slmr_bench.track import resolve_validation_track_root  # noqa: E402

VARIABLE = checks.ENVIRONMENT_VARIABLE
PROTOCOL = ROOT / "protocol"


def _env(value: str | None):
    if value is None:
        cleared = {
            key: item for key, item in os.environ.items() if key != VARIABLE
        }
        return mock.patch.dict(os.environ, cleared, clear=True)
    return mock.patch.dict(os.environ, {VARIABLE: value})


class NameTests(unittest.TestCase):
    def test_items_are_the_registered_set(self) -> None:
        self.assertEqual(len(options.SUPPLEMENTARY_ITEMS), 7)
        self.assertEqual(
            set(options.SUPPLEMENTARY_ITEMS), set(options.ITEM_RUNNERS)
        )

    def test_item_value_parsing(self) -> None:
        parse = options.parse_supplementary_items
        self.assertIsNone(parse(None))
        self.assertIsNone(parse(False))
        self.assertEqual(parse(True), options.SUPPLEMENTARY_ITEMS)
        self.assertEqual(parse("all"), options.SUPPLEMENTARY_ITEMS)
        self.assertEqual(parse(""), options.SUPPLEMENTARY_ITEMS)
        # A list keeps the registered order, whatever order was typed.
        self.assertEqual(
            parse("dedup, calibration"),
            ("calibration", "dedup"),
        )
        with self.assertRaises(options.SupplementaryRequestError):
            parse("exact_auprc")
        with self.assertRaises(options.SupplementaryRequestError):
            parse(",")

    def test_default_folders(self) -> None:
        self.assertEqual(
            resolve_validation_track_root(ROOT, "full").name, "official-full"
        )
        with tempfile.TemporaryDirectory() as directory:
            run_root = Path(directory) / "container" / "run"
            self.assertEqual(
                options.supplementary_root(run_root),
                run_root.resolve().parent / "run-supplementary",
            )


class RequestRuleTests(unittest.TestCase):
    def test_plain_request_is_accepted_on_every_track(self) -> None:
        with _env(None):
            for track in ("quick", "representative-raw", "semi-full", "full"):
                self.assertIsNone(options.validate_request(track))

    def test_the_option_needs_a_scientific_track(self) -> None:
        with _env(None):
            for track in ("quick", "representative-raw"):
                for arguments in (
                    {"supplementary": ("calibration",)},
                    {"supplementary_only": True, "run_root": "x"},
                ):
                    with self.assertRaises(options.SupplementaryRequestError):
                        options.validate_request(track, **arguments)

    def test_supplementary_only_rules(self) -> None:
        items = ("calibration",)
        with _env(None):
            with self.assertRaises(options.SupplementaryRequestError):
                options.validate_request(
                    "full", supplementary=items, supplementary_only=True
                )
            with self.assertRaises(options.SupplementaryRequestError):
                options.validate_request(
                    "full", supplementary=items, supplementary_only=True,
                    run_root="x", dry_run=True,
                )
            with self.assertRaises(options.SupplementaryRequestError):
                options.validate_request(
                    "full", supplementary=items, supplementary_only=True,
                    run_root="x", resume_from_stage=9,
                )
            with self.assertRaises(options.SupplementaryRequestError):
                options.validate_request(
                    "full", supplementary=items, dry_run=True
                )
            self.assertIsNone(
                options.validate_request(
                    "full", supplementary=items, supplementary_only=True,
                    run_root="x",
                )
            )
            # Without --supplementary every item is computed.
            self.assertIsNone(
                options.validate_request(
                    "full", supplementary_only=True, run_root="x"
                )
            )

    def test_command_line_refuses_without_writing(self) -> None:
        for arguments, flag in (
            (["--track", "quick", "--supplementary"], "--supplementary"),
            (["--track", "full", "--supplementary-only"], "--run-root"),
            (
                ["--track", "full", "--supplementary", "--dry-run"],
                "--dry-run",
            ),
        ):
            with tempfile.TemporaryDirectory() as directory, _env(None):
                run_root = Path(directory) / "run"
                stderr = io.StringIO()
                if "--run-root" != flag:
                    arguments = [*arguments, "--run-root", str(run_root)]
                with contextlib.redirect_stderr(stderr):
                    code = cli.main(["validate-track", *arguments])
                self.assertEqual(code, 2, arguments)
                self.assertIn(flag, stderr.getvalue())
                self.assertFalse(run_root.exists())


class PipelineReportTests(unittest.TestCase):
    def _dry_report(self, value: str | None) -> dict:
        with tempfile.TemporaryDirectory() as directory, _env(value):
            root = Path(directory) / "full"
            with mock.patch.object(
                pipeline,
                "run_stage00",
                return_value={"status": "PASS", "counts": {}, "outputs": {}},
            ), contextlib.redirect_stderr(io.StringIO()):
                report = pipeline.run_pipeline(
                    ROOT, "full", run_root=root, dry_run=True
                )
            # With the preflight replaced, the pipeline itself writes only
            # its reports and no record below setup/.
            self.assertEqual(
                sorted(path.name for path in root.iterdir()),
                [
                    "resource_report.json",
                    "resource_samples.jsonl",
                    "verification_report.json",
                ],
            )
            return report

    def test_default_pipeline_report_enforces_the_checks(self) -> None:
        report = self._dry_report(None)
        self.assertEqual(report["submitted_value_checks_mode"], "enforce")
        self.assertEqual(report["edition"], EDITION)

    def test_record_mode_is_taken_from_the_environment(self) -> None:
        self.assertEqual(
            self._dry_report("record")["submitted_value_checks_mode"], "record"
        )
        self.assertEqual(
            self._dry_report("enforce")["submitted_value_checks_mode"],
            "enforce",
        )


class PreprocessingTests(unittest.TestCase):
    def test_model_inputs_are_the_registered_ones(self) -> None:
        registry = {spec.task_id: spec for spec in load_dataset_registry(PROTOCOL)}
        secom = pd.DataFrame(
            columns=["row_id", "partition", registry["M01-T1"].target, "Time", "parsed Time", "sensor_000"]
        )
        self.assertEqual(
            stage03._feature_columns(secom, registry["M01-T1"]),
            ["parsed Time", "sensor_000"],
        )
        aps = pd.DataFrame(
            columns=["row_id", "partition", registry["M02-T1"].target, "aa_000", "official_partition"]
        )
        self.assertEqual(
            stage03._feature_columns(aps, registry["M02-T1"]),
            ["aa_000", "official_partition"],
        )

    def test_chronological_split_orders_the_timestamp_text(self) -> None:
        spec = next(
            spec for spec in load_dataset_registry(PROTOCOL) if spec.task_id == "M08-T1"
        )
        # Ten rows in time order; the two latest carry quotation marks, so
        # read as text they sort before every other row.
        stamps = [f"2022-05-01 10:0{minute}:00" for minute in range(8)]
        stamps += ['"2022-05-01 10:08:00"', '"2022-05-01 10:09:00"']
        frame = pd.DataFrame(
            {
                "row_id": [f"M08-T1::row_{index:07d}" for index in range(10)],
                "Timestamp": stamps,
            }
        )
        fractions = {"train": 0.6, "validation": 0.2, "evaluation": 0.2}
        by_text = stage02._chronological_indices(frame, spec, fractions)
        self.assertEqual(by_text["train"].tolist(), [0, 1, 2, 3, 8, 9])
        self.assertEqual(by_text["validation"].tolist(), [4, 5])
        self.assertEqual(by_text["evaluation"].tolist(), [6, 7])
        self.assertEqual(list(frame.columns), ["row_id", "Timestamp"])


class DatasetCardSourceTests(unittest.TestCase):
    def test_every_task_has_a_source_locator(self) -> None:
        locators = stage02.dataset_source_locators(PROTOCOL)
        self.assertEqual(len(locators), 22)
        for task_id, (repository, source_id) in locators.items():
            self.assertNotIn("missing", repository, task_id)
            self.assertNotIn("nan", (repository.lower(), source_id.lower()), task_id)
        self.assertEqual(locators["M01-T1"], ("UCI", "179"))
        self.assertEqual(locators["M02-T1"], ("UCI", "421"))

    def test_cards_name_the_source_and_keep_registered_values(self) -> None:
        index = stage02.dataset_index_frame(PROTOCOL, None)
        with tempfile.TemporaryDirectory() as directory:
            cards = stage02.write_dataset_cards(
                index, directory, stage02.dataset_source_locators(PROTOCOL)
            )
            text = {path.name.split("_", 1)[0]: path.read_text(encoding="utf-8") for path in cards}
        self.assertEqual(len(text), 22)
        for task_id, card in text.items():
            self.assertNotIn("`nan` / `nan`", card, task_id)
        self.assertIn("- Source repository/id: `UCI` / `179`", text["M01-T1"])
        self.assertIn("- Source repository/id: `UCI` / `421`", text["M02-T1"])
        self.assertIn("- Source repository/id: `OpenML` / ", text["M04-T1"])

    def test_shipped_cards_carry_the_same_source_line(self) -> None:
        locators = stage02.dataset_source_locators(PROTOCOL)
        cards = sorted((ROOT / "dataset_cards").glob("*.md"))
        self.assertEqual(len(cards), 22)
        for card in cards:
            task_id = card.name.split("_", 1)[0]
            repository, source_id = locators[task_id]
            self.assertIn(
                f"- Source repository/id: `{repository}` / `{source_id}`",
                card.read_text(encoding="utf-8"),
                task_id,
            )


def _write_main_report(root: Path, **overrides) -> None:
    plan = list(pipeline.STAGE_PLANS["full"])
    report = {
        "profile": "full",
        "dry_run": False,
        "status": "PASS",
        "edition": EDITION,
        "submitted_value_checks_mode": "enforce",
        "stage_plan": plan,
        "stages": [{"name": name, "status": "PASS"} for name in plan],
    }
    report.update(overrides)
    root.mkdir(parents=True, exist_ok=True)
    (root / "verification_report.json").write_text(
        json.dumps(report), encoding="utf-8"
    )
    data = root / "setup" / "run" / "manifests"
    data.mkdir(parents=True, exist_ok=True)
    (data / "table.parquet").write_bytes(b"main output")


def _passing_item(context: options.OptionContext) -> dict:
    (context.item_root / "result.txt").write_text(context.item, encoding="utf-8")
    return {"rows": 3, "tables": {"result": {"path": "result.txt", "rows": 3}}}


def _item_writing_into_main(context: options.OptionContext) -> dict:
    (context.main_root / "setup" / "run" / "manifests" / "extra.txt").write_text(
        "x", encoding="utf-8"
    )
    return {"rows": 0}


def _failing_item(context: options.OptionContext) -> dict:
    raise RuntimeError("planted item failure")


class _Runners:
    """Replace the item functions of the option for one test."""

    def __init__(self, mapping):
        self.mapping = mapping

    def __enter__(self):
        self.patch = mock.patch.object(
            options, "_resolve_runner",
            lambda item: self.mapping.get(item, _passing_item),
        )
        self.patch.start()
        self.stderr = contextlib.redirect_stderr(io.StringIO())
        self.stderr.__enter__()
        return self

    def __exit__(self, *exc):
        self.stderr.__exit__(*exc)
        self.patch.stop()


class MainComputationStateTests(unittest.TestCase):
    def test_complete_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "full"
            _write_main_report(root)
            state = options.main_computation_state(root, "full")
            self.assertTrue(state["complete"])

    def test_missing_dry_or_partial_run_is_not_complete(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "full"
            root.mkdir()
            self.assertFalse(options.main_computation_state(root, "full")["complete"])
            _write_main_report(root, dry_run=True)
            self.assertFalse(options.main_computation_state(root, "full")["complete"])
            plan = list(pipeline.STAGE_PLANS["full"])
            _write_main_report(
                root,
                status="FAIL",
                stages=[{"name": name, "status": "PASS"} for name in plan[:8]],
            )
            self.assertFalse(options.main_computation_state(root, "full")["complete"])
            _write_main_report(root)
            self.assertFalse(
                options.main_computation_state(root, "semi-full")["complete"]
            )
            self.assertFalse(options.main_computation_state(root, "quick")["complete"])

    def test_final_comparison_differences_block_only_in_enforce_mode(self) -> None:
        plan = list(pipeline.STAGE_PLANS["full"])
        stages = [{"name": name, "status": "PASS"} for name in plan]
        stages[-1]["status"] = "FAIL"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "full"
            _write_main_report(root, status="FAIL", stages=stages)
            self.assertFalse(options.main_computation_state(root, "full")["complete"])
            _write_main_report(
                root, status="FAIL", stages=stages,
                submitted_value_checks_mode="record",
            )
            state = options.main_computation_state(root, "full")
            self.assertTrue(state["complete"])
            self.assertTrue(state["final_comparison_recorded_differences"])
            # A computing stage that did not pass is never tolerated.
            stages[5]["status"] = "FAIL"
            _write_main_report(
                root, status="FAIL", stages=stages,
                submitted_value_checks_mode="record",
            )
            self.assertFalse(options.main_computation_state(root, "full")["complete"])


class SupplementaryRunTests(unittest.TestCase):
    def test_results_go_beside_the_run_root_and_main_is_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            track_root = Path(directory) / "container" / "run"
            main = track_root / "full"
            _write_main_report(main)
            inventory = options.fingerprint_main_outputs(main)
            with _Runners({}):
                result = options.run_supplementary(
                    ROOT, "full", track_root,
                    items=("calibration", "dedup"),
                )
            self.assertEqual(result["status"], "PASS")
            self.assertEqual(
                options.fingerprint_main_outputs(main)["aggregate_sha256"],
                inventory["aggregate_sha256"],
            )
            supplementary = track_root.parent / "run-supplementary"
            self.assertEqual(
                sorted(path.name for path in supplementary.iterdir() if path.is_dir()),
                ["calibration", "dedup"],
            )
            report = json.loads(
                (supplementary / "option_report.json").read_text(encoding="utf-8")
            )
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["option"], "supplementary")
            self.assertTrue(report["main_outputs"]["unchanged"])
            summary = json.loads(
                (supplementary / "dedup" / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(summary["status"], "PASS")
            self.assertEqual(summary["item"], "dedup")
            self.assertEqual(summary["rows"], 3)

    def test_an_item_that_writes_into_the_main_folder_fails_the_option(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            track_root = Path(directory) / "run"
            _write_main_report(track_root / "full")
            with _Runners({"calibration": _item_writing_into_main}):
                result = options.run_supplementary(
                    ROOT, "full", track_root, items=("calibration",)
                )
            self.assertEqual(result["status"], "FAIL")
            report = result["report"]
            self.assertFalse(report["main_outputs"]["unchanged"])
            self.assertEqual(
                report["main_outputs"]["changes"],
                [{"path": "setup/run/manifests/extra.txt", "change": "added"}],
            )

    def test_a_failing_item_is_recorded_and_the_others_still_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            track_root = Path(directory) / "run"
            _write_main_report(track_root / "full")
            with _Runners({"calibration": _failing_item}):
                result = options.run_supplementary(
                    ROOT, "full", track_root,
                    items=("calibration", "fairness"),
                )
            self.assertEqual(result["status"], "FAIL")
            self.assertIn("item_failed:calibration", result["blockers"])
            items = result["report"]["items"]
            self.assertEqual(items["calibration"]["status"], "FAIL")
            self.assertIn("planted item failure", items["calibration"]["error"])
            self.assertEqual(items["fairness"]["status"], "PASS")

    def test_the_option_does_not_start_on_an_incomplete_main_computation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            track_root = Path(directory) / "run"
            _write_main_report(track_root / "full", dry_run=True)
            with _Runners({}):
                result = options.run_supplementary(
                    ROOT, "full", track_root, items=("calibration",)
                )
            self.assertEqual(result["status"], "FAIL")
            self.assertIsNone(result["report"])
            self.assertFalse((Path(directory) / "run-supplementary").exists())

    def test_supplementary_only_on_a_finished_folder(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            track_root = Path(directory) / "run"
            main = track_root / "full"
            _write_main_report(main)
            with self.assertRaises(options.SupplementaryRequestError):
                options.run_supplementary_only(
                    ROOT, "semi-full", track_root, items=("calibration",)
                )
            with _Runners({}):
                result = options.run_supplementary_only(
                    ROOT, "full", track_root, items=("calibration",)
                )
            self.assertEqual(result["status"], "PASS")
            self.assertEqual(result["execution_kind"], "supplementary_only")
            self.assertEqual(
                result["supplementary"]["report"]["items_requested"],
                ["calibration"],
            )
            self.assertTrue(
                (track_root / "supplementary_only_report.json").is_file()
            )
            self.assertFalse((track_root / "track_report.json").exists())
            # Without an item list every item is computed.
            with _Runners({}):
                result = options.run_supplementary_only(ROOT, "full", track_root)
            self.assertEqual(
                result["supplementary"]["report"]["items_requested"],
                list(options.SUPPLEMENTARY_ITEMS),
            )

    def test_a_later_call_keeps_earlier_item_summaries_in_the_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            track_root = Path(directory) / "run"
            _write_main_report(track_root / "full")
            with _Runners({}):
                options.run_supplementary(
                    ROOT, "full", track_root, items=("calibration",)
                )
                result = options.run_supplementary(
                    ROOT, "full", track_root, items=("fairness",)
                )
            report = result["report"]
            self.assertEqual(report["items_requested"], ["fairness"])
            self.assertEqual(sorted(report["items"]), ["calibration", "fairness"])


if __name__ == "__main__":
    unittest.main()
