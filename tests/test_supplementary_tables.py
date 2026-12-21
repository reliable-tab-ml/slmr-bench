"""Supplementary items calibration, fairness and dedup.

Unit tests use small synthetic arrays. The item tests run on a small synthetic
main run folder (one task-split, four stored models) that is built with the
mask functions of the main computation, so the stored masks, seeds and file
layout are the real ones.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slmr_bench import options, seeds, stage04, stage05, stage08  # noqa: E402
from slmr_bench import supplementary_tables as st  # noqa: E402
from slmr_bench.hashing import stable_uint32  # noqa: E402
from slmr_bench.io import atomic_write_parquet  # noqa: E402
from slmr_bench.registries import (  # noqa: E402
    load_dataset_registry,
    load_metric_registry,
)
from slmr_bench.stage03 import PREDICTION_COLUMNS  # noqa: E402
from slmr_bench.stage_layout import derived_stage_root  # noqa: E402

PROTOCOL = ROOT / "protocol"
TASK = "A01-T1"
SPLIT = "A01-T1::split_00"
SPLIT_DIR = "A01-T1__split_00"
STORED_MODELS = ("C1", "C4", "C5", "F1")
REGISTERED_BUDGETS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
METRIC_IDS = ("auprc", "recall", "brier", "cost_utility_10")


def _metric_specs() -> dict:
    registry = {spec.metric_id: spec for spec in load_metric_registry(PROTOCOL)}
    return {metric_id: registry[metric_id] for metric_id in METRIC_IDS}


def _quiet():
    return contextlib.redirect_stderr(io.StringIO())


# ---------------------------------------------------------------- synthetic main run
def _partition_frame(rng: np.random.Generator, partition: str, rows: int, start: int) -> pd.DataFrame:
    age = rng.integers(25, 85, rows).astype(float)
    shape = rng.integers(1, 5, rows).astype(float)
    margin = rng.integers(1, 6, rows).astype(float)
    density = rng.integers(1, 5, rows).astype(float)
    logit = 0.05 * (age - 55.0) + 0.6 * (shape - 2.5) + 0.4 * (margin - 3.0)
    severity = (rng.random(rows) < 1.0 / (1.0 + np.exp(-logit))).astype(int)
    frame = pd.DataFrame(
        {
            "row_id": [f"{TASK}::row_{start + index:06d}" for index in range(rows)],
            "BI-RADS": rng.integers(1, 6, rows).astype(float),
            "Age": age,
            "Shape": shape,
            "Margin": margin,
            "Density": density,
            "severity": severity,
            "partition": partition,
        }
    )
    # Planted cases: exact duplicates (same inputs, same label), the copy with
    # the smaller row id placed later, and equal inputs with the other label.
    inputs = ["Age", "Shape", "Margin", "Density", "severity"]
    for target, source in ((5, 40), (6, 41), (7, 42), (60, 3)):
        frame.loc[target, inputs] = frame.loc[source, inputs].to_numpy()
    frame.loc[8, inputs[:-1]] = frame.loc[43, inputs[:-1]].to_numpy()
    frame.loc[8, "severity"] = 1 - int(frame.loc[43, "severity"])
    frame.loc[[20, 21], "Age"] = np.nan
    frame.loc[21, inputs[1:]] = frame.loc[20, inputs[1:]].to_numpy()
    return frame


def build_main_run(root: Path) -> dict:
    """Write a one-split main run and return what the tests compare with."""

    rng = np.random.default_rng(20261206)
    spec = next(s for s in load_dataset_registry(PROTOCOL) if s.task_id == TASK)
    manifests = root / "setup" / "run" / "manifests"
    partition_root = root / "setup" / "run" / "derived" / "stage05" / "partitions" / TASK / SPLIT_DIR
    frames: dict[str, pd.DataFrame] = {}
    partition_rows = []
    start = 0
    for partition, rows in (("train", 300), ("validation", 200), ("evaluation", 400)):
        frame = _partition_frame(rng, partition, rows, start)
        start += rows
        frames[partition] = frame
        path = partition_root / f"{partition}.parquet"
        atomic_write_parquet(path, frame)
        partition_rows.append(
            {
                "run_id": "TEST",
                "family_id": spec.family_id,
                "task_id": TASK,
                "split_id": SPLIT,
                "split_index": 0,
                "partition": partition,
                "path": path.relative_to(root).as_posix(),
                "row_count": rows,
                "sha256": st.sha256_file(path),
            }
        )
    atomic_write_parquet(
        manifests / "stage02_partition_manifest.parquet", pd.DataFrame(partition_rows)
    )

    prediction_root = root / "setup" / "run" / "derived" / "stage06"
    scores: dict[str, dict[str, np.ndarray]] = {}
    cells = []
    for order, model_id in enumerate(STORED_MODELS):
        scores[model_id] = {}
        for partition, folder in (
            ("evaluation", "predictions"),
            ("validation", "validation_predictions"),
        ):
            frame = frames[partition]
            logit = (
                0.05 * (frame["Age"].fillna(55.0) - 55.0)
                + 0.6 * (frame["Shape"] - 2.5)
                + rng.normal(0.0, 0.8 + 0.2 * order, len(frame))
            )
            score = np.round(1.0 / (1.0 + np.exp(-logit.to_numpy())), 3)
            scores[model_id][partition] = score
            atomic_write_parquet(
                prediction_root / folder / TASK / SPLIT_DIR / f"{model_id}.parquet",
                pd.DataFrame(
                    {
                        "run_id": "TEST",
                        "cell_id": f"cell-{model_id}",
                        "task_id": TASK,
                        "split_id": SPLIT,
                        "split_index": 0,
                        "model_id": model_id,
                        "row_id": frame["row_id"],
                        "y_score": score,
                        "y_pred": (score >= 0.5).astype(int),
                    }
                )[list(PREDICTION_COLUMNS)],
            )
        cells.append(
            {
                "run_id": "TEST",
                "cell_id": f"cell-{model_id}",
                "family_id": spec.family_id,
                "task_id": TASK,
                "split_id": SPLIT,
                "split_index": 0,
                "model_id": model_id,
                "planned_device_lane": "cuda:0" if model_id.startswith("F") else "cpu",
                "terminal_status": "complete",
            }
        )
    atomic_write_parquet(manifests / "stage03_model_run_index.parquet", pd.DataFrame(cells))

    # Masks by the mask stage itself: registered seeds, real bundle layout.
    policies = st.load_yaml(PROTOCOL / "configs" / "policies.yaml")
    budgets = [float(value) for value in policies["budgets"]]
    index_records, _, _, _ = stage04._write_task_bundles(
        stage04.default_stage04_paths(root, PROTOCOL),
        spec,
        pd.DataFrame({"split_id": [SPLIT], "split_index": [0]}),
        budgets,
        [value for value in budgets if value < 1.0],
        float(policies["epsilon"]),
    )
    mask_index = pd.DataFrame(index_records)
    atomic_write_parquet(manifests / "stage04_mask_index.parquet", mask_index)

    y = {name: frames[name]["severity"].to_numpy(dtype=np.int8) for name in frames}
    thresholds = {
        model_id: float(
            stage05._best_validation_threshold(
                y["validation"], scores[model_id]["validation"]
            )["deployment_threshold"]
        )
        for model_id in STORED_MODELS
    }
    stage08_root = root / "setup" / "run" / "derived" / "stage08"
    # F1 has no stored threshold: the item must select the same one itself.
    atomic_write_parquet(
        stage08_root / "deployment_thresholds.parquet",
        pd.DataFrame(
            [
                {
                    "task_id": TASK,
                    "split_id": SPLIT,
                    "model_id": model_id,
                    "deployment_threshold": thresholds[model_id],
                }
                for model_id in STORED_MODELS
                if model_id != "F1"
            ]
        ),
    )

    # Stored metric table of the four representative metrics.
    specs = _metric_specs()
    bundle = pd.read_parquet(
        root / "setup" / "run" / "derived" / "stage07" / "mask_bundles" / f"{TASK}.parquet"
    ).set_index("mask_id")
    metric_rows = []
    primary = mask_index[mask_index["mask_scope"] == "primary"]
    for mask in primary.itertuples(index=False):
        selected = (
            np.ones(400, dtype=bool)
            if mask.is_logical_alias
            else stage05._unpack_mask(bundle.loc[mask.mask_id, "mask_bits_little"], 400)
        )
        for model_id in STORED_MODELS:
            score = scores[model_id]["evaluation"]
            reference = stage05.compute_metric_set(
                y["evaluation"], score, specs, thresholds[model_id]
            )
            observed = stage05.compute_metric_set(
                y["evaluation"][selected], score[selected], specs, thresholds[model_id]
            )
            for metric_id in METRIC_IDS:
                metric_rows.append(
                    {
                        "task_id": TASK,
                        "split_id": SPLIT,
                        "split_index": 0,
                        "mask_id": mask.mask_id,
                        "mask_scope": "primary",
                        "policy_id": mask.policy_id,
                        "budget": float(mask.budget),
                        "mask_repeat": int(mask.mask_repeat),
                        "model_id": model_id,
                        "metric_id": metric_id,
                        "reference_metric_value": reference[metric_id]["value"],
                        "observed_metric_value": observed[metric_id]["value"],
                        "reference_metric_valid": reference[metric_id]["valid"],
                        "observed_metric_valid": observed[metric_id]["valid"],
                    }
                )
    atomic_write_parquet(
        stage08_root / "metric_long" / TASK / f"{SPLIT_DIR}.parquet",
        pd.DataFrame(metric_rows),
    )
    return {"frames": frames, "scores": scores, "thresholds": thresholds, "y": y}


def _context(main_root: Path, item_root: Path, item: str, **overrides) -> options.OptionContext:
    values = dict(
        package_root=ROOT,
        protocol_root=PROTOCOL,
        track="full",
        option="supplementary",
        item=item,
        main_root=main_root,
        item_root=item_root,
    )
    values.update(overrides)
    return options.OptionContext(**values)


_SHARED: dict = {}


def setUpModule() -> None:
    directory = tempfile.TemporaryDirectory()
    main_root = Path(directory.name) / "run" / "full"
    _SHARED.update(
        directory=directory,
        base=Path(directory.name),
        main_root=main_root,
        truth=build_main_run(main_root),
        fingerprint=options.fingerprint_main_outputs(main_root),
    )


def tearDownModule() -> None:
    _SHARED.pop("directory").cleanup()
    _SHARED.clear()


class _MainRunCase(unittest.TestCase):
    """Tests that read the one synthetic main run folder of this module."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.base = _SHARED["base"]
        cls.main_root = _SHARED["main_root"]
        cls.truth = _SHARED["truth"]
        cls.fingerprint = _SHARED["fingerprint"]

    def copy_of_main_run(self, name: str) -> Path:
        target = self.base / name / "full"
        shutil.copytree(self.main_root, target)
        return target

    def item_root(self, name: str) -> Path:
        path = self.base / "items" / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def assert_main_run_untouched(self) -> None:
        after = options.fingerprint_main_outputs(self.main_root)
        self.assertEqual(
            after["aggregate_sha256"], self.fingerprint["aggregate_sha256"]
        )


# ---------------------------------------------------------------- unit tests
class SeedRuleTests(unittest.TestCase):
    def test_item_seed_is_the_registered_rule_with_the_item_name(self) -> None:
        seed, text = st._item_mask_seed("dedup", TASK, SPLIT, "P2", 0.1, 3)
        self.assertEqual(st.SEED_PREFIX, "SLMR-RUN-" + "AUTH-01")
        self.assertEqual(text, f"{st.SEED_PREFIX}|{TASK}|{SPLIT}|P2|0.1|3|dedup")
        self.assertEqual(seed, stable_uint32(text))
        # The same string without the item name is the registered seed of the
        # stored primary mask; with it the item's mask has its own seed.
        registered = seeds.mask_seed(TASK, SPLIT, "P2", 0.1, 3, "C1")
        self.assertEqual(stable_uint32(text.rsplit("|", 1)[0]), registered)
        self.assertNotEqual(seed, registered)


class CalibrationUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(7)
        self.validation_score = rng.random(300)
        self.y_validation = (rng.random(300) < self.validation_score**2).astype(np.int8)
        self.evaluation_score = rng.random(200)

    def test_raw_is_the_stored_score(self) -> None:
        score, reason = st._calibrate(
            "raw", self.validation_score, self.y_validation, self.evaluation_score
        )
        self.assertIs(score, self.evaluation_score)
        self.assertIsNone(reason)

    def test_platt_is_a_logistic_regression_on_the_raw_score(self) -> None:
        from sklearn.linear_model import LogisticRegression

        score, reason = st._calibrate(
            "platt", self.validation_score, self.y_validation, self.evaluation_score
        )
        expected = (
            LogisticRegression(solver="lbfgs")
            .fit(self.validation_score.reshape(-1, 1), self.y_validation)
            .predict_proba(self.evaluation_score.reshape(-1, 1))[:, 1]
        )
        self.assertIsNone(reason)
        np.testing.assert_array_equal(score, expected)
        order = np.argsort(self.evaluation_score)
        self.assertTrue(np.all(np.diff(score[order]) >= 0))

    def test_isotonic_clips_outside_the_validation_range(self) -> None:
        validation = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
        labels = np.array([0, 0, 1, 0, 1, 1], dtype=np.int8)
        score, reason = st._calibrate(
            "isotonic", validation, labels, np.array([0.0, 0.2, 0.45, 0.7, 1.0])
        )
        self.assertIsNone(reason)
        self.assertEqual(score[0], score[1])
        self.assertEqual(score[3], score[4])
        self.assertTrue(np.all(np.diff(score) >= 0))
        self.assertTrue(np.all((score >= 0) & (score <= 1)))

    def test_one_class_validation_is_not_evaluable(self) -> None:
        for method in ("platt", "isotonic"):
            score, reason = st._calibrate(
                method,
                self.validation_score,
                np.zeros(300, dtype=np.int8),
                self.evaluation_score,
            )
            self.assertIsNone(score)
            self.assertEqual(reason, "one_class_validation_labels")

    def test_topk_rank_overlap_equals_the_set_formula(self) -> None:
        rng = np.random.default_rng(11)
        raw = np.round(rng.random(237), 2)
        calibrated = np.round(raw**3 + rng.normal(0, 0.05, 237), 2)
        raw_rank = np.argsort(-raw, kind="mergesort")
        rank = np.argsort(-calibrated, kind="mergesort")
        for budget, k, intersection, union, value in st._topk_rank_overlap(
            raw, calibrated, st.TOPK_RANK_BUDGETS
        ):
            expected_k = max(1, int(round(budget * 237)))
            left, right = set(raw_rank[:expected_k]), set(rank[:expected_k])
            self.assertEqual(k, expected_k)
            self.assertEqual(intersection, len(left & right))
            self.assertEqual(union, len(left | right))
            self.assertAlmostEqual(value, len(left & right) / len(left | right))
        same = st._topk_rank_overlap(raw, raw.copy(), (0.1,))[0]
        self.assertEqual(same[4], 1.0)

    def test_policy_redraw_reproduces_the_stored_mask_from_the_raw_score(self) -> None:
        rng = np.random.default_rng(3)
        score = rng.random(120)
        records = []
        for policy_id in ("P2", "P5"):
            for budget in (0.05, 0.3):
                propensity = stage04.policy_propensity(policy_id, score, budget, 0.0001)
                for repeat in range(3):
                    seed = stage04._mask_seed(TASK, SPLIT, policy_id, budget, repeat, "C1")
                    records.append(
                        {
                            "mask_id": f"{policy_id}|{budget}|{repeat}",
                            "policy_id": policy_id,
                            "budget": budget,
                            "mask_repeat": repeat,
                            "mask_seed": seed,
                            "row_count": 120,
                            "mask_bits_little": stage04._pack_mask(
                                stage04._draw_mask(propensity, seed)
                            ),
                        }
                    )
        masks = pd.DataFrame(records)
        same = st._policy_redraw(TASK, SPLIT, score, masks, 0.0001)
        self.assertEqual(len(same), 12)
        self.assertTrue((same["selection_jaccard"] == 1.0).all())
        self.assertTrue(same["seed_equals_stored_seed"].all())
        self.assertTrue((same["stored_selected_n"] == same["redrawn_selected_n"]).all())
        other = st._policy_redraw(TASK, SPLIT, score[::-1].copy(), masks, 0.0001)
        self.assertLess(other["selection_jaccard"].mean(), 1.0)
        self.assertTrue(
            (other["intersection_n"] <= other[["stored_selected_n", "redrawn_selected_n"]].min(axis=1)).all()
        )
        with self.assertRaises(st.ConfigError):
            st._policy_redraw(TASK, SPLIT, score[:100], masks, 0.0001)


class MeasurementCoreTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(5)
        self.y = (rng.random(80) < 0.4).astype(np.int8)
        self.scores = {"C1": rng.random(80), "C2": rng.random(80)}
        self.thresholds = {"C1": 0.4, "C2": 0.6}
        self.specs = _metric_specs()
        self.selection = rng.random(80) < 0.5
        self.draws = pd.DataFrame(
            {
                "mask_id": ["a", "b", "c"],
                "policy_id": ["P1", "P1", "P1"],
                "budget": [0.5, 1.0, 0.5],
                "mask_repeat": [0, 0, 1],
            }
        )

    def test_values_are_those_of_the_metric_stage(self) -> None:
        result = st._evaluate(
            self.y,
            self.scores,
            self.thresholds,
            [self.selection, None, np.zeros(80, dtype=bool)],
            self.specs,
        )
        for position, model_id in enumerate(self.scores):
            reference = stage05.compute_metric_set(
                self.y, self.scores[model_id], self.specs, self.thresholds[model_id]
            )
            observed = stage05.compute_metric_set(
                self.y[self.selection],
                self.scores[model_id][self.selection],
                self.specs,
                self.thresholds[model_id],
            )
            for index, metric_id in enumerate(METRIC_IDS):
                self.assertEqual(result.reference[position, index], reference[metric_id]["value"])
                self.assertEqual(result.observed[0, position, index], observed[metric_id]["value"])
        # Full-budget alias: observed is the reference. Empty mask: undefined.
        np.testing.assert_array_equal(result.observed[1], result.reference)
        self.assertTrue(np.isnan(result.observed[2]).all())
        self.assertEqual(set(result.observed_reason[2].ravel()), {"empty_support"})
        self.assertEqual(result.selected_n.tolist(), [int(self.selection.sum()), 80, 0])

    def test_gates_leave_values_undefined_with_the_reason(self) -> None:
        gated = st._evaluate(
            self.y, self.scores, self.thresholds, [self.selection], self.specs,
            reference_gate="subgroup_size_below_minimum",
        )
        self.assertTrue(np.isnan(gated.reference).all())
        self.assertTrue(np.isnan(gated.observed).all())
        self.assertEqual(set(gated.observed_reason.ravel()), {"subgroup_size_below_minimum"})
        observed_only = st._evaluate(
            self.y, self.scores, self.thresholds, [self.selection, self.selection], self.specs,
            observed_gate=lambda positive, negative: "too_few" if positive < 1000 else None,
        )
        self.assertTrue(np.isfinite(observed_only.reference).all())
        self.assertTrue(np.isnan(observed_only.observed).all())

    def test_long_frame_reports_distortion_and_validity(self) -> None:
        result = st._evaluate(
            self.y,
            self.scores,
            self.thresholds,
            [self.selection, None, np.zeros(80, dtype=bool)],
            self.specs,
        )
        frame = st._long_frame({"family_id": "A01", "task_id": TASK}, self.draws, result)
        self.assertEqual(len(frame), 3 * 2 * 4)
        self.assertEqual(list(frame.columns[:2]), ["family_id", "task_id"])
        valid = frame[frame["valid"]]
        np.testing.assert_array_equal(
            valid["distortion"], valid["observed_value"] - valid["reference_value"]
        )
        np.testing.assert_array_equal(
            valid["absolute_distortion"], valid["distortion"].abs()
        )
        self.assertTrue(valid["undefined_reason"].isna().all())
        empty = frame[frame["mask_id"] == "c"]
        self.assertFalse(empty["valid"].any())
        self.assertTrue(empty["distortion"].isna().all())
        self.assertEqual(set(empty["undefined_reason"]), {"empty_support"})
        self.assertTrue((frame.loc[frame["mask_id"] == "b", "distortion"] == 0).all())

    def _draw_frame(self) -> pd.DataFrame:
        rows = []

        def add(task, split, model, repeat, value, valid=True):
            rows.append(
                {
                    "family_id": "F",
                    "task_id": task,
                    "split_id": split,
                    "split_index": int(split[-1]),
                    "model_id": model,
                    "policy_id": "P2",
                    "budget": 0.1,
                    "mask_repeat": repeat,
                    "metric_id": "auprc",
                    "reference_value": 0.5,
                    "observed_value": 0.5 + value if valid else np.nan,
                    "distortion": value if valid else np.nan,
                    "absolute_distortion": abs(value) if valid else np.nan,
                    "valid": valid,
                }
            )

        # task T1, split s0: draw 0 has one valid model, draw 1 has two.
        add("T1", "s0", "C1", 0, 1.0)
        add("T1", "s0", "C2", 0, 9.0, valid=False)
        add("T1", "s0", "C1", 1, 3.0)
        add("T1", "s0", "C2", 1, 5.0)
        # task T1, split s1: nothing valid.
        add("T1", "s1", "C1", 0, 7.0, valid=False)
        add("T1", "s1", "C2", 0, 7.0, valid=False)
        # task T2, split s0: one draw.
        add("T2", "s0", "C1", 0, 4.0)
        add("T2", "s0", "C2", 0, 5.0)
        return pd.DataFrame(rows)

    def test_aggregation_order_is_model_draw_split_task_family(self) -> None:
        table = st._aggregate_frame(self._draw_frame(), [], draw_floor=2)
        split = table[table["level"] == "split"].set_index(["task_id", "split_id"])
        # (1.0 and mean(3, 5) = 4.0) -> 2.5; the pooled mean would be 3.0.
        self.assertEqual(split.loc[("T1", "s0"), "distortion"], 2.5)
        self.assertEqual(split.loc[("T1", "s0"), "evaluable_draws"], 2)
        self.assertTrue(bool(split.loc[("T1", "s0"), "meets_draw_floor"]))
        self.assertTrue(np.isnan(split.loc[("T1", "s1"), "distortion"]))
        self.assertEqual(split.loc[("T1", "s1"), "evaluable_draws"], 0)
        self.assertFalse(bool(split.loc[("T1", "s1"), "meets_draw_floor"]))
        task = table[table["level"] == "task"].set_index("task_id")
        self.assertEqual(task.loc["T1", "distortion"], 2.5)
        self.assertEqual(task.loc["T1", "evaluable_splits"], 1)
        self.assertEqual(task.loc["T1", "splits"], 2)
        self.assertEqual(task.loc["T2", "distortion"], 4.5)
        family = table[table["level"] == "family"].iloc[0]
        self.assertEqual(family["distortion"], 3.5)
        self.assertEqual(family["evaluable_tasks"], 2)
        self.assertEqual(family["observed_value"] - family["reference_value"], 3.5)
        self.assertTrue(pd.isna(family["task_id"]))

    def test_cells_keep_the_model_axis(self) -> None:
        cells = st._cells_frame(self._draw_frame(), [], draw_floor=2)
        cell = cells.set_index(["task_id", "split_id", "model_id"])
        self.assertEqual(cell.loc[("T1", "s0", "C1"), "distortion"], 2.0)
        self.assertEqual(cell.loc[("T1", "s0", "C1"), "valid_draws"], 2)
        self.assertTrue(bool(cell.loc[("T1", "s0", "C1"), "meets_draw_floor"]))
        self.assertEqual(cell.loc[("T1", "s0", "C2"), "valid_draws"], 1)
        self.assertFalse(bool(cell.loc[("T1", "s0", "C2"), "meets_draw_floor"]))
        self.assertEqual(cell.loc[("T1", "s1", "C1"), "reference_value"], 0.5)
        self.assertTrue(np.isnan(cell.loc[("T1", "s1", "C1"), "distortion"]))


class DuplicateRuleTests(unittest.TestCase):
    def _frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "row_id": ["r5", "r1", "r3", "r4", "r2", "r6", "r7", "r0"],
                "a": [1.0, 1.0, 2.0, 2.0, np.nan, np.nan, 3.0, 1.0],
                "b": ["x", "x", "y", "y", "z", "z", "w", "x"],
                "target": [1, 1, 0, 1, 0, 0, 1, 1],
                "ignored": [1, 2, 3, 4, 5, 6, 7, 8],
            }
        )

    def test_smallest_row_id_stays_and_conflicting_labels_are_kept(self) -> None:
        frame = self._frame()
        keep, counts = st._duplicate_keep_mask(frame, ["a", "b"], "target")
        # r5, r1, r0 are one set (r0 stays); r3 and r4 share inputs with other
        # labels (both stay); r2 and r6 are equal including the missing value.
        self.assertEqual(frame.loc[keep, "row_id"].tolist(), ["r3", "r4", "r2", "r7", "r0"])
        self.assertEqual(
            counts,
            {
                "input_rows": 8,
                "dedup_rows": 5,
                "removed_exact_xy_duplicates": 3,
                "conflicting_x_groups_preserved": 1,
            },
        )

    def test_chunked_hashing_gives_the_same_rows(self) -> None:
        rng = np.random.default_rng(1)
        frame = pd.DataFrame(
            {
                "row_id": [f"r{index:04d}" for index in rng.permutation(500)],
                "a": rng.integers(0, 6, 500).astype(float),
                "b": rng.choice(["u", "v", None], 500),
                "target": rng.integers(0, 2, 500),
            }
        )
        whole, whole_counts = st._duplicate_keep_mask(frame, ["a", "b"], "target")
        with mock.patch.object(st, "HASH_CHUNK_ROWS", 37):
            chunked, chunked_counts = st._duplicate_keep_mask(frame, ["a", "b"], "target")
        np.testing.assert_array_equal(whole, chunked)
        self.assertEqual(whole_counts, chunked_counts)
        ordered = frame.sort_values("row_id")
        expected = ~ordered.duplicated(subset=["a", "b", "target"], keep="first")
        self.assertEqual(
            sorted(frame.loc[whole, "row_id"]), sorted(ordered.loc[expected, "row_id"])
        )

    def test_empty_partition(self) -> None:
        keep, counts = st._duplicate_keep_mask(self._frame().iloc[:0], ["a", "b"], "target")
        self.assertEqual(len(keep), 0)
        self.assertEqual(counts["dedup_rows"], 0)

    def test_both_steps_run_and_no_environment_variable_selects_them(self) -> None:
        self.assertEqual(st.DEDUP_STEPS, (1, 2))
        self.assertFalse(hasattr(st, "DEDUP_STEPS_VARIABLE"))


class FairnessUnitTests(unittest.TestCase):
    def test_quartile_edges_come_from_train_only(self) -> None:
        train = pd.DataFrame({"Age": [10.0, 20.0, 30.0, 40.0, 50.0], "sex": [0, 1, 0, 1, 0]})
        evaluation = pd.DataFrame(
            {"Age": [5.0, 20.0, 35.0, 99.0, np.nan], "sex": [1.0, 0.0, np.nan, 1.0, 1.0]}
        )
        labels, fitted_on, edges = st._subgroup_labels(train, evaluation, "age_quartile")
        self.assertEqual(labels.tolist(), ["Q1", "Q2", "Q3", "Q4", "missing"])
        self.assertEqual(fitted_on, "train")
        self.assertEqual(json.loads(edges), [20.0, 30.0, 40.0])
        labels, fitted_on, edges = st._subgroup_labels(train, evaluation, "sex")
        self.assertEqual(labels.tolist(), ["1.0", "0.0", "missing", "1.0", "1.0"])
        self.assertEqual(fitted_on, "registered_categorical")
        self.assertIsNone(edges)

    def test_group_range_uses_the_subgroups_valid_in_the_draw(self) -> None:
        def evaluation(reference: float, observed: list[float]) -> st._Evaluation:
            return st._Evaluation(
                model_ids=["C1"],
                metric_ids=["auprc"],
                reference=np.array([[reference]]),
                reference_reason=np.array([[None]], dtype=object),
                observed=np.array(observed, dtype=float).reshape(-1, 1, 1),
                observed_reason=np.full((len(observed), 1, 1), None, dtype=object),
                selected_n=np.zeros(len(observed), dtype=np.int64),
                positive_n=np.zeros(len(observed), dtype=np.int64),
            )

        draws = pd.DataFrame(
            {"mask_id": ["a", "b", "c"], "policy_id": ["P2"] * 3, "budget": [0.1] * 3, "mask_repeat": [0, 1, 2]}
        )
        table = st._group_range_frame(
            {"task_id": TASK},
            draws,
            [
                evaluation(0.5, [0.6, 0.9, np.nan]),
                evaluation(0.7, [0.5, np.nan, np.nan]),
                evaluation(0.9, [0.8, 0.5, 0.1]),
            ],
        ).set_index("mask_id")
        # Draw a: three subgroups. reference 0.5..0.9, observed 0.5..0.8.
        self.assertAlmostEqual(table.loc["a", "reference_range"], 0.4)
        self.assertAlmostEqual(table.loc["a", "observed_range"], 0.3)
        self.assertAlmostEqual(table.loc["a", "range_distortion"], -0.1)
        self.assertAlmostEqual(table.loc["a", "distortion_range"], 0.3)
        self.assertEqual(table.loc["a", "subgroups_valid"], 3)
        # Draw b: the second subgroup drops out of both ranges.
        self.assertAlmostEqual(table.loc["b", "reference_range"], 0.4)
        self.assertAlmostEqual(table.loc["b", "observed_range"], 0.4)
        self.assertEqual(table.loc["b", "subgroups_valid"], 2)
        # Draw c: one subgroup only, no range.
        self.assertFalse(bool(table.loc["c", "valid"]))
        self.assertTrue(np.isnan(table.loc["c", "reference_range"]))
        self.assertEqual(table.loc["c", "undefined_reason"], "fewer_than_two_valid_subgroups")


# ---------------------------------------------------------------- item tests
class CalibrationItemTests(_MainRunCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.root = cls.base / "items" / "calibration"
        cls.root.mkdir(parents=True)
        with _quiet():
            cls.result = st.run_calibration(_context(cls.main_root, cls.root, "calibration"))
        cls.summary = pd.read_parquet(cls.root / "calibration_summary.parquet")

    def test_one_row_per_cell_and_method_in_the_status_row_order(self) -> None:
        self.assertEqual(self.result["status"], "PASS")
        self.assertEqual(len(self.summary), len(STORED_MODELS) * 3)
        self.assertEqual(
            list(zip(self.summary["model_id"], self.summary["calibration_method"])),
            [
                (model_id, method)
                for model_id in sorted(STORED_MODELS)
                for method in stage08.CALIBRATION_METHODS
            ],
        )
        self.assertTrue((self.summary["status"] == "complete").all())
        # The synthetic main run has no stage 11 output: nothing to compare with.
        self.assertTrue(self.summary["status_row_raw_values_equal"].isna().all())
        self.assertIn(
            "comparison with the calibration status rows",
            [entry["part"] for entry in self.result["not_available"]],
        )
        self.assert_main_run_untouched()

    def test_raw_values_are_compared_with_the_stored_status_rows(self) -> None:
        main_root = self.copy_of_main_run("calibration-with-status-rows")
        raw = self.summary[self.summary["calibration_method"] == "raw"]
        status = raw[["task_id", "split_id", "model_id", "calibration_method", "ece10", "brier"]].copy()
        # The stored Brier score of one cell differs from the computed one.
        changed = status["model_id"] == STORED_MODELS[1]
        status.loc[changed, "brier"] = status.loc[changed, "brier"] + 0.25
        others = pd.concat([status.assign(calibration_method=m, ece10=None, brier=None) for m in ("platt", "isotonic")])
        target = stage08.default_stage08_paths(main_root, PROTOCOL).calibration_path
        atomic_write_parquet(target, pd.concat([status, others], ignore_index=True))
        root = self.item_root("calibration-with-status-rows")
        with _quiet():
            result = st.run_calibration(_context(main_root, root, "calibration"))
        summary = pd.read_parquet(root / "calibration_summary.parquet")
        flags = summary.groupby("model_id")["status_row_raw_values_equal"].agg(["min", "max"])
        for model_id in STORED_MODELS:
            expected = model_id != STORED_MODELS[1]
            self.assertEqual(bool(flags.loc[model_id, "min"]), expected)
            self.assertEqual(bool(flags.loc[model_id, "max"]), expected)
        self.assertNotIn(
            "comparison with the calibration status rows",
            [entry["part"] for entry in result["not_available"]],
        )
        self.assertTrue(any(f"{TASK} (1 cells)" in note for note in result["notes"]))
        # The values of the item itself do not depend on the stored rows.
        pd.testing.assert_frame_equal(
            summary.drop(columns=["status_row_raw_values_equal"]),
            self.summary.drop(columns=["status_row_raw_values_equal"]),
        )

    def test_raw_values_are_those_of_the_status_rows(self) -> None:
        raw = self.summary[self.summary["calibration_method"] == "raw"].set_index("model_id")
        for model_id in STORED_MODELS:
            score = self.truth["scores"][model_id]["evaluation"]
            y = self.truth["y"]["evaluation"]
            self.assertEqual(raw.loc[model_id, "ece10"], stage05._ece10(y, score))
            self.assertEqual(raw.loc[model_id, "brier"], stage08._brier(y, score))
        self.assertTrue((raw["selection_jaccard_policy_redraw"] == 1.0).all())
        self.assertTrue((raw["selection_jaccard_topk_rank"] == 1.0).all())
        self.assertIn("reproduced the stored mask in 560 of 560", self.result["notes"][0])
        self.assertTrue(self.result["notes"][1].endswith(": 0"))

    def test_two_overlap_definitions_are_separate_columns(self) -> None:
        self.assertNotIn("selection_jaccard", self.summary.columns)
        self.assertFalse(any("agreement" in column for column in self.summary.columns))
        self.assertFalse("agreement" in json.dumps(self.result["definition"]))
        for name in ("selection_jaccard_policy_redraw", "selection_jaccard_topk_rank"):
            self.assertIn(name, self.result["definition"])
        calibrated = self.summary[self.summary["calibration_method"] != "raw"]
        # The redraw value belongs to the task-split: equal on every model row.
        self.assertTrue(
            (calibrated.groupby("calibration_method")["selection_jaccard_policy_redraw"].nunique() == 1).all()
        )
        self.assertTrue(calibrated["selection_jaccard_policy_redraw"].between(0, 1).all())
        self.assertTrue((calibrated["selection_jaccard_policy_redraw_draws"] > 0).all())
        self.assertTrue((calibrated["selection_jaccard_policy_redraw"] < 1).all())

    def test_detail_tables(self) -> None:
        draws = pd.read_parquet(self.root / "calibration_policy_redraw_draws.parquet")
        self.assertEqual(len(draws), 3 * 4 * 7 * 20)
        self.assertEqual(sorted(draws["policy_id"].unique()), ["P2", "P3", "P4", "P5"])
        self.assertNotIn(1.0, set(draws["budget"]))
        cells = pd.read_parquet(self.root / "calibration_policy_redraw_cells.parquet")
        self.assertEqual(len(cells), 3 * 4 * 7)
        for method in ("platt", "isotonic"):
            expected = cells.loc[cells["calibration_method"] == method, "selection_jaccard"].mean()
            value = self.summary.loc[
                self.summary["calibration_method"] == method, "selection_jaccard_policy_redraw"
            ].iloc[0]
            self.assertAlmostEqual(value, expected, places=12)
        topk = pd.read_parquet(self.root / "calibration_topk_rank.parquet")
        self.assertEqual(len(topk), len(STORED_MODELS) * 3 * 4)
        self.assertEqual(sorted(topk["budget"].unique()), [0.05, 0.1, 0.2, 0.5])
        aggregate = pd.read_parquet(self.root / "calibration_aggregate.parquet")
        self.assertEqual(set(aggregate["level"]), {"task", "family"})
        self.assertEqual(self.result["rows"], sum(t["rows"] for t in self.result["tables"].values()))
        for table in self.result["tables"].values():
            self.assertEqual(st.sha256_file(self.root / table["path"]), table["sha256"])

    def test_output_is_deterministic(self) -> None:
        other = self.item_root("calibration-again")
        with _quiet():
            again = st.run_calibration(_context(self.main_root, other, "calibration"))
        self.assertEqual(
            {name: table["sha256"] for name, table in again["tables"].items()},
            {name: table["sha256"] for name, table in self.result["tables"].items()},
        )


class FairnessItemTests(_MainRunCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.root = cls.base / "items" / "fairness"
        cls.root.mkdir(parents=True)
        with _quiet():
            cls.result = st.run_fairness(_context(cls.main_root, cls.root, "fairness"))
        cls.summary = pd.read_parquet(cls.root / "fairness_summary.parquet")
        cls.draws = pd.read_parquet(cls.root / "fairness_draws.parquet")

    def _expected_groups(self) -> pd.Series:
        frames = self.truth["frames"]
        edges = stage08._quartile_edges(frames["train"]["Age"])
        return stage08._assign_quartile(frames["evaluation"]["Age"], edges).astype(str)

    def test_one_row_per_registered_subgroup_and_budget(self) -> None:
        labels = self._expected_groups()
        self.assertEqual(self.result["status"], "PASS")
        self.assertEqual(self.result["scope"]["budgets"], REGISTERED_BUDGETS)
        self.assertEqual(self.result["scope"]["policies"], ["P1", "P2", "P3", "P4", "P5"])
        self.assertEqual(len(self.summary), labels.nunique() * len(REGISTERED_BUDGETS))
        for budget in REGISTERED_BUDGETS:
            one = self.summary[self.summary["budget"] == budget]
            self.assertEqual(one["subgroup_value"].tolist(), sorted(labels.unique()))
            self.assertEqual(int(one["evaluation_subgroup_n"].sum()), 400)
        self.assertIn("missing", set(self.summary["subgroup_value"]))
        self.assertNotIn("budgets", self.summary.columns)
        y = self.truth["y"]["evaluation"]
        for row in self.summary.itertuples(index=False):
            rows = (labels == row.subgroup_value).to_numpy()
            self.assertEqual(row.evaluation_subgroup_n, int(rows.sum()))
            self.assertEqual(row.reference_positive_n, int(y[rows].sum()))
            passes = rows.sum() >= 30 and min(y[rows].sum(), (1 - y[rows]).sum()) >= 5
            self.assertEqual(row.reference_support_pass, bool(passes))
        self.assert_main_run_untouched()

    def test_support_conditions_are_applied_per_mask(self) -> None:
        # 5 policies x 20 draws per budget and subgroup, for every model and metric.
        self.assertEqual(len(self.draws), len(self.summary) * 100 * len(STORED_MODELS) * 4)
        self.assertEqual(sorted(self.draws["policy_id"].unique()), ["P1", "P2", "P3", "P4", "P5"])
        self.assertEqual(sorted(self.draws["budget"].unique().tolist()), REGISTERED_BUDGETS)
        self.assertTrue(
            (self.draws.groupby(["subgroup_value", "budget"])["mask_id"].nunique() == 100).all()
        )
        valid = self.draws[self.draws["valid"]]
        self.assertGreater(len(valid), 0)
        self.assertTrue((valid["evaluation_subgroup_n"] >= 30).all())
        self.assertTrue((valid["observed_positive_n"] >= 3).all())
        self.assertTrue((valid["observed_negative_n"] >= 3).all())
        invalid = self.draws[~self.draws["valid"]]
        # No value is reported where a support condition fails.
        self.assertTrue(invalid["observed_value"].isna().all())
        self.assertTrue(invalid["distortion"].isna().all())
        self.assertLessEqual(
            set(invalid["undefined_reason"]),
            {
                "subgroup_size_below_minimum",
                "reference_class_support_below_minimum",
                "observed_class_support_below_minimum",
            },
        )
        missing = self.draws[self.draws["subgroup_value"] == "missing"]
        self.assertEqual(set(missing["undefined_reason"]), {"subgroup_size_below_minimum"})
        self.assertTrue(missing["reference_value"].isna().all())
        short = invalid[invalid["undefined_reason"] == "observed_class_support_below_minimum"]
        self.assertTrue(
            (short[["observed_positive_n", "observed_negative_n"]].min(axis=1) < 3).all()
        )
        self.assertTrue(short["reference_value"].notna().all())

    def test_values_are_the_masked_subgroup_metrics(self) -> None:
        labels = self._expected_groups().to_numpy()
        sample = self.draws[
            self.draws["valid"] & (self.draws["model_id"] == "C4") & (self.draws["budget"] == 0.2)
        ].iloc[0]
        bundle = pd.read_parquet(
            derived_stage_root(self.main_root, 4) / "mask_bundles" / f"{TASK}.parquet"
        ).set_index("mask_id")
        mask = stage05._unpack_mask(bundle.loc[sample["mask_id"], "mask_bits_little"], 400)
        rows = labels == sample["subgroup_value"]
        y = self.truth["y"]["evaluation"]
        score = self.truth["scores"]["C4"]["evaluation"]
        specs = _metric_specs()
        reference = stage05.compute_metric_set(y[rows], score[rows], specs, self.truth["thresholds"]["C4"])
        observed = stage05.compute_metric_set(
            y[rows & mask], score[rows & mask], specs, self.truth["thresholds"]["C4"]
        )
        metric_id = sample["metric_id"]
        self.assertEqual(sample["reference_value"], reference[metric_id]["value"])
        self.assertEqual(sample["observed_value"], observed[metric_id]["value"])
        self.assertEqual(sample["distortion"], observed[metric_id]["value"] - reference[metric_id]["value"])
        self.assertEqual(sample["observed_selected_n"], int((rows & mask).sum()))

    def test_full_budget_is_the_alias_of_the_main_computation(self) -> None:
        # No physical mask is stored at 100%: every row is observed.
        bundle = pd.read_parquet(
            derived_stage_root(self.main_root, 4) / "mask_bundles" / f"{TASK}.parquet"
        )
        self.assertNotIn(1.0, set(bundle["budget"]))
        full = self.draws[self.draws["budget"] == 1.0]
        self.assertEqual(
            set(full["mask_id"]),
            {f"{TASK}|{SPLIT}|C1|{policy}|1|{repeat}" for policy in ("P1", "P2", "P3", "P4", "P5") for repeat in range(20)},
        )
        self.assertTrue((full["observed_selected_n"] == full["evaluation_subgroup_n"]).all())
        valid = full[full["valid"]]
        self.assertGreater(len(valid), 0)
        self.assertTrue((valid["distortion"] == 0.0).all())
        self.assertTrue((valid["observed_value"] == valid["reference_value"]).all())
        summary = self.summary[(self.summary["budget"] == 1.0) & (self.summary["status"] == "complete")]
        self.assertTrue((summary["distortion_auprc"] == 0.0).all())
        self.assertTrue((summary["observed_subgroup_n_mean"] == summary["evaluation_subgroup_n"]).all())

    def test_summary_values_belong_to_the_budget_of_the_row(self) -> None:
        # Mean over the models within a draw, the valid draws within a policy, then the policies.
        row = self.summary[(self.summary["status"] == "complete") & (self.summary["budget"] == 0.3)].iloc[0]
        part = self.draws[
            (self.draws["subgroup_value"] == row["subgroup_value"])
            & (self.draws["budget"] == 0.3)
            & (self.draws["metric_id"] == "brier")
            & self.draws["valid"]
        ]
        per_draw = part.groupby(["policy_id", "mask_repeat"])["distortion"].mean()
        expected = per_draw.groupby("policy_id").mean().mean()
        self.assertAlmostEqual(row["distortion_brier"], expected, places=12)
        self.assertEqual(row["evaluable_draws"], part["mask_id"].nunique())

    def test_the_operating_threshold_without_a_stored_value_is_selected_again(self) -> None:
        # F1 has no stored threshold in the synthetic run.
        f1 = self.draws[(self.draws["model_id"] == "F1") & self.draws["valid"] & (self.draws["metric_id"] == "recall")].iloc[0]
        labels = self._expected_groups().to_numpy()
        rows = labels == f1["subgroup_value"]
        reference = stage05.compute_metric_set(
            self.truth["y"]["evaluation"][rows],
            self.truth["scores"]["F1"]["evaluation"][rows],
            _metric_specs(),
            self.truth["thresholds"]["F1"],
        )
        self.assertEqual(f1["reference_value"], reference["recall"]["value"])

    def test_summary_cells_range_and_aggregate_tables(self) -> None:
        complete = self.summary[self.summary["status"] == "complete"]
        self.assertGreater(len(complete), 0)
        self.assertTrue(complete["reference_auprc"].notna().all())
        failed = self.summary[~self.summary["reference_support_pass"]]
        self.assertTrue((failed["status"] == "not_evaluable").all())
        self.assertTrue(failed["reference_auprc"].isna().all())
        self.assertTrue((self.summary["planned_draws"] == 100).all())
        cells = pd.read_parquet(self.root / "fairness_cells.parquet")
        self.assertEqual(len(cells), len(self.summary) * len(STORED_MODELS) * 5 * 4)
        ranges = pd.read_parquet(self.root / "fairness_group_range_draws.parquet")
        self.assertEqual(len(ranges), 100 * len(REGISTERED_BUDGETS) * len(STORED_MODELS) * 4)
        defined = ranges[ranges["valid"]]
        self.assertTrue((defined["subgroups_valid"] >= 2).all())
        np.testing.assert_allclose(
            defined["range_distortion"], defined["observed_range"] - defined["reference_range"]
        )
        self.assertTrue((defined[["reference_range", "observed_range", "distortion_range"]] >= 0).all().all())
        self.assertTrue(ranges.loc[~ranges["valid"], "reference_range"].isna().all())
        group_range = pd.read_parquet(self.root / "fairness_group_range.parquet")
        self.assertEqual(len(group_range), len(STORED_MODELS) * 5 * len(REGISTERED_BUDGETS) * 4)
        aggregate = pd.read_parquet(self.root / "fairness_aggregate.parquet")
        self.assertEqual(set(aggregate["level"]), {"split", "task", "family"})
        self.assertEqual(self.result["scope"]["support"]["observed_each_class"], 3)


class DedupItemTests(_MainRunCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.root = cls.base / "items" / "dedup"
        cls.root.mkdir(parents=True)
        cls.empty_checkpoints = cls.base / "no-checkpoints"
        cls.empty_checkpoints.mkdir()
        cls.context = _context(
            cls.main_root, cls.root, "dedup", checkpoint_root=cls.empty_checkpoints
        )
        with _quiet(), warnings.catch_warnings(), mock.patch.dict(os.environ):
            warnings.simplefilter("ignore")
            cls.result = st.run_dedup(cls.context)
        cls.summary = pd.read_parquet(cls.root / "dedup_summary.parquet")
        cls.draws = pd.read_parquet(cls.root / "dedup_draws.parquet")

    def _expected_keep(self, partition: str) -> np.ndarray:
        frame = self.truth["frames"][partition]
        ordered = frame.sort_values("row_id")
        duplicate = ordered.duplicated(
            subset=["Age", "Shape", "Margin", "Density", "severity"], keep="first"
        )
        return ~frame["row_id"].isin(ordered.loc[duplicate, "row_id"]).to_numpy()

    def test_one_row_per_partition_with_the_counts_of_the_rule(self) -> None:
        self.assertEqual(self.result["status"], "PASS")
        self.assertEqual(self.summary["partition"].tolist(), ["evaluation", "train", "validation"])
        for row in self.summary.itertuples(index=False):
            keep = self._expected_keep(row.partition)
            self.assertEqual(row.input_rows, len(keep))
            self.assertEqual(row.dedup_rows, int(keep.sum()))
            self.assertEqual(row.removed_exact_xy_duplicates, int((~keep).sum()))
            self.assertGreaterEqual(row.removed_exact_xy_duplicates, 5)
            self.assertGreaterEqual(row.conflicting_x_groups_preserved, 1)
        evaluation = self.summary[self.summary["partition"] == "evaluation"].iloc[0]
        others = self.summary[self.summary["partition"] != "evaluation"]
        for step in ("all_rows", "step1", "step2"):
            self.assertTrue(np.isfinite(evaluation[f"reference_auprc_{step}"]))
            self.assertTrue(np.isfinite(evaluation[f"absolute_distortion_brier_{step}"]))
            self.assertTrue(others[f"reference_auprc_{step}"].isna().all())
        self.assertEqual(evaluation["step1_models"], 4)
        self.assertEqual(evaluation["step2_models"], 3)
        self.assert_main_run_untouched()

    def test_step1_evaluates_the_stored_predictions_on_the_remaining_rows(self) -> None:
        keep = self._expected_keep("evaluation")
        step1 = self.draws[self.draws["step"] == st.STEP_STORED]
        self.assertEqual(len(step1), 800 * len(STORED_MODELS) * 4)
        sample = step1[
            (step1["model_id"] == "C5") & (step1["policy_id"] == "P3")
            & (step1["budget"] == 0.3) & (step1["mask_repeat"] == 4)
        ].set_index("metric_id")
        bundle = pd.read_parquet(
            derived_stage_root(self.main_root, 4) / "mask_bundles" / f"{TASK}.parquet"
        ).set_index("mask_id")
        mask = stage05._unpack_mask(
            bundle.loc[sample["mask_id"].iloc[0], "mask_bits_little"], 400
        )
        y = self.truth["y"]["evaluation"]
        score = self.truth["scores"]["C5"]["evaluation"]
        threshold = self.truth["thresholds"]["C5"]
        specs = _metric_specs()
        reference = stage05.compute_metric_set(y[keep], score[keep], specs, threshold)
        observed = stage05.compute_metric_set(y[keep & mask], score[keep & mask], specs, threshold)
        for metric_id in METRIC_IDS:
            self.assertEqual(sample.loc[metric_id, "reference_value"], reference[metric_id]["value"])
            self.assertEqual(sample.loc[metric_id, "observed_value"], observed[metric_id]["value"])
        self.assertEqual(sample["observed_selected_n"].iloc[0], int((keep & mask).sum()))
        full = step1[step1["budget"] == 1.0]
        self.assertTrue((full["distortion"] == 0).all())
        self.assertTrue((full["observed_selected_n"] == int(keep.sum())).all())

    def test_step2_fits_again_and_keeps_its_files_in_the_item_folder(self) -> None:
        refit = pd.read_parquet(self.root / "dedup_refit_cells.parquet").set_index("model_id")
        self.assertEqual(refit.index.tolist(), ["C1", "C4", "C5", "F1"])
        self.assertEqual(refit.loc[["C1", "C4", "C5"], "status"].tolist(), ["complete"] * 3)
        self.assertEqual(refit.loc["F1", "status"], "not_evaluable")
        unavailable = [
            entry for entry in self.result["not_available"] if entry["part"].endswith(":F1")
        ]
        self.assertEqual(len(unavailable), 1)
        self.assertRegex(
            unavailable[0]["reason"],
            "package_version_mismatch|foundation_checkpoint_not_present_no_fallback",
        )
        kept = {name: self._expected_keep(name) for name in ("train", "validation", "evaluation")}
        self.assertEqual(refit.loc["C1", "train_rows"], int(kept["train"].sum()))
        for model_id in ("C1", "C4", "C5"):
            prediction = pd.read_parquet(self.root / refit.loc[model_id, "prediction_path"])
            self.assertEqual(list(prediction.columns), list(PREDICTION_COLUMNS))
            self.assertEqual(
                prediction["row_id"].tolist(),
                self.truth["frames"]["evaluation"].loc[kept["evaluation"], "row_id"].tolist(),
            )
            validation = pd.read_parquet(
                self.root / refit.loc[model_id, "validation_prediction_path"]
            )
            self.assertEqual(len(validation), int(kept["validation"].sum()))
            self.assertTrue(prediction["y_score"].between(0, 1).all())
            self.assertTrue(np.isfinite(refit.loc[model_id, "deployment_threshold"]))
        self.assertFalse((self.root / "step2" / "partitions").exists())
        self.assertIn("fitted in this call: 3; taken from an earlier call: 0", self.result["notes"][0])

    def test_step2_masks_follow_the_item_seed_rule(self) -> None:
        masks = pd.read_parquet(self.root / "dedup_refit_masks.parquet")
        self.assertEqual(len(masks), 5 * 8 * 20)
        rows = int(self._expected_keep("evaluation").sum())
        self.assertTrue((masks["row_count"] == rows).all())
        sample = masks[(masks["policy_id"] == "P4") & (masks["budget"] == 0.2) & (masks["mask_repeat"] == 9)].iloc[0]
        self.assertEqual(
            sample["mask_seed_text"], f"{st.SEED_PREFIX}|{TASK}|{SPLIT}|P4|0.2|9|dedup"
        )
        self.assertEqual(sample["mask_seed"], stable_uint32(sample["mask_seed_text"]))
        score = pd.read_parquet(self.root / "step2" / "predictions" / TASK / SPLIT_DIR / "C1.parquet")[
            "y_score"
        ].to_numpy()
        propensity = stage04.policy_propensity("P4", score, 0.2, 0.0001)
        expected = stage04._draw_mask(propensity, int(sample["mask_seed"]))
        self.assertEqual(sample["selected_n"], int(expected.sum()))
        self.assertEqual(sample["mask_sha256"], stage04._hash_bytes(stage04._pack_mask(expected)))
        full = masks[masks["budget"] == 1.0]
        self.assertTrue(full["is_logical_alias"].all())
        self.assertTrue((full["selected_n"] == rows).all())
        step2 = self.draws[self.draws["step"] == st.STEP_REFIT]
        self.assertEqual(len(step2), 800 * 3 * 4)
        self.assertEqual(sorted(step2["model_id"].unique()), ["C1", "C4", "C5"])
        self.assertTrue((step2.loc[step2["budget"] == 1.0, "distortion"] == 0).all())

    def test_cells_and_aggregate_hold_the_three_steps(self) -> None:
        cells = pd.read_parquet(self.root / "dedup_cells.parquet")
        self.assertEqual(
            cells.groupby("step").size().to_dict(),
            {st.STEP_ALL_ROWS: 640, st.STEP_STORED: 640, st.STEP_REFIT: 480},
        )
        aggregate = pd.read_parquet(self.root / "dedup_aggregate.parquet")
        self.assertEqual(set(aggregate["step"]), {st.STEP_ALL_ROWS, st.STEP_STORED, st.STEP_REFIT})
        family = aggregate[aggregate["level"] == "family"]
        self.assertEqual(len(family), 3 * 5 * 8 * 4)
        models = family.groupby("step")["valid_models"].max().to_dict()
        self.assertEqual(models, {st.STEP_ALL_ROWS: 4, st.STEP_STORED: 4, st.STEP_REFIT: 3})

    def test_a_second_call_takes_the_refitted_predictions_from_the_folder(self) -> None:
        with _quiet(), warnings.catch_warnings(), mock.patch.dict(os.environ):
            warnings.simplefilter("ignore")
            with mock.patch.object(
                st, "_fit_predict_classical", side_effect=AssertionError("fitted again")
            ):
                again = st.run_dedup(self.context)
        self.assertIn("fitted in this call: 0; taken from an earlier call: 3", again["notes"][0])
        self.assertEqual(
            {name: table["sha256"] for name, table in again["tables"].items()},
            {name: table["sha256"] for name, table in self.result["tables"].items()},
        )

    def test_without_duplicates_step1_is_the_stored_metric_table(self) -> None:
        root = self.item_root("dedup-keep-all")
        original = st._duplicate_keep_mask

        def keep_all(frame, feature_columns, target):
            _, counts = original(frame, feature_columns, target)
            return np.ones(len(frame), dtype=bool), counts

        with _quiet(), mock.patch.object(st, "_duplicate_keep_mask", keep_all):
            st._run_dedup(_context(self.main_root, root, "dedup"), steps=(1,))
        cells = pd.read_parquet(root / "dedup_cells.parquet")
        wide = cells.pivot_table(
            index=["model_id", "policy_id", "budget", "metric_id"],
            columns="step",
            values=["reference_value", "observed_value", "distortion", "valid_draws"],
            dropna=False,
        )
        for name in ("reference_value", "observed_value", "distortion", "valid_draws"):
            np.testing.assert_array_equal(
                wide[(name, st.STEP_ALL_ROWS)].to_numpy(),
                wide[(name, st.STEP_STORED)].to_numpy(),
            )

    def test_step_switch_and_missing_metric_table(self) -> None:
        other_main = self.copy_of_main_run("run-without-metric-table")
        (derived_stage_root(other_main, 5) / "metric_long" / TASK / f"{SPLIT_DIR}.parquet").unlink()
        root = self.item_root("dedup-step1")
        with _quiet():
            result = st._run_dedup(_context(other_main, root, "dedup"), steps=(1,))
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["scope"]["steps"], [1])
        self.assertNotIn("dedup_refit_cells", result["tables"])
        self.assertFalse((root / "step2").exists())
        parts = {entry["part"] for entry in result["not_available"]}
        self.assertIn("step2", parts)
        self.assertIn(f"all_rows comparison:{SPLIT}", parts)
        summary = pd.read_parquet(root / "dedup_summary.parquet")
        evaluation = summary[summary["partition"] == "evaluation"].iloc[0]
        self.assertTrue(np.isnan(evaluation["reference_auprc_all_rows"]))
        self.assertTrue(np.isfinite(evaluation["reference_auprc_step1"]))
        self.assertTrue(np.isnan(evaluation["reference_auprc_step2"]))


class FrameworkTests(_MainRunCase):
    def test_items_run_through_the_option_framework(self) -> None:
        for item in ("calibration", "fairness"):
            root = self.item_root(f"framework-{item}")
            with _quiet():
                summary = options._run_item(_context(self.main_root, root, item), 1, 1)
            self.assertEqual(summary["status"], "PASS", summary.get("error"))
            stored = json.loads((root / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(stored["item"], item)
            for key in ("rows", "tables", "definition", "inputs", "scope", "not_available", "notes"):
                self.assertIn(key, stored)
            self.assertGreater(stored["rows"], 0)
            written = {
                path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()
            }
            self.assertEqual(
                written,
                {table["path"] for table in stored["tables"].values()}
                | {"summary.json", "progress.json"},
            )
        self.assert_main_run_untouched()

    def test_model_inputs_are_the_registered_ones(self) -> None:
        root = self.item_root("inputs")
        main = st._open_main_run(_context(self.main_root, root, "dedup"))
        registry = {spec.task_id: spec for spec in load_dataset_registry(PROTOCOL)}
        self.assertNotIn("parsed Time", main.specs["M01-T1"].exclude_columns)
        for task_id in (*stage08.DEDUP_TASKS, "M01-T1", "M02-T1"):
            self.assertEqual(
                main.specs[task_id].exclude_columns,
                registry[task_id].exclude_columns,
            )
        self.assertEqual(list(main.metric_specs), list(METRIC_IDS))
        self.assertEqual(main.draw_floor, 16)

    def test_a_run_without_the_tasks_gives_empty_tables(self) -> None:
        main = self.copy_of_main_run("run-other-task")
        manifests = main / "setup" / "run" / "manifests"
        for name in ("stage02_partition_manifest", "stage03_model_run_index"):
            frame = pd.read_parquet(manifests / f"{name}.parquet")
            frame["task_id"] = "M03-T1"
            atomic_write_parquet(manifests / f"{name}.parquet", frame)
        for item, runner in (("fairness", st.run_fairness), ("dedup", st.run_dedup)):
            root = self.item_root(f"empty-{item}")
            with _quiet():
                result = runner(_context(main, root, item))
            self.assertEqual(result["status"], "PASS")
            self.assertEqual(result["scope"]["task_splits"], 0)
            self.assertEqual(result["tables"][f"{item}_summary"]["rows"], 0)


if __name__ == "__main__":
    unittest.main()
