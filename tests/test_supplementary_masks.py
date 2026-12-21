"""Supplementary option, the four items that draw new masks.

The seed rule must extend the rule of the main computation, the solvers and
selections must satisfy their definitions, the propensities with the main
parameters must be the main propensities, and an item run must write one
result row per registered configuration row without touching the main run.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slmr_bench import options, pipeline, stage04, stage08  # noqa: E402
from slmr_bench import supplementary_masks as sm  # noqa: E402
from slmr_bench.config import ConfigError, load_yaml  # noqa: E402
from slmr_bench.hashing import sha256_file, sha256_json  # noqa: E402
from slmr_bench.registries import load_metric_registry  # noqa: E402
from slmr_bench.seeds import mask_seed  # noqa: E402
from slmr_bench.stage05 import compute_metric_set  # noqa: E402

PROTOCOL = ROOT / "protocol"
TASK = "A01-T1"
SPLITS = ("A01-T1::split_00", "A01-T1::split_01")
MODELS = stage08.MODEL_IDS
BUDGETS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
EPSILON = 0.0001
ROWS = 60
METRICS = ("auprc", "recall", "brier", "cost_utility_10")
# The run identifier of the seed rule (docs/REPRODUCIBILITY.md), written out
# independently of the module.
RUN = "SLMR-RUN-" + "AUTH-01"


def _seed(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")


def _mask_sha(selected: np.ndarray) -> str:
    packed = np.packbits(selected.astype(np.uint8), bitorder="little").tobytes()
    return hashlib.sha256(packed).hexdigest()


class SeedRuleTests(unittest.TestCase):
    def test_seed_rule_is_the_rule_of_the_registered_masks(self) -> None:
        self.assertEqual(sm.SEED_RUN_ID, RUN)
        for task, split, policy, budget, repeat in (
            ("M01-T1", "M01-T1::split_00", "P1", 0.01, 0),
            ("A01-T1", "A01-T1::split_03", "P2", 0.1, 7),
            ("M06-T1", "M06-T1::split_02", "P5", 0.5, 19),
        ):
            text = sm.mask_seed_string(task, split, policy, budget, repeat)
            self.assertTrue(text.startswith(f"{RUN}|{task}|{split}|{policy}|"))
            self.assertEqual(
                sm.mask_seed_from_rule(task, split, policy, budget, repeat),
                _seed(text),
            )
            # Without an item name the rule returns the registered seed of
            # the primary mask: the new masks follow the registered rule.
            self.assertEqual(
                sm.mask_seed_from_rule(task, split, policy, budget, repeat),
                mask_seed(task, split, policy, budget, repeat, "C1"),
            )
            # With the item name and parameter every new mask has its own seed.
            self.assertNotEqual(
                sm.mask_seed_from_rule(
                    task, split, policy, budget, repeat, sm.CONCENTRATION, "alpha=1"
                ),
                mask_seed(task, split, policy, budget, repeat, "C1"),
            )

    def test_item_seed_strings(self) -> None:
        base = ("A01-T1", "A01-T1::split_00")
        self.assertEqual(
            sm.mask_seed_string(
                *base, "P2", 0.01, 0, sm.CONCENTRATION, sm._parameter_token("alpha", 0.5)
            ),
            f"{RUN}|A01-T1|A01-T1::split_00|P2|0.01|0|concentration|alpha=0.5",
        )
        self.assertEqual(
            sm.mask_seed_string(
                *base, "P4", 0.3, 19, sm.CONCENTRATION, sm._parameter_token("lambda", 0.75)
            ),
            f"{RUN}|A01-T1|A01-T1::split_00|P4|0.3|19|concentration|lambda=0.75",
        )
        self.assertEqual(
            sm.mask_seed_string(
                *base,
                sm.ORACLE_MNAR,
                0.5,
                3,
                sm.ORACLE_MNAR,
                sm._parameter_token("odds_ratio", 4.0),
            ),
            f"{RUN}|A01-T1|A01-T1::split_00|oracle_mnar|0.5|3|oracle_mnar|odds_ratio=4",
        )
        self.assertEqual(
            sm.mask_seed_string(*base, "P3", 0.05, 1, sm.SELF_TRIGGERED, "model=F2"),
            f"{RUN}|A01-T1|A01-T1::split_00|P3|0.05|1|self_triggered|model=F2",
        )

    def test_seed_is_the_first_four_sha256_bytes(self) -> None:
        text = sm.mask_seed_string(
            "A01-T1", "A01-T1::split_00", "P2", 0.2, 5, sm.SELF_TRIGGERED, "model=C3"
        )
        self.assertEqual(
            sm.mask_seed_from_rule(
                "A01-T1", "A01-T1::split_00", "P2", 0.2, 5, sm.SELF_TRIGGERED, "model=C3"
            ),
            _seed(text),
        )

    def test_every_parameter_and_model_has_its_own_seed(self) -> None:
        base = ("A01-T1", "A01-T1::split_00", "P2", 0.1, 0)
        seeds = {
            sm.mask_seed_from_rule(*base),
            *(
                sm.mask_seed_from_rule(
                    *base, sm.CONCENTRATION, sm._parameter_token("alpha", alpha)
                )
                for alpha in (0.5, 2.0, 4.0)
            ),
            *(
                sm.mask_seed_from_rule(*base, sm.SELF_TRIGGERED, f"model={model}")
                for model in MODELS
            ),
        }
        self.assertEqual(len(seeds), 1 + 3 + len(MODELS))


class OracleSolverTests(unittest.TestCase):
    def test_odds_ratio_and_mean_hold_on_the_registered_grid(self) -> None:
        for positives, negatives in ((7, 293), (112, 129), (1719, 294217), (1, 74)):
            for budget in BUDGETS:
                for odds_ratio in (0.25, 0.5, 2.0, 4.0):
                    e1, e0 = sm.oracle_mnar_propensities(
                        positives, negatives, budget, odds_ratio, EPSILON
                    )
                    self.assertTrue(EPSILON < e1 < 1.0 and EPSILON < e0 < 1.0)
                    self.assertAlmostEqual(
                        (e1 / (1.0 - e1)) / (e0 / (1.0 - e0)) / odds_ratio,
                        1.0,
                        places=10,
                    )
                    self.assertAlmostEqual(
                        (positives * e1 + negatives * e0) / (positives + negatives),
                        budget,
                        places=12,
                    )
                    self.assertEqual(e1 > e0, odds_ratio > 1.0)

    def test_odds_ratio_one_is_the_random_audit(self) -> None:
        e1, e0 = sm.oracle_mnar_propensities(30, 70, 0.2, 1.0, EPSILON)
        self.assertAlmostEqual(e1, 0.2, places=12)
        self.assertAlmostEqual(e0, 0.2, places=12)

    def test_single_class_partition_gets_the_budget(self) -> None:
        _, e0 = sm.oracle_mnar_propensities(0, 50, 0.1, 4.0, EPSILON)
        self.assertAlmostEqual(e0, 0.1, places=12)
        e1, _ = sm.oracle_mnar_propensities(50, 0, 0.1, 0.25, EPSILON)
        self.assertAlmostEqual(e1, 0.1, places=12)

    def test_probabilities_stay_inside_the_clip_range(self) -> None:
        e1, e0 = sm.oracle_mnar_propensities(5, 95, 0.001, 0.001, 0.0005)
        self.assertEqual(e1, 0.0005)
        self.assertTrue(0.0005 <= e0 <= 1.0)
        self.assertAlmostEqual((5 * e1 + 95 * e0) / 100, 0.001, places=12)

    def test_invalid_requests_are_refused(self) -> None:
        for arguments in ((0, 0, 0.1, 2.0), (5, 5, 0.0, 2.0), (5, 5, 0.1, 0.0)):
            with self.assertRaises(ConfigError):
                sm.oracle_mnar_propensities(*arguments)


class DeterministicSelectionTests(unittest.TestCase):
    def test_ties_follow_the_row_id(self) -> None:
        row_ids = ["r5", "r3", "r1", "r4", "r2", "r0"]
        scores = np.array([0.9, 0.5, 0.5, 0.5, 0.5, 0.1])
        rank = sm.row_id_rank(row_ids)
        self.assertEqual(rank.tolist(), [5, 3, 1, 4, 2, 0])
        order = sm.descending_order(scores, rank)
        self.assertEqual([row_ids[i] for i in order], ["r5", "r1", "r2", "r3", "r4", "r0"])
        selected = sm.first_rows(order, 3)
        self.assertEqual(
            sorted(row_ids[i] for i in np.flatnonzero(selected)), ["r1", "r2", "r5"]
        )

    def test_row_id_order_is_text_order(self) -> None:
        self.assertEqual(sm.row_id_rank(["row_10", "row_9", "row_1"]).tolist(), [1, 2, 0])

    def test_threshold_triggered_takes_flagged_rows_up_to_the_count(self) -> None:
        row_ids = [f"r{i}" for i in range(6)]
        scores = np.array([0.2, 0.8, 0.6, 0.8, 0.4, 0.7])
        order = sm.descending_order(scores, sm.row_id_rank(row_ids))
        flagged = scores >= 0.6
        self.assertEqual(
            np.flatnonzero(sm.first_rows(order, 2, flagged)).tolist(), [1, 3]
        )
        # More flagged rows than the count: the selection is top_risk.
        self.assertTrue(
            np.array_equal(sm.first_rows(order, 3, flagged), sm.first_rows(order, 3))
        )
        # Fewer flagged rows than the count: only the flagged rows.
        self.assertEqual(
            np.flatnonzero(sm.first_rows(order, 5, flagged)).tolist(), [1, 2, 3, 5]
        )
        self.assertFalse(sm.first_rows(order, 5, scores >= 0.95).any())

    def test_zero_count_selects_nothing(self) -> None:
        order = sm.descending_order(np.array([0.3, 0.1]), np.array([0, 1]))
        self.assertFalse(sm.first_rows(order, 0).any())

    def test_count_is_the_registered_expression(self) -> None:
        self.assertEqual(sm.registered_selected_count(0.5, 391), 196)
        self.assertEqual(sm.registered_selected_count(0.5, 393), 196)
        self.assertEqual(sm.registered_selected_count(0.01, 75), 1)
        self.assertEqual(sm.registered_selected_count(0.01, 30), 0)
        mask_index = pd.DataFrame(
            {
                "task_id": [TASK],
                "split_id": [SPLITS[0]],
                "split_index": [0],
                "row_count": [393],
            }
        )
        registered = stage08._stress_rows(
            mask_index, load_yaml(PROTOCOL / "configs" / "extensions.yaml")
        )
        for row in registered.itertuples(index=False):
            self.assertEqual(
                sm.registered_selected_count(row.budget, 393), int(row.selected_n)
            )

    def test_non_finite_keys_are_refused(self) -> None:
        with self.assertRaises(ConfigError):
            sm.descending_order(np.array([0.1, np.nan]), np.array([0, 1]))


class PropensityIdentityTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(11)
        self.scores = rng.beta(0.6, 3.0, size=4000)

    def test_main_parameters_reproduce_the_main_propensities(self) -> None:
        for budget in BUDGETS:
            for policy in ("P2", "P4"):
                self.assertEqual(
                    stage04.policy_propensity_custom(
                        policy,
                        self.scores,
                        budget,
                        epsilon=EPSILON,
                        alpha=sm.MAIN_ALPHA,
                        hybrid_lambda=sm.MAIN_HYBRID_LAMBDA,
                    ).tobytes(),
                    stage04.policy_propensity(policy, self.scores, budget, EPSILON).tobytes(),
                )

    def test_mean_propensity_is_the_budget_for_every_variant(self) -> None:
        for budget in BUDGETS:
            risk = stage04.policy_propensity("P2", self.scores, budget, EPSILON)
            for alpha in (0.5, 2.0, 4.0):
                propensity = stage04.policy_propensity_custom(
                    "P2", self.scores, budget, epsilon=EPSILON, alpha=alpha
                )
                self.assertAlmostEqual(
                    float(propensity.mean(dtype=np.float64)), budget, places=6
                )
                self.assertTrue((propensity >= np.float32(EPSILON)).all())
                self.assertTrue((propensity <= 1.0).all())
            for hybrid_lambda in (0.25, 0.75):
                propensity = stage04.policy_propensity_custom(
                    "P4", self.scores, budget, epsilon=EPSILON, hybrid_lambda=hybrid_lambda
                )
                self.assertAlmostEqual(
                    float(propensity.mean(dtype=np.float64)), budget, places=6
                )
                np.testing.assert_allclose(
                    propensity,
                    hybrid_lambda * budget + (1.0 - hybrid_lambda) * risk.astype(np.float64),
                    rtol=1e-6,
                )

    def test_larger_alpha_concentrates_on_high_scores(self) -> None:
        top = self.scores >= np.quantile(self.scores, 0.9)
        shares = [
            float(
                stage04.policy_propensity_custom(
                    "P2", self.scores, 0.05, epsilon=EPSILON, alpha=alpha
                )[top].sum()
            )
            for alpha in (0.5, 1.0, 2.0, 4.0)
        ]
        self.assertEqual(shares, sorted(shares))


class GridTests(unittest.TestCase):
    def test_registered_grids(self) -> None:
        extensions = load_yaml(PROTOCOL / "configs" / "extensions.yaml")
        expected_rows = {
            sm.CONCENTRATION: 7 * (3 + 2) * 20,
            sm.DETERMINISTIC_STRESS: 7 * 3,
            sm.ORACLE_MNAR: 7 * 4 * 20,
            sm.SELF_TRIGGERED: 2 * 3 * 20,
        }
        for item, rows in expected_rows.items():
            grid = sm._item_grid(item, extensions)
            self.assertEqual(sm._ITEMS[item].masks_per_model(grid), rows)

    def test_unknown_policy_names_are_refused(self) -> None:
        extensions = load_yaml(PROTOCOL / "configs" / "extensions.yaml")
        extensions["deterministic_stress"]["policies"] = ["top_risk", "lowest_risk"]
        with self.assertRaises(ConfigError):
            sm._item_grid(sm.DETERMINISTIC_STRESS, extensions)
        extensions["self_triggered"]["policies"] = ["hybrid"]
        with self.assertRaises(ConfigError):
            sm._item_grid(sm.SELF_TRIGGERED, extensions)

    def test_runners_are_the_registered_functions(self) -> None:
        for item in sm._ITEMS:
            self.assertIs(
                options._resolve_runner(item),
                getattr(sm, f"run_{item}"),
            )


def _write(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def _build_main_run(root: Path, *, registered: bool = True) -> dict[str, dict]:
    """Smallest folder with the main outputs the four items read."""

    rng = np.random.default_rng(20261206)
    derived = root / "setup" / "run" / "derived"
    manifests = root / "setup" / "run" / "manifests"
    data: dict[str, dict] = {}
    model_rows, mask_rows, threshold_rows = [], [], []
    for split_index, split_id in enumerate(SPLITS):
        split_dir = split_id.replace("::", "__")
        offset = split_index * 1000
        partitions = {
            "train": [f"{TASK}::row_{offset + i:07d}" for i in range(40)],
            "validation": [f"{TASK}::row_{offset + 100 + i:07d}" for i in range(30)],
            "evaluation": [f"{TASK}::row_{offset + 200 + i:07d}" for i in range(ROWS)],
        }
        y_true = (rng.random(ROWS) < 0.3).astype(int)
        for name, row_ids in partitions.items():
            target = y_true if name == "evaluation" else (rng.random(len(row_ids)) < 0.3).astype(int)
            _write(
                derived / "stage05" / "partitions" / TASK / split_dir / f"{name}.parquet",
                pd.DataFrame({"row_id": row_ids, "severity": target}),
            )
        scores = {}
        for model_id in MODELS:
            # Rounded scores give ties; label-dependent scores give signal.
            values = np.round(np.clip(0.25 * y_true + rng.beta(1.2, 3.0, ROWS), 0.0, 1.0), 2)
            scores[model_id] = values
            path = derived / "stage06" / "predictions" / TASK / split_dir / f"{model_id}.parquet"
            _write(path, pd.DataFrame({"row_id": partitions["evaluation"], "y_score": values}))
            model_rows.append(
                {
                    "task_id": TASK,
                    "split_id": split_id,
                    "split_index": split_index,
                    "model_id": model_id,
                    "terminal_status": "complete",
                    "prediction_sha256": sha256_file(path),
                }
            )
            threshold_rows.append(
                {
                    "task_id": TASK,
                    "split_id": split_id,
                    "split_index": split_index,
                    "model_id": model_id,
                    "deployment_threshold": 0.55 if model_id == "C1" else 0.3,
                }
            )
        row_id_sha = sha256_json(partitions["evaluation"])
        for policy in ("P2", "P3", "P4", "P5"):
            for budget in BUDGETS:
                propensity = stage04.policy_propensity(policy, scores["C1"], budget, EPSILON)
                mask_rows.append(
                    {
                        "mask_id": f"{TASK}|{split_id}|C1|{policy}|{budget:.12g}|0",
                        "mask_scope": "primary",
                        "task_id": TASK,
                        "split_id": split_id,
                        "split_index": split_index,
                        "policy_id": policy,
                        "budget": budget,
                        "mask_repeat": 0,
                        "realized_budget": budget,
                        "selected_n": int(round(budget * ROWS)),
                        "propensity_sha256": hashlib.sha256(
                            np.asarray(propensity, dtype="<f4").tobytes()
                        ).hexdigest(),
                        "policy_score_generator": "C1",
                        "is_logical_alias": False,
                        "row_count": ROWS,
                        "row_id_sha256": row_id_sha,
                    }
                )
        data[split_id] = {
            "row_ids": partitions["evaluation"],
            "y_true": y_true,
            "scores": scores,
        }
    _write(manifests / "stage03_model_run_index.parquet", pd.DataFrame(model_rows))
    mask_index = pd.DataFrame(mask_rows)
    _write(manifests / "stage04_mask_index.parquet", mask_index)
    _write(derived / "stage08" / "deployment_thresholds.parquet", pd.DataFrame(threshold_rows))
    if registered:
        extensions = load_yaml(PROTOCOL / "configs" / "extensions.yaml")
        _write(
            derived / "stage11" / "generator_concentration" / "generator_concentration.parquet",
            stage08._generator_concentration_rows(mask_index, extensions),
        )
        _write(
            derived / "stage11" / "stress_policies" / "stress_policies.parquet",
            stage08._stress_rows(mask_index, extensions),
        )
    return data


def _context(root: Path, out: Path, item: str) -> options.OptionContext:
    return options.OptionContext(
        package_root=ROOT,
        protocol_root=PROTOCOL,
        track="full",
        option="supplementary",
        item=item,
        main_root=root,
        item_root=out / item,
    )


def _run(root: Path, out: Path, item: str, **arguments) -> dict:
    """Run one item with its progress lines kept out of the test output."""

    with contextlib.redirect_stderr(io.StringIO()):
        return sm._run_item(_context(root, out, item), item, **arguments)


def _cells(out: Path, item: str) -> pd.DataFrame:
    manifest = pd.read_parquet(out / item / "cell_manifest.parquet")
    return pd.concat(
        [pd.read_parquet(out / item / path) for path in manifest["path"]],
        ignore_index=True,
    )


class ItemRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.directory = tempfile.TemporaryDirectory()
        base = Path(cls.directory.name)
        cls.root = base / "run" / "full"
        cls.out = base / "run-supplementary"
        cls.data = _build_main_run(cls.root)
        cls.before = options.fingerprint_main_outputs(cls.root)
        cls.results = {
            item: _run(cls.root, cls.out, item)
            for item in sm._ITEMS
        }
        cls.cells = {item: _cells(cls.out, item) for item in sm._ITEMS}
        registry = {spec.metric_id: spec for spec in load_metric_registry(PROTOCOL)}
        cls.metric_specs = {metric: registry[metric] for metric in METRICS}

    @classmethod
    def tearDownClass(cls) -> None:
        cls.directory.cleanup()

    def _threshold(self, model_id: str) -> float:
        return 0.55 if model_id == "C1" else 0.3

    def _assert_cell(self, row: pd.Series, selected: np.ndarray) -> None:
        """A stored row against an independent evaluation of its mask."""

        split = self.data[row["split_id"]]
        self.assertEqual(row["mask_sha256"], _mask_sha(selected))
        self.assertEqual(int(row["selected_n"]), int(selected.sum()))
        self.assertEqual(
            int(row["observed_positive_n"]), int(split["y_true"][selected].sum())
        )
        scores = split["scores"][row["model_id"]]
        threshold = self._threshold(row["model_id"])
        observed = compute_metric_set(
            split["y_true"][selected], scores[selected], self.metric_specs, threshold
        )
        reference = compute_metric_set(
            split["y_true"], scores, self.metric_specs, threshold
        )
        for metric in METRICS:
            self.assertEqual(row[f"{metric}_reference"], reference[metric]["value"])
            self.assertEqual(
                bool(row[f"{metric}_observed_valid"]), observed[metric]["valid"]
            )
            if observed[metric]["value"] is None:
                self.assertTrue(pd.isna(row[f"{metric}_observed"]))
                self.assertTrue(pd.isna(row[f"{metric}_distortion"]))
                self.assertEqual(
                    row[f"{metric}_undefined_reason"],
                    observed[metric]["undefined_reason"],
                )
            else:
                self.assertEqual(row[f"{metric}_observed"], observed[metric]["value"])
                self.assertEqual(
                    row[f"{metric}_distortion"],
                    observed[metric]["value"] - reference[metric]["value"],
                )

    def test_every_item_passes_with_one_row_per_registered_row(self) -> None:
        expected = {
            sm.CONCENTRATION: 700,
            sm.DETERMINISTIC_STRESS: 21,
            sm.ORACLE_MNAR: 560,
            sm.SELF_TRIGGERED: 120,
        }
        for item, result in self.results.items():
            rows = len(SPLITS) * len(MODELS) * expected[item]
            self.assertEqual(result["status"], "PASS", result.get("error"))
            self.assertEqual(result["rows"], rows)
            self.assertEqual(len(self.cells[item]), rows)
            join = result["registered_join"]
            self.assertTrue(join["one_to_one"])
            self.assertEqual(join["registered_rows"], rows)
            self.assertEqual(join["matched_rows"], rows)
            self.assertEqual(join["registered_count_equal_rows"], rows)
            self.assertEqual(result["not_available"], [])
            self.assertEqual(result["scope"]["task_splits"], len(SPLITS))
            self.assertEqual(result["scope"]["models"], list(MODELS))
            self.assertTrue(result["definition"]["implementation_choices"])
            json.dumps(result)
            for name, table in result["tables"].items():
                if name == "cells":
                    continue
                path = self.out / item / table["path"]
                self.assertEqual(sha256_file(path), table["sha256"])
                self.assertEqual(len(pd.read_parquet(path)), table["rows"])

    def test_rows_follow_the_registered_order(self) -> None:
        paths = stage08.default_stage08_paths(self.root, PROTOCOL)
        registered = {
            sm.CONCENTRATION: pd.read_parquet(paths.generator_concentration_path),
            sm.DETERMINISTIC_STRESS: pd.read_parquet(paths.stress_policies_path),
        }
        registered[sm.ORACLE_MNAR] = registered[sm.DETERMINISTIC_STRESS]
        registered[sm.SELF_TRIGGERED] = registered[sm.DETERMINISTIC_STRESS]
        for item, cells in self.cells.items():
            spec = sm._ITEMS[item]
            frame = registered[item]
            frame = frame[frame["substage"].isin(spec.substages)]
            keys = sm._join_keys(spec)
            left = sm._normalised_keys(frame, spec).reset_index(drop=True)
            right = sm._normalised_keys(cells, spec).reset_index(drop=True)
            pd.testing.assert_frame_equal(left[keys], right[keys], check_dtype=False)

    def test_main_run_is_untouched(self) -> None:
        after = options.fingerprint_main_outputs(self.root)
        self.assertEqual(self.before["aggregate_sha256"], after["aggregate_sha256"])

    def test_concentration_masks_and_checks(self) -> None:
        result = self.results[sm.CONCENTRATION]
        checks = result["checks"]
        self.assertEqual(checks["main_propensity_checked"], len(SPLITS) * 7 * 2)
        self.assertEqual(checks["main_propensity_equal"], checks["main_propensity_checked"])
        self.assertLess(checks["max_abs_expected_budget_error"], 1e-6)
        cells = self.cells[sm.CONCENTRATION]
        self.assertEqual(set(cells["policy_score_model"]), {"C1"})
        self.assertLess((cells["expected_budget"] - cells["budget"]).abs().max(), 1e-6)
        # The nine models share each mask.
        per_mask = cells.groupby(
            ["split_id", "substage", "budget", "alpha", "hybrid_lambda", "mask_repeat"],
            dropna=False,
        )["mask_sha256"].nunique()
        self.assertEqual(set(per_mask), {1})
        for substage, policy, column, value, token in (
            ("concentration_alpha", "P2", "alpha", 4.0, "alpha=4"),
            ("concentration_hybrid", "P4", "hybrid_lambda", 0.25, "lambda=0.25"),
        ):
            row = cells[
                (cells["split_id"] == SPLITS[1])
                & (cells["substage"] == substage)
                & (cells[column] == value)
                & (cells["budget"] == 0.2)
                & (cells["mask_repeat"] == 6)
                & (cells["model_id"] == "C4")
            ].iloc[0]
            self.assertEqual(row["base_policy_id"], policy)
            seed = _seed(
                f"{RUN}|{TASK}|{SPLITS[1]}|{policy}|0.2|6|concentration|{token}"
            )
            self.assertEqual(int(row["mask_seed"]), seed)
            propensity = stage04.policy_propensity_custom(
                policy,
                self.data[SPLITS[1]]["scores"]["C1"],
                0.2,
                epsilon=EPSILON,
                alpha=value if column == "alpha" else 1.0,
                hybrid_lambda=value if column == "hybrid_lambda" else 0.5,
            )
            selected = np.random.default_rng(seed).random(ROWS) < propensity.astype(np.float64)
            self._assert_cell(row, selected)

    def test_deterministic_selections(self) -> None:
        checks = self.results[sm.DETERMINISTIC_STRESS]["checks"]
        self.assertEqual(checks["top_selections"], len(SPLITS) * 7 * 2)
        self.assertEqual(checks["top_selections_equal_registered"], checks["top_selections"])
        cells = self.cells[sm.DETERMINISTIC_STRESS]
        self.assertTrue(cells["mask_seed"].isna().all())
        self.assertEqual(set(cells["mask_repeat"]), {0})
        top = cells[cells["policy_id"] != "threshold_triggered"]
        self.assertTrue((top["selected_n"] == top["registered_selected_n"]).all())
        below = 0
        for split_id in SPLITS:
            split = self.data[split_id]
            scores = split["scores"]["C1"]
            keys = {
                "top_risk": scores,
                "top_uncertainty": 1.0 - np.abs(2.0 * scores - 1.0),
                "threshold_triggered": scores,
            }
            for budget in BUDGETS:
                count = int(round(budget * ROWS))
                for policy, key in keys.items():
                    candidates = sorted(
                        range(ROWS), key=lambda i: (-key[i], split["row_ids"][i])
                    )
                    if policy == "threshold_triggered":
                        candidates = [i for i in candidates if scores[i] >= 0.55]
                        below += int(len(candidates) < count)
                    selected = np.zeros(ROWS, dtype=bool)
                    selected[candidates[:count]] = True
                    rows = cells[
                        (cells["split_id"] == split_id)
                        & (cells["policy_id"] == policy)
                        & (cells["budget"] == budget)
                    ]
                    self.assertEqual(len(rows), len(MODELS))
                    self.assertEqual(set(rows["mask_sha256"]), {_mask_sha(selected)})
                    self._assert_cell(rows[rows["model_id"] == "F1"].iloc[0], selected)
        self.assertGreater(below, 0)
        self.assertEqual(checks["threshold_triggered_below_registered"], below)

    def test_oracle_mnar_masks(self) -> None:
        checks = self.results[sm.ORACLE_MNAR]["checks"]
        self.assertLess(checks["max_abs_expected_budget_error"], 1e-6)
        self.assertLess(checks["max_relative_odds_ratio_error"], 1e-5)
        cells = self.cells[sm.ORACLE_MNAR]
        self.assertFalse(cells["deployable"].any())
        self.assertTrue(cells["oracle"].all() and cells["mnar"].all())
        self.assertFalse(cells["correction_eligible"].any())
        odds = (
            cells["propensity_positive"] / (1.0 - cells["propensity_positive"])
        ) / (cells["propensity_negative"] / (1.0 - cells["propensity_negative"]))
        np.testing.assert_allclose(odds, cells["odds_ratio"], rtol=1e-5)
        row = cells[
            (cells["split_id"] == SPLITS[0])
            & (cells["odds_ratio"] == 4.0)
            & (cells["budget"] == 0.3)
            & (cells["mask_repeat"] == 11)
            & (cells["model_id"] == "C7")
        ].iloc[0]
        y_true = self.data[SPLITS[0]]["y_true"]
        e1, e0 = sm.oracle_mnar_propensities(
            int(y_true.sum()), int(ROWS - y_true.sum()), 0.3, 4.0, EPSILON
        )
        propensity = np.where(y_true == 1, e1, e0).astype(np.float32)
        seed = _seed(
            f"{RUN}|{TASK}|{SPLITS[0]}|oracle_mnar|0.3|11|oracle_mnar|odds_ratio=4"
        )
        self.assertEqual(int(row["mask_seed"]), seed)
        selected = np.random.default_rng(seed).random(ROWS) < propensity.astype(np.float64)
        self._assert_cell(row, selected)

    def test_self_triggered_uses_each_models_own_score(self) -> None:
        checks = self.results[sm.SELF_TRIGGERED]["checks"]
        self.assertEqual(checks["main_propensity_checked"], len(SPLITS) * 2 * 3)
        self.assertEqual(checks["main_propensity_equal"], checks["main_propensity_checked"])
        cells = self.cells[sm.SELF_TRIGGERED]
        self.assertTrue((cells["policy_score_model"] == cells["model_id"]).all())
        self.assertEqual(set(cells["policy_id"]), {"self_risk", "self_uncertainty"})
        self.assertEqual(sorted(set(cells["budget"])), [0.05, 0.1, 0.2])
        for model_id, policy_id, policy in (
            ("C1", "self_risk", "P2"),
            ("F2", "self_uncertainty", "P3"),
        ):
            row = cells[
                (cells["split_id"] == SPLITS[0])
                & (cells["policy_id"] == policy_id)
                & (cells["budget"] == 0.2)
                & (cells["mask_repeat"] == 3)
                & (cells["model_id"] == model_id)
            ].iloc[0]
            seed = _seed(
                f"{RUN}|{TASK}|{SPLITS[0]}|{policy}|0.2|3|self_triggered|model={model_id}"
            )
            self.assertEqual(int(row["mask_seed"]), seed)
            propensity = stage04.policy_propensity(
                policy, self.data[SPLITS[0]]["scores"][model_id], 0.2, EPSILON
            )
            selected = np.random.default_rng(seed).random(ROWS) < propensity.astype(np.float64)
            self._assert_cell(row, selected)

    def test_undefined_metrics_are_kept_with_a_reason(self) -> None:
        for cells in self.cells.values():
            for metric in METRICS:
                defined = cells[f"{metric}_observed"].notna()
                self.assertTrue(
                    (cells.loc[defined, f"{metric}_observed_valid"]).all()
                )
                self.assertTrue(
                    cells.loc[~defined, f"{metric}_undefined_reason"].notna().all()
                )
                self.assertTrue(cells.loc[~defined, f"{metric}_distortion"].isna().all())
                both = defined & cells[f"{metric}_reference"].notna()
                np.testing.assert_array_equal(
                    cells.loc[both, f"{metric}_distortion"].to_numpy(),
                    (
                        cells.loc[both, f"{metric}_observed"]
                        - cells.loc[both, f"{metric}_reference"]
                    ).to_numpy(),
                )
        empty = self.cells[sm.ORACLE_MNAR]
        empty = empty[empty["selected_n"] == 0]
        self.assertGreater(len(empty), 0)
        self.assertEqual(set(empty["auprc_undefined_reason"]), {"empty_support"})

    def test_family_summary_follows_the_draw_split_task_family_order(self) -> None:
        cells = self.cells[sm.CONCENTRATION]
        subset = cells[
            (cells["substage"] == "concentration_alpha")
            & (cells["alpha"] == 2.0)
            & (cells["budget"] == 0.1)
        ]
        split_means, split_absolute_means = [], []
        for split_id in SPLITS:
            draws = (
                subset[subset["split_id"] == split_id]
                .assign(absolute=lambda frame: frame["auprc_distortion"].abs())
                .groupby("mask_repeat")[["auprc_distortion", "absolute"]]
                .mean()
            )
            split_means.append(draws["auprc_distortion"].mean())
            split_absolute_means.append(draws["absolute"].mean())
        family = pd.read_parquet(self.out / sm.CONCENTRATION / "family_summary.parquet")
        row = family[
            (family["substage"] == "concentration_alpha")
            & (family["alpha"] == 2.0)
            & (family["budget"] == 0.1)
            & (family["metric_id"] == "auprc")
            & (family["model_scope"] == sm.MODEL_MEAN)
        ]
        self.assertEqual(len(row), 1)
        row = row.iloc[0]
        self.assertEqual(row["family_id"], "A01")
        self.assertEqual(row["task_role_group"], "primary")
        self.assertAlmostEqual(row["mean_distortion"], float(np.mean(split_means)), places=14)
        self.assertAlmostEqual(
            row["mean_absolute_distortion"], float(np.mean(split_absolute_means)), places=14
        )
        self.assertEqual(int(row["splits"]), len(SPLITS))
        self.assertEqual(int(row["masks"]), len(SPLITS) * 20)
        single = family[
            (family["substage"] == "concentration_alpha")
            & (family["alpha"] == 2.0)
            & (family["budget"] == 0.1)
            & (family["metric_id"] == "brier")
            & (family["model_scope"] == "C3")
        ].iloc[0]
        expected = (
            subset[subset["model_id"] == "C3"]
            .groupby("split_id")["brier_distortion"]
            .mean()
            .mean()
        )
        self.assertAlmostEqual(single["mean_distortion"], float(expected), places=14)
        self.assertEqual(
            len(family),
            (7 * 5) * len(METRICS) * (1 + len(MODELS)),
        )

    def test_a_second_call_reuses_finished_task_splits(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "out"
            item = sm.DETERMINISTIC_STRESS
            first = _run(self.root, out, item)
            self.assertEqual(first["task_splits_computed"], len(SPLITS))
            second = _run(self.root, out, item)
            self.assertEqual(second["task_splits_reused"], len(SPLITS))
            self.assertEqual(second["tables"], first["tables"])
            # A missing record and a changed file are both computed again,
            # and the recomputed files are byte-identical.
            _, record_path = sm._cell_paths(out / item, TASK, SPLITS[0])
            record_path.unlink()
            cell_path, _ = sm._cell_paths(out / item, TASK, SPLITS[1])
            cell_path.write_bytes(cell_path.read_bytes() + b"x")
            third = _run(self.root, out, item)
            self.assertEqual(third["task_splits_computed"], len(SPLITS))
            self.assertEqual(third["tables"], first["tables"])

    def test_results_drawn_with_another_seed_identifier_are_not_reused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "out"
            item = sm.ORACLE_MNAR
            with mock.patch.object(sm, "SEED_RUN_ID", "ANOTHER-IDENTIFIER"):
                first = _run(self.root, out, item)
            self.assertEqual(first["task_splits_computed"], len(SPLITS))
            second = _run(self.root, out, item)
            self.assertEqual(second["task_splits_computed"], len(SPLITS))
            self.assertNotEqual(second["tables"], first["tables"])
            third = _run(self.root, out, item)
            self.assertEqual(third["task_splits_reused"], len(SPLITS))
            self.assertEqual(third["tables"], second["tables"])

    def test_one_progress_line_per_task_split(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            item = sm.DETERMINISTIC_STRESS
            calls = []
            for _ in range(2):
                stream = io.StringIO()
                with contextlib.redirect_stderr(stream):
                    sm._run_item(_context(self.root, Path(directory), item), item)
                calls.append(stream.getvalue().splitlines())
            prefix = "[slmr-bench] [supplementary] [deterministic_stress] "
            self.assertTrue(
                all(line.startswith(prefix) for lines in calls for line in lines)
            )
            self.assertIn("[WORK PLAN] task_splits=2", calls[0][0])
            self.assertEqual(
                sum("[TASK-SPLIT COMPLETE]" in line for line in calls[0]), len(SPLITS)
            )
            self.assertEqual(
                sum("[TASK-SPLIT REUSED]" in line for line in calls[1]), len(SPLITS)
            )
            self.assertIn(
                f"2/2 (100.0%) | task={TASK} split={SPLITS[1]}", calls[0][-1]
            )
            self.assertIn("remaining_task_splits=0", calls[0][-1])

    def test_restricted_run_joins_the_covered_task_splits(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            item = sm.SELF_TRIGGERED
            result = _run(
                self.root, Path(directory), item, only=[(TASK, SPLITS[1])]
            )
            self.assertEqual(result["status"], "PASS")
            self.assertTrue(result["scope"]["restricted"])
            self.assertEqual(result["rows"], len(MODELS) * 120)
            self.assertTrue(result["registered_join"]["one_to_one"])


class FrameworkTests(unittest.TestCase):
    def test_items_run_through_the_option_framework(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            track_root = Path(directory) / "run"
            root = track_root / "full"
            _build_main_run(root)
            plan = list(pipeline.STAGE_PLANS["full"])
            (root / "verification_report.json").write_text(
                json.dumps(
                    {
                        "profile": "full",
                        "dry_run": False,
                        "status": "PASS",
                        "submitted_value_checks_mode": "enforce",
                        "stage_plan": plan,
                        "stages": [{"name": name, "status": "PASS"} for name in plan],
                    }
                ),
                encoding="utf-8",
            )
            items = (sm.DETERMINISTIC_STRESS, sm.SELF_TRIGGERED)
            with contextlib.redirect_stderr(io.StringIO()):
                result = options.run_supplementary(
                    ROOT, "full", track_root, items=items
                )
            self.assertEqual(result["status"], "PASS", result["blockers"])
            report = result["report"]
            self.assertTrue(report["main_outputs"]["unchanged"])
            for item in items:
                summary = json.loads(
                    (
                        Path(directory) / "run-supplementary" / item / "summary.json"
                    ).read_text(encoding="utf-8")
                )
                self.assertEqual(summary["status"], "PASS")
                self.assertEqual(summary["item"], item)
                self.assertTrue(summary["registered_join"]["one_to_one"])
                self.assertEqual(
                    summary["rows"], report["items"][item]["rows"]
                )
                self.assertIn("seed_string", summary["definition"])


class MainRunConditionTests(unittest.TestCase):
    def test_run_without_registered_rows_reports_the_missing_join(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run" / "semi-full"
            _build_main_run(root, registered=False)
            item = sm.DETERMINISTIC_STRESS
            result = _run(root, Path(directory) / "out", item)
            self.assertEqual(result["status"], "PASS")
            self.assertIsNone(result["registered_join"])
            self.assertEqual(len(result["not_available"]), 1)
            self.assertIn("registered", result["not_available"][0]["part"])
            self.assertEqual(result["rows"], len(SPLITS) * len(MODELS) * 21)

    def test_rows_that_do_not_join_fail_the_item(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run" / "full"
            _build_main_run(root)
            path = stage08.default_stage08_paths(root, PROTOCOL).stress_policies_path
            pd.read_parquet(path).iloc[1:].to_parquet(path, index=False)
            item = sm.DETERMINISTIC_STRESS
            result = _run(root, Path(directory) / "out", item)
            self.assertEqual(result["status"], "FAIL")
            self.assertIn("one-to-one", result["error"])
            self.assertEqual(result["registered_join"]["result_only_rows"], 1)

    def test_a_changed_prediction_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run" / "full"
            _build_main_run(root)
            path = (
                root / "setup" / "run" / "derived" / "stage06" / "predictions"
                / TASK / SPLITS[0].replace("::", "__") / "C3.parquet"
            )
            frame = pd.read_parquet(path)
            frame["y_score"] = 0.5
            frame.to_parquet(path, index=False)
            item = sm.DETERMINISTIC_STRESS
            with self.assertRaises(ConfigError):
                _run(root, Path(directory) / "out", item)

    def test_changed_evaluation_rows_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run" / "full"
            _build_main_run(root)
            path = root / "setup" / "run" / "manifests" / "stage04_mask_index.parquet"
            frame = pd.read_parquet(path)
            frame["row_id_sha256"] = "0" * 64
            frame.to_parquet(path, index=False)
            item = sm.DETERMINISTIC_STRESS
            with self.assertRaises(ConfigError):
                _run(root, Path(directory) / "out", item)


if __name__ == "__main__":
    unittest.main()
