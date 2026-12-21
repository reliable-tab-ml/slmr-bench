from __future__ import annotations

import contextlib
import io
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from slmr_bench import stage09
from slmr_bench.continuation import (
    OPTIONAL_UPSTREAM_MANIFEST_FILES,
    UPSTREAM_MANIFEST_FILES,
    _upstream_manifest_files,
)
from slmr_bench.generator_sensitivity import (
    ABSOLUTE_DISTORTION,
    ALL_MODELS,
    EXCESS_DISTORTION,
    GENERATOR_EXCLUDED,
    MODEL_SELECTION_REGRET,
    ROSTER_METRIC_COLUMNS,
    THRESHOLD_REGRET,
    correction_worse_rate,
    correction_worse_rate_statistics,
    end_to_end_action_harm,
    end_to_end_harm_statistics,
    generator_differences,
    generator_statistics,
    json_ready,
    population_estimates,
    realized_count_statistics,
    realized_label_counts,
    reduced_roster_ranking,
)
from slmr_bench.registries import MetricSpec
from slmr_bench.result_bundle import _eligible
from slmr_bench.stage05 import (
    GENERATOR_SENSITIVITY_MASK_SCOPE,
    PRIMARY_MASK_SCOPE,
    _frame_differences,
    _model_ranking_decision_rows,
    default_stage05_paths,
    generator_sensitivity_paths,
    run_stage05,
    select_generator_sensitivity_masks,
)


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "protocol"
TASK_ID = "A01-T1"
SPLIT_ID = "A01-T1::split_00"
MODEL_IDS = ("C1", "C2", "C5")
POLICIES = ("P1", "P2", "P3", "P4", "P5")
NON_FULL_BUDGETS = (0.2, 0.5)
REPEATS = 2
EVALUATION_ROWS = 90


def _mask_row(
    scope: str,
    generator: str,
    policy_id: str,
    budget: float,
    repeat: int,
    *,
    task_id: str = TASK_ID,
    split_id: str = SPLIT_ID,
    split_index: int = 0,
    row_count: int = EVALUATION_ROWS,
) -> dict[str, object]:
    return {
        "mask_id": f"{task_id}|{split_id}|{generator}|{policy_id}|{budget:g}|{repeat}",
        "mask_scope": scope,
        "task_id": task_id,
        "split_id": split_id,
        "split_index": split_index,
        "policy_id": policy_id,
        "budget": float(budget),
        "mask_repeat": int(repeat),
        "policy_score_generator": generator,
        "is_logical_alias": bool(budget == 1.0),
        "row_count": int(row_count),
    }


def _mask_index(
    *,
    task_id: str = TASK_ID,
    split_id: str = SPLIT_ID,
    split_index: int = 0,
    sensitivity_generator: str = "C5",
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for policy_id in POLICIES:
        for budget in (*NON_FULL_BUDGETS, 1.0):
            for repeat in range(REPEATS):
                rows.append(
                    _mask_row(
                        PRIMARY_MASK_SCOPE,
                        "C1",
                        policy_id,
                        budget,
                        repeat,
                        task_id=task_id,
                        split_id=split_id,
                        split_index=split_index,
                    )
                )
    for policy_id in POLICIES[1:]:
        for budget in NON_FULL_BUDGETS:
            for repeat in range(REPEATS):
                rows.append(
                    _mask_row(
                        GENERATOR_SENSITIVITY_MASK_SCOPE,
                        sensitivity_generator,
                        policy_id,
                        budget,
                        repeat,
                        task_id=task_id,
                        split_id=split_id,
                        split_index=split_index,
                    )
                )
    return pd.DataFrame(rows)


class MaskSelectionTests(unittest.TestCase):
    def test_selection_is_second_generator_plus_shared_random_policy(self) -> None:
        index = pd.concat(
            [
                _mask_index(),
                _mask_index(split_id="A01-T1::split_01", split_index=1),
            ],
            ignore_index=True,
        )
        selected = select_generator_sensitivity_masks(index)
        per_split = len(POLICIES[1:]) * len(NON_FULL_BUDGETS) * REPEATS + len(NON_FULL_BUDGETS) * REPEATS
        self.assertEqual(len(selected), 2 * per_split)
        self.assertEqual(set(selected["budget"]), set(NON_FULL_BUDGETS))
        shared = selected[selected["policy_id"] == "P1"]
        self.assertEqual(set(shared["mask_scope"]), {PRIMARY_MASK_SCOPE})
        self.assertEqual(set(shared["policy_score_generator"]), {"C1"})
        targeted = selected[selected["policy_id"] != "P1"]
        self.assertEqual(set(targeted["mask_scope"]), {GENERATOR_SENSITIVITY_MASK_SCOPE})
        self.assertEqual(set(targeted["policy_score_generator"]), {"C5"})
        self.assertEqual(selected["mask_id"].nunique(), len(selected))
        # Within a split the shared random policy comes first, as the metric
        # computation needs it before the masks compared with it.
        first_split = selected[selected["split_id"] == SPLIT_ID]
        self.assertEqual(list(first_split["policy_id"].iloc[:4]), ["P1"] * 4)
        self.assertEqual(
            list(selected["split_index"]),
            sorted(selected["split_index"]),
        )

    def test_selection_follows_the_given_task_splits(self) -> None:
        index = pd.concat(
            [
                _mask_index(),
                _mask_index(split_id="A01-T1::split_01", split_index=1),
            ],
            ignore_index=True,
        )
        selected = select_generator_sensitivity_masks(
            index, [(TASK_ID, "A01-T1::split_01")]
        )
        self.assertEqual(set(selected["split_id"]), {"A01-T1::split_01"})
        self.assertEqual(len(selected), 20)
        self.assertEqual(len(select_generator_sensitivity_masks(index, [])), 0)

    def test_random_policy_is_shared_only_where_the_second_generator_has_masks(self) -> None:
        index = _mask_index()
        without = index[index["mask_scope"] == PRIMARY_MASK_SCOPE]
        self.assertEqual(len(select_generator_sensitivity_masks(without)), 0)
        one_budget = index[
            (index["mask_scope"] == PRIMARY_MASK_SCOPE) | (index["budget"] == 0.5)
        ]
        selected = select_generator_sensitivity_masks(one_budget)
        self.assertEqual(set(selected["budget"]), {0.5})
        self.assertEqual(int((selected["policy_id"] == "P1").sum()), REPEATS)

    def test_other_generators_in_the_scope_are_not_selected(self) -> None:
        index = _mask_index(sensitivity_generator="C7")
        self.assertEqual(len(select_generator_sensitivity_masks(index)), 0)


class FrameDifferenceTests(unittest.TestCase):
    def test_counts_numeric_categorical_and_null_differences(self) -> None:
        left = pd.DataFrame(
            {
                "value": [1.0, 2.0, np.nan, 4.0],
                "label": ["a", "b", None, "d"],
                "flag": [True, False, True, False],
            }
        )
        same = _frame_differences(left, left.copy())
        self.assertEqual(
            (same["null_mismatches"], same["numeric_mismatches"], same["categorical_mismatches"]),
            (0, 0, 0),
        )
        right = left.copy()
        right.loc[0, "value"] = 1.0 + 1.0e-14
        right.loc[1, "value"] = 2.5
        right.loc[2, "value"] = 3.0
        right.loc[3, "label"] = "x"
        right.loc[0, "flag"] = False
        changed = _frame_differences(left, right)
        self.assertEqual(changed["numeric_mismatches"], 2)
        self.assertEqual(changed["null_mismatches"], 1)
        self.assertEqual(changed["categorical_mismatches"], 1)
        self.assertAlmostEqual(changed["max_absolute_difference"], 1.0)
        self.assertFalse(_frame_differences(left, left[["value", "label"]])["columns_equal"])


class Stage05GeneratorSensitivityTests(unittest.TestCase):
    """Run Stage 05 on a small synthetic task-split with both mask scopes."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name) / "run"
        cls.index = _mask_index()
        cls._write_inputs(cls.root, cls.index)
        cls.primary_masks = int((cls.index["mask_scope"] == PRIMARY_MASK_SCOPE).sum())
        with contextlib.redirect_stderr(io.StringIO()):
            cls.result = run_stage05(cls.root, PROTOCOL, max_masks=cls.primary_masks)
        cls.paths = default_stage05_paths(cls.root, PROTOCOL)
        cls.sensitivity_paths = generator_sensitivity_paths(cls.paths)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    @staticmethod
    def _write_inputs(root: Path, index: pd.DataFrame) -> None:
        rng = np.random.default_rng(20260719)
        paths = default_stage05_paths(root, PROTOCOL)
        safe_split = SPLIT_ID.replace("::", "__")
        rows = {"train": 40, "validation": 60, "evaluation": EVALUATION_ROWS}
        targets: dict[str, np.ndarray] = {}
        for partition, count in rows.items():
            target = (rng.random(count) < 0.35).astype(int)
            target[:4] = [1, 0, 1, 0]
            targets[partition] = target
            frame = pd.DataFrame(
                {
                    "row_id": [f"{partition}-{position}" for position in range(count)],
                    "severity": target,
                }
            )
            path = paths.partition_root / TASK_ID / safe_split / f"{partition}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(path, index=False)
        for model_id in MODEL_IDS:
            for partition, base in (
                ("evaluation", paths.prediction_root),
                ("validation", paths.validation_prediction_root),
            ):
                target = targets[partition]
                score = np.clip(0.25 + 0.4 * target + rng.normal(0.0, 0.25, len(target)), 0.0, 1.0)
                frame = pd.DataFrame(
                    {
                        "row_id": [f"{partition}-{position}" for position in range(len(target))],
                        "y_score": score,
                    }
                )
                path = base / TASK_ID / safe_split / f"{model_id}.parquet"
                path.parent.mkdir(parents=True, exist_ok=True)
                frame.to_parquet(path, index=False)
        bundle_rows = []
        for record in index.to_dict("records"):
            if record["is_logical_alias"]:
                continue
            selected = rng.random(EVALUATION_ROWS) < float(record["budget"])
            selected[:2] = True
            bundle_rows.append(
                {
                    "mask_id": record["mask_id"],
                    "mask_bits_little": np.packbits(selected, bitorder="little").tobytes(),
                }
            )
        mask_bundle = paths.mask_bundle_root / f"{TASK_ID}.parquet"
        propensity_bundle = paths.propensity_bundle_root / f"{TASK_ID}.parquet"
        mask_bundle.parent.mkdir(parents=True, exist_ok=True)
        propensity_bundle.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(bundle_rows).to_parquet(mask_bundle, index=False)
        pd.DataFrame({"propensity_id": ["fixture"]}).to_parquet(propensity_bundle, index=False)
        manifest_root = paths.stage03_manifest_path.parent
        manifest_root.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"model_id": list(MODEL_IDS)}).to_parquet(
            paths.stage03_manifest_path, index=False
        )
        index.to_parquet(paths.stage04_mask_index_path, index=False)
        pd.DataFrame(
            {
                "task_id": [TASK_ID],
                "mask_bundle_path": [mask_bundle.relative_to(root).as_posix()],
            }
        ).to_parquet(paths.stage04_mask_bundle_manifest_path, index=False)
        pd.DataFrame(
            {
                "task_id": [TASK_ID],
                "propensity_bundle_path": [propensity_bundle.relative_to(root).as_posix()],
            }
        ).to_parquet(paths.stage04_propensity_bundle_manifest_path, index=False)

    def _frames(self, sensitivity: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
        paths = self.sensitivity_paths if sensitivity else self.paths
        metric_manifest = pd.read_parquet(paths.metric_manifest_path)
        decision_manifest = pd.read_parquet(paths.decision_manifest_path)
        return (
            pd.read_parquet(self.root / metric_manifest["metric_path"].iloc[0]),
            pd.read_parquet(self.root / decision_manifest["decision_path"].iloc[0]),
        )

    def test_stage_passes_and_reports_the_sensitivity_run_under_its_own_key(self) -> None:
        self.assertEqual(self.result["stage05_status"], "PASS")
        self.assertEqual(self.result["blockers"], [])
        report = self.result["generator_sensitivity"]
        self.assertEqual(report["status"], "PASS")
        self.assertTrue(all(report["checks"].values()))
        self.assertEqual(report["counts"]["sensitivity_mask_rows"], 16)
        self.assertEqual(report["counts"]["shared_random_policy_mask_rows"], 4)
        self.assertEqual(report["counts"]["model_mask_cells"], 20 * len(MODEL_IDS))
        self.assertEqual(report["counts"]["metric_rows"], 20 * len(MODEL_IDS) * 17)
        self.assertEqual(report["counts"]["random_pairing_missing"], 0)
        for table in ("metric", "decision"):
            identity = report["shared_random_policy_identity"][table]
            self.assertEqual(identity["shared_masks"], 4)
            self.assertEqual(identity["mismatches"], 0)
            self.assertGreater(identity["rows_compared"], 0)
        stored = json.loads(self.paths.verification_path.read_text(encoding="utf-8"))
        self.assertEqual(stored["generator_sensitivity"]["status"], "PASS")

    def test_primary_outputs_hold_primary_masks_only(self) -> None:
        metric, decision = self._frames(sensitivity=False)
        self.assertEqual(set(metric["mask_scope"]), {PRIMARY_MASK_SCOPE})
        self.assertEqual(set(decision["mask_scope"]), {PRIMARY_MASK_SCOPE})
        self.assertEqual(len(metric), self.primary_masks * len(MODEL_IDS) * 17)
        self.assertEqual(self.result["counts"]["primary_mask_rows"], self.primary_masks)
        self.assertEqual(self.result["counts"]["metric_rows"], len(metric))
        self.assertNotIn("sensitivity_mask_rows", self.result["counts"])
        primary_manifest = pd.read_parquet(self.paths.metric_manifest_path)
        self.assertEqual(len(primary_manifest), 1)
        self.assertNotIn("generator_sensitivity", str(primary_manifest["metric_path"].iloc[0]))

    def test_sensitivity_outputs_are_separate_files_with_both_scopes(self) -> None:
        metric, decision = self._frames(sensitivity=True)
        manifest = pd.read_parquet(self.sensitivity_paths.metric_manifest_path)
        self.assertIn("generator_sensitivity", Path(manifest["metric_path"].iloc[0]).parts)
        self.assertEqual(set(metric["policy_id"]), set(POLICIES))
        self.assertEqual(set(metric["budget"]), set(NON_FULL_BUDGETS))
        shared = metric[metric["policy_id"] == "P1"]
        self.assertEqual(set(shared["mask_scope"]), {PRIMARY_MASK_SCOPE})
        self.assertEqual(set(shared["policy_score_generator"]), {"C1"})
        targeted = metric[metric["policy_id"] != "P1"]
        self.assertEqual(set(targeted["mask_scope"]), {GENERATOR_SENSITIVITY_MASK_SCOPE})
        self.assertEqual(set(targeted["policy_score_generator"]), {"C5"})
        self.assertEqual(len(decision), 20 * (2 + 4 * len(MODEL_IDS)))

    def test_excess_uses_the_shared_random_policy_mask_of_the_same_draw(self) -> None:
        metric, _ = self._frames(sensitivity=True)
        keys = ["budget", "mask_repeat", "model_id", "metric_id"]
        random_rows = metric[metric["policy_id"] == "P1"][[*keys, "absolute_distortion"]].rename(
            columns={"absolute_distortion": "random_absolute_distortion"}
        )
        joined = metric[metric["policy_id"] != "P1"].merge(
            random_rows, on=keys, how="left", validate="many_to_one"
        )
        defined = joined["same_budget_random_excess_distortion"].notna()
        self.assertTrue(bool(defined.any()))
        np.testing.assert_allclose(
            joined.loc[defined, "same_budget_random_excess_distortion"].to_numpy(),
            (
                joined.loc[defined, "absolute_distortion"]
                - joined.loc[defined, "random_absolute_distortion"]
            ).to_numpy(),
            rtol=0.0,
            atol=1.0e-15,
        )

    def test_split_units_take_the_second_generator_only_when_asked(self) -> None:
        task_to_family, task_to_role, _ = stage09._dataset_maps(PROTOCOL)
        family_config = stage09._family_aggregation_config(PROTOCOL)
        metrics = stage09._primary_metrics(PROTOCOL)
        log_path = self.root / "setup" / "run" / "logs" / "test_units.log"
        manifest = pd.read_parquet(self.sensitivity_paths.metric_manifest_path)
        arguments = (self.root, manifest, task_to_family, task_to_role, family_config, metrics, log_path)
        default = stage09._metric_split_units(*arguments)
        self.assertEqual(set(default["policy_id"]), {"P1"})
        both = stage09._metric_split_units(
            *arguments,
            mask_scopes=(PRIMARY_MASK_SCOPE, GENERATOR_SENSITIVITY_MASK_SCOPE),
        )
        self.assertEqual(set(both["policy_id"]), set(POLICIES))
        primary_manifest = pd.read_parquet(self.paths.metric_manifest_path)
        primary_arguments = (self.root, primary_manifest, *arguments[2:])
        pd.testing.assert_frame_equal(
            stage09._metric_split_units(*primary_arguments),
            stage09._metric_split_units(*primary_arguments, mask_scopes=(PRIMARY_MASK_SCOPE,)),
        )

    def test_split_units_without_a_model_match_a_direct_computation(self) -> None:
        task_to_family, task_to_role, _ = stage09._dataset_maps(PROTOCOL)
        family_config = stage09._family_aggregation_config(PROTOCOL)
        metrics = stage09._primary_metrics(PROTOCOL)
        log_path = self.root / "setup" / "run" / "logs" / "test_units.log"
        metric_manifest = pd.read_parquet(self.sensitivity_paths.metric_manifest_path)
        decision_manifest = pd.read_parquet(self.sensitivity_paths.decision_manifest_path)
        scopes = (PRIMARY_MASK_SCOPE, GENERATOR_SENSITIVITY_MASK_SCOPE)
        metric_units = stage09._metric_split_units(
            self.root, metric_manifest, task_to_family, task_to_role, family_config,
            metrics, log_path, mask_scopes=scopes, excluded_model_id="C5",
        )
        decision_units = stage09._decision_split_units(
            self.root, decision_manifest, metric_manifest, task_to_family, task_to_role,
            family_config, log_path, mask_scopes=scopes, excluded_model_id="C5",
        )
        metric, decision = self._frames(sensitivity=True)
        kept = metric[metric["model_id"] != "C5"]

        # Absolute distortion: mean over the remaining models, then over draws.
        auprc = kept[kept["metric_id"] == "auprc"]
        expected_distortion = (
            auprc.groupby(["policy_id", "budget", "mask_repeat"])["absolute_distortion"]
            .mean()
            .groupby(["policy_id", "budget"])
            .mean()
        )
        actual_distortion = metric_units[
            (metric_units["endpoint_id"] == ABSOLUTE_DISTORTION)
            & (metric_units["metric_id"] == "auprc")
        ].set_index(["policy_id", "budget"])["split_effect"]
        pd.testing.assert_series_equal(
            actual_distortion.sort_index(),
            expected_distortion.sort_index(),
            check_names=False,
            rtol=0.0,
            atol=1.0e-12,
        )

        # Model-selection regret: winner among the remaining models by
        # observed AUPRC, scored by the reference AUPRC.
        remaining = [model_id for model_id in MODEL_IDS if model_id != "C5"]
        regrets: dict[tuple[str, float], list[float]] = {}
        for (policy_id, budget, _), rows in auprc.groupby(["policy_id", "budget", "mask_repeat"]):
            rows = rows.set_index("model_id").loc[remaining]
            reference = rows["reference_metric_value"].to_numpy(dtype=float)
            observed = np.where(
                rows["observed_metric_valid"].to_numpy(dtype=bool),
                rows["observed_metric_value"].to_numpy(dtype=float),
                -np.inf,
            )
            regret = (
                np.nan
                if not np.isfinite(observed).any()
                else float(reference.max() - reference[int(np.argmax(observed))])
            )
            regrets.setdefault((policy_id, float(budget)), []).append(regret)
        actual_regret = decision_units[
            decision_units["endpoint_id"] == MODEL_SELECTION_REGRET
        ].set_index(["policy_id", "budget"])["split_effect"]
        for key, values in regrets.items():
            expected = np.nanmean(values) if np.isfinite(values).any() else np.nan
            if np.isnan(expected):
                self.assertTrue(np.isnan(actual_regret.loc[key]))
            else:
                self.assertAlmostEqual(actual_regret.loc[key], expected, places=12)

        # Threshold regret: mean over the remaining models' threshold rows.
        threshold = decision[
            (decision["decision_type"] == "classification_threshold")
            & (decision["cost_ratio"] == 10)
            & (decision["model_id"] != "C5")
        ]
        expected_threshold = (
            threshold.groupby(["policy_id", "budget", "mask_repeat"])["classification_threshold_regret"]
            .mean()
            .groupby(["policy_id", "budget"])
            .mean()
        )
        actual_threshold = decision_units[
            decision_units["endpoint_id"] == THRESHOLD_REGRET
        ].set_index(["policy_id", "budget"])["split_effect"]
        pd.testing.assert_series_equal(
            actual_threshold.sort_index(),
            expected_threshold.sort_index(),
            check_names=False,
            rtol=0.0,
            atol=1.0e-12,
        )

    def test_missing_second_generator_masks_block_the_stage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            shutil.copytree(self.root, root)
            paths = default_stage05_paths(root, PROTOCOL)
            index = pd.read_parquet(paths.stage04_mask_index_path)
            index = index[
                (index["mask_scope"] == PRIMARY_MASK_SCOPE) & (index["budget"] == 1.0)
            ]
            index.to_parquet(paths.stage04_mask_index_path, index=False)
            with contextlib.redirect_stderr(io.StringIO()):
                result = run_stage05(root, PROTOCOL, max_masks=len(index))
            self.assertEqual(result["stage05_status"], "BLOCKED")
            self.assertIn(
                "generator_sensitivity:sensitivity_masks_present",
                result["blockers"],
            )
            self.assertEqual(result["generator_sensitivity"]["counts"]["mask_rows"], 0)
            # The primary checks all pass.
            self.assertTrue(all(result["checks"].values()))
            self.assertEqual(
                len(pd.read_parquet(generator_sensitivity_paths(paths).metric_manifest_path)),
                0,
            )


class ReducedRosterRankingTests(unittest.TestCase):
    MODELS = ("C1", "C2", "C3", "C4")
    SPEC = MetricSpec(
        metric_id="auprc",
        family="ranking",
        direction="higher",
        valid_range="unspecified",
        undefined_if=None,
    )
    REFERENCE = {"C1": 0.90, "C2": 0.80, "C3": 0.80, "C4": 0.60}
    # mask -> model -> (observed value, valid)
    OBSERVED = {
        "m-excluded-wins": {"C1": (0.95, True), "C2": (0.40, True), "C3": (0.70, True), "C4": (0.75, True)},
        "m-tie": {"C1": (0.10, True), "C2": (0.50, True), "C3": (0.50, True), "C4": (0.20, True)},
        "m-partly-invalid": {"C1": (0.30, True), "C2": (np.nan, False), "C3": (0.20, True), "C4": (0.90, True)},
        "m-only-excluded-valid": {"C1": (0.30, True), "C2": (np.nan, False), "C3": (np.nan, False), "C4": (np.nan, False)},
    }

    def _metric_rows(self) -> pd.DataFrame:
        rows = []
        for mask_id, by_model in self.OBSERVED.items():
            for model_id, (value, valid) in by_model.items():
                rows.append(
                    {
                        "mask_id": mask_id,
                        "model_id": model_id,
                        "metric_id": "auprc",
                        "metric_family": "ranking",
                        "metric_direction": "higher",
                        "reference_metric_value": self.REFERENCE[model_id],
                        "reference_metric_valid": True,
                        "observed_metric_value": value,
                        "observed_metric_valid": valid,
                    }
                )
        return pd.DataFrame(rows)[list(ROSTER_METRIC_COLUMNS)]

    def _decision(self, mask_id: str, models: tuple[str, ...]) -> dict[str, object]:
        reference = {
            model_id: {"auprc": {"value": self.REFERENCE[model_id], "valid": True}}
            for model_id in models
        }
        observed = {
            model_id: {
                "auprc": {
                    "value": self.OBSERVED[mask_id][model_id][0],
                    "valid": self.OBSERVED[mask_id][model_id][1],
                }
            }
            for model_id in models
        }
        return _model_ranking_decision_rows(
            {"mask_id": mask_id},
            list(models),
            reference,
            observed,
            "auprc",
            {"auprc": self.SPEC},
            "primary",
        )[0]

    def test_regret_equals_the_stage05_ranking_on_the_reduced_roster(self) -> None:
        full = pd.DataFrame([self._decision(mask_id, self.MODELS) for mask_id in self.OBSERVED])
        metric_rows = self._metric_rows()
        reduced = reduced_roster_ranking(full, metric_rows[metric_rows["model_id"] != "C1"])
        remaining = tuple(model_id for model_id in self.MODELS if model_id != "C1")
        for position, mask_id in enumerate(self.OBSERVED):
            expected = self._decision(mask_id, remaining)
            actual = reduced.iloc[position]
            if expected["model_selection_regret"] is None:
                self.assertTrue(math.isnan(actual["model_selection_regret"]))
            else:
                self.assertEqual(actual["model_selection_regret"], expected["model_selection_regret"])
            if expected["undefined_reason"] is None:
                self.assertTrue(pd.isna(actual["undefined_reason"]))
            else:
                self.assertEqual(actual["undefined_reason"], expected["undefined_reason"])
        by_mask = reduced.set_index("mask_id")["model_selection_regret"]
        # Without C1 the reference winner is C2 (tie with C3 broken by model id).
        self.assertAlmostEqual(by_mask["m-excluded-wins"], 0.80 - 0.60)
        self.assertAlmostEqual(by_mask["m-tie"], 0.0)
        self.assertAlmostEqual(by_mask["m-partly-invalid"], 0.80 - 0.60)
        self.assertTrue(math.isnan(by_mask["m-only-excluded-valid"]))
        # The full-roster rows are not modified in place.
        self.assertAlmostEqual(
            full.set_index("mask_id").loc["m-excluded-wins", "model_selection_regret"], 0.0
        )

    def test_full_roster_metrics_reproduce_the_full_roster_decision(self) -> None:
        full = pd.DataFrame([self._decision(mask_id, self.MODELS) for mask_id in self.OBSERVED])
        again = reduced_roster_ranking(full, self._metric_rows())
        np.testing.assert_array_equal(
            again["model_selection_regret"].to_numpy(dtype=float),
            pd.to_numeric(full["model_selection_regret"]).to_numpy(dtype=float),
        )

    def test_masks_without_metric_rows_are_not_evaluable(self) -> None:
        full = pd.DataFrame([self._decision("m-tie", self.MODELS)])
        full["mask_id"] = "unknown-mask"
        reduced = reduced_roster_ranking(full, self._metric_rows())
        self.assertTrue(math.isnan(reduced["model_selection_regret"].iloc[0]))
        self.assertEqual(reduced["undefined_reason"].iloc[0], "no_valid_model_ranking")
        empty = reduced_roster_ranking(full.iloc[0:0], self._metric_rows())
        self.assertEqual(len(empty), 0)


def _family_rows(values: dict[tuple[str, str, str, str, str, float], dict[str, float]]) -> pd.DataFrame:
    """values: (generator, roster, endpoint, metric, policy, budget) -> family -> effect."""

    rows = []
    for (generator, roster, endpoint_id, metric_id, policy_id, budget), by_family in values.items():
        for family_id, effect in by_family.items():
            rows.append(
                {
                    "family_id": family_id,
                    "task_role_group": "primary",
                    "policy_score_generator": generator,
                    "model_roster": roster,
                    "excluded_model_id": None if roster == ALL_MODELS else generator,
                    "endpoint_id": endpoint_id,
                    "metric_id": metric_id,
                    "policy_id": policy_id,
                    "budget": budget,
                    "family_effect": effect,
                }
            )
    return pd.DataFrame(rows)


class PopulationEstimateTests(unittest.TestCase):
    def test_equal_family_mean_and_direction_counts(self) -> None:
        key = ("C1", ALL_MODELS, EXCESS_DISTORTION, "auprc", "P2", 0.1)
        family = _family_rows({key: {"A01": 0.3, "A02": -0.1, "M01": np.nan, "M09": 0.0, "Z99": 5.0}})
        sensitivity_role = family.iloc[[0]].copy()
        sensitivity_role["task_role_group"] = "sensitivity"
        sensitivity_role["family_effect"] = 100.0
        family = pd.concat([family, sensitivity_role], ignore_index=True)
        out = population_estimates(family, "benchmark_wide_primary", ["A01", "A02", "M01", "M09"])
        self.assertEqual(len(out), 1)
        row = out.iloc[0]
        self.assertEqual(row["family_n"], 3)
        self.assertEqual(row["eligible_family_n"], 4)
        self.assertAlmostEqual(row["mean"], (0.3 - 0.1 + 0.0) / 3)
        self.assertEqual(
            (row["positive_family_n"], row["negative_family_n"], row["zero_family_n"]),
            (1, 1, 1),
        )
        self.assertEqual(row["population_id"], "benchmark_wide_primary")

    def test_paired_generator_differences(self) -> None:
        base = (ALL_MODELS, ABSOLUTE_DISTORTION, "auprc", "P2", 0.1)
        family = _family_rows(
            {
                ("C1", *base): {"A01": 0.20, "A02": 0.10, "M01": 0.30},
                ("C5", *base): {"A01": 0.10, "A02": 0.10, "M01": np.nan},
            }
        )
        out = generator_differences(family, "benchmark_wide_primary", ["A01", "A02", "M01"], "C1", "C5")
        self.assertEqual(len(out), 1)
        row = out.iloc[0]
        self.assertEqual(row["family_n"], 2)
        self.assertAlmostEqual(row["primary_generator_mean"], 0.15)
        self.assertAlmostEqual(row["sensitivity_generator_mean"], 0.10)
        self.assertAlmostEqual(row["difference"], -0.05)
        self.assertAlmostEqual(row["family_fraction_lower"], 0.5)
        self.assertAlmostEqual(row["family_fraction_equal"], 0.5)
        self.assertAlmostEqual(row["max_absolute_family_difference"], 0.10)

    def test_empty_inputs_give_empty_tables(self) -> None:
        key = ("C1", ALL_MODELS, ABSOLUTE_DISTORTION, "auprc", "P2", 0.1)
        family = _family_rows({key: {"A01": 0.2}})
        outside = population_estimates(family, "benchmark_wide_primary", ["M01"])
        self.assertEqual(len(outside), 0)
        self.assertIn("mean", outside.columns)
        differences = generator_differences(family, "benchmark_wide_primary", ["M01"], "C1", "C5")
        self.assertEqual(len(differences), 0)
        self.assertIn("difference", differences.columns)
        one_generator = generator_differences(family, "benchmark_wide_primary", ["A01"], "C1", "C5")
        self.assertEqual(len(one_generator), 0)
        masks = pd.DataFrame(
            columns=[
                "mask_id", "task_id", "split_id", "policy_id", "budget",
                "selected_n", "observed_positive_n", "row_count",
            ]
        )
        family_counts, population_counts = realized_label_counts(masks, {}, set(), ["A01"])
        self.assertEqual((len(family_counts), len(population_counts)), (0, 0))
        self.assertEqual(realized_count_statistics(population_counts)["by_policy"], {})


class GeneratorStatisticsTests(unittest.TestCase):
    BUDGETS = (0.02, 0.05, 0.1, 0.2)

    def _population(self) -> pd.DataFrame:
        values: dict[tuple[str, str, str, str, str, float], dict[str, float]] = {}
        # Absolute distortion decreases with budget except P4 of generator C5.
        distortion = {"P1": 0.10, "P2": 0.40, "P3": 0.30, "P4": 0.20, "P5": 0.15}
        # Regret order at every budget is the reverse of the distortion order.
        regret = {"P1": 0.09, "P2": 0.01, "P3": 0.02, "P4": 0.03, "P5": 0.04}
        for generator in ("C1", "C5"):
            for roster, shift in ((ALL_MODELS, 0.0), (GENERATOR_EXCLUDED, 0.01)):
                for step, budget in enumerate(self.BUDGETS):
                    for policy_id in ("P1", "P2", "P3", "P4", "P5"):
                        level = distortion[policy_id] / (step + 1)
                        if generator == "C5" and policy_id == "P4" and budget == 0.2:
                            level = 1.0
                        targeted_shift = shift if policy_id != "P1" else 0.0
                        values[(generator, roster, ABSOLUTE_DISTORTION, "auprc", policy_id, budget)] = {
                            "A01": level + targeted_shift,
                            "A02": level + targeted_shift,
                        }
                        values[(generator, roster, MODEL_SELECTION_REGRET, "auprc", policy_id, budget)] = {
                            "A01": regret[policy_id] - 2 * targeted_shift / 10,
                            "A02": regret[policy_id] - 2 * targeted_shift / 10,
                        }
                        values[(generator, roster, THRESHOLD_REGRET, "cost_utility_10", policy_id, budget)] = {
                            "A01": 0.1 + step * 0.01,
                            "A02": 0.1 + step * 0.01,
                        }
                        excess = 0.0 if policy_id == "P1" else 0.02 * (step + 1)
                        values[(generator, roster, EXCESS_DISTORTION, "auprc", policy_id, budget)] = {
                            "A01": excess + 0.5,
                            "A02": excess - 0.5 if generator == "C1" else excess + 0.5,
                        }
        return population_estimates(_family_rows(values), "benchmark_wide_primary", ["A01", "A02"])

    def test_statistics_follow_their_definitions(self) -> None:
        statistics = generator_statistics(self._population(), ("C1", "C5"))
        self.assertEqual(statistics["model_rosters"], [ALL_MODELS, GENERATOR_EXCLUDED])
        self.assertAlmostEqual(
            statistics["absolute_distortion_auprc"][ALL_MODELS]["C1"]["0.1"]["P2"], 0.40 / 3
        )
        decreasing = statistics["absolute_distortion_auprc_decreases_with_budget"]
        self.assertTrue(all(decreasing["by_generator"]["C1"].values()))
        self.assertFalse(decreasing["by_generator"]["C5"]["P4"])
        self.assertFalse(decreasing["all"])
        heterogeneity = statistics["excess_distortion_auprc_family_sign_heterogeneity"]
        self.assertEqual(heterogeneity["C1"]["cells"], 4 * len(self.BUDGETS))
        self.assertEqual(
            heterogeneity["C1"]["cells_with_positive_and_negative_family_effects"],
            4 * len(self.BUDGETS),
        )
        self.assertEqual(heterogeneity["C5"]["cells_with_positive_and_negative_family_effects"], 0)
        correlation = statistics["rank_correlation_distortion_vs_model_selection_regret"]
        self.assertAlmostEqual(correlation[ALL_MODELS]["C1"], -1.0)
        largest = statistics["largest_policy_at_headline_budget"][ALL_MODELS]["C1"]
        self.assertEqual(largest, {"absolute_distortion": "P2", "model_selection_regret": "P5"})
        differing = statistics["budgets_where_largest_distortion_and_largest_regret_policies_differ"]
        self.assertEqual(differing[ALL_MODELS]["C1"]["budgets_with_different_policies"], len(self.BUDGETS))
        self.assertEqual(differing[ALL_MODELS]["C1"]["budgets"], len(self.BUDGETS))
        # For generator C5 the planted value makes P4 the largest at budget 0.2.
        detail = {item["budget"]: item for item in differing[ALL_MODELS]["C5"]["detail"]}
        self.assertEqual(detail[0.2]["largest_absolute_distortion_policy"], "P4")
        exclusion = statistics["generator_exclusion_change_targeted_policies"]["C1"]
        self.assertEqual(exclusion["absolute_distortion_auprc"]["cells"], 4 * len(self.BUDGETS))
        self.assertAlmostEqual(exclusion["absolute_distortion_auprc"]["mean_absolute_change"], 0.01)
        self.assertAlmostEqual(exclusion["model_selection_regret_auprc"]["mean_absolute_change"], 0.002)
        self.assertAlmostEqual(exclusion["model_selection_regret_auprc"]["mean_signed_change"], -0.002)
        maximum = statistics["maximum_population_excess_distortion_auprc"]["C5"]
        # Budgets below the range start are left out; the largest is at 0.2.
        self.assertAlmostEqual(maximum["value"], 0.02 * 4 + 0.5)
        self.assertEqual(maximum["budget"], 0.2)
        threshold_range = statistics["threshold_regret_cost_ratio_10_headline_range"]["C1"]
        self.assertAlmostEqual(threshold_range["min"], 0.12)
        self.assertAlmostEqual(threshold_range["max"], 0.12)
        json.dumps(statistics, allow_nan=False)

    def test_single_roster_and_empty_input_do_not_fail(self) -> None:
        population = self._population()
        only_full = population[population["model_roster"] == ALL_MODELS]
        statistics = generator_statistics(only_full, ("C1", "C5"))
        self.assertEqual(statistics["generator_exclusion_change_targeted_policies"], {})
        empty = generator_statistics(population.iloc[0:0], ("C1", "C5"))
        self.assertEqual(empty["model_rosters"], [])
        json.dumps(empty, allow_nan=False)


class RealizedCountTests(unittest.TestCase):
    def test_hierarchy_split_task_family_population(self) -> None:
        rows = []

        def add(task_id: str, split_id: str, policy_id: str, selected: list[int], positives: list[int]) -> None:
            for repeat, (n_obs, n_pos) in enumerate(zip(selected, positives)):
                rows.append(
                    {
                        "mask_id": f"{task_id}|{split_id}|{policy_id}|{repeat}",
                        "task_id": task_id,
                        "split_id": split_id,
                        "policy_id": policy_id,
                        "budget": 0.1,
                        "selected_n": n_obs,
                        "observed_positive_n": n_pos,
                        "row_count": 100,
                    }
                )

        add("M07-T1", "s0", "P1", [10, 12], [0, 2])
        add("M07-T1", "s1", "P1", [8, 8], [1, 1])
        add("M07-T2", "s0", "P1", [20, 24], [4, 6])
        add("A01-T1", "s0", "P1", [10, 10], [5, 5])
        add("A01-T1", "s0", "P2", [10, 14], [6, 8])
        add("M04-T1", "s0", "P1", [1000, 1000], [9, 9])
        masks = pd.DataFrame(rows)
        task_to_family = {"M07-T1": "M07", "M07-T2": "M07", "A01-T1": "A01", "M04-T1": "M04"}
        family, population = realized_label_counts(
            masks,
            task_to_family,
            {"M07-T1", "M07-T2", "A01-T1"},
            ["M07", "A01", "M04"],
        )
        self.assertEqual(set(family["family_id"]), {"M07", "A01"})
        m07 = family[(family["family_id"] == "M07") & (family["policy_id"] == "P1")].iloc[0]
        # Task T1: splits (11, 8) -> 9.5; task T2: 22; family: 15.75.
        self.assertAlmostEqual(m07["mean_n_obs"], (9.5 + 22.0) / 2)
        sd_t1 = (np.std([10, 12], ddof=1) + 0.0) / 2
        sd_t2 = np.std([20, 24], ddof=1)
        self.assertAlmostEqual(m07["sd_n_obs"], (sd_t1 + sd_t2) / 2)
        self.assertAlmostEqual(m07["zero_positive_frequency"], ((0.5 + 0.0) / 2 + 0.0) / 2)
        self.assertEqual((m07["min_n_pos"], m07["max_n_pos"], m07["raw_draw_n"]), (0, 6, 6))
        p1 = population[population["policy_id"] == "P1"].iloc[0]
        self.assertEqual(p1["family_n"], 2)
        self.assertAlmostEqual(p1["mean_n_obs"], (15.75 + 10.0) / 2)
        p2 = population[population["policy_id"] == "P2"].iloc[0]
        self.assertEqual(p2["family_n"], 1)
        self.assertAlmostEqual(p2["mean_n_pos"], 7.0)
        self.assertAlmostEqual(p2["mean_n_pos_minus_random_policy"], 7.0 - p1["mean_n_pos"])
        statistics = realized_count_statistics(population)
        self.assertAlmostEqual(statistics["by_policy"]["P2"]["mean_n_obs"], 12.0)
        self.assertAlmostEqual(statistics["range_over_policies"]["mean_n_obs"]["max"], 12.875)
        json.dumps(statistics, allow_nan=False)


class EndToEndHarmTests(unittest.TestCase):
    def test_rates_and_magnitudes_by_source_and_policy_group(self) -> None:
        rows = []

        def add(source: str, action: str, policy_id: str, cost_ratio: float, change: float | None) -> None:
            rows.append(
                {
                    "dataset_id": "M02-T1",
                    "action_source": source,
                    "action_type": action,
                    "policy_id": policy_id,
                    "cost_ratio": cost_ratio,
                    "utility_change": change,
                }
            )

        add("baseline_no_action", "no_action", "P1", 10.0, 0.0)
        add("selective_observed", "threshold_only", "P1", 10.0, -0.02)
        add("selective_observed", "threshold_only", "P2", 10.0, -0.04)
        add("selective_observed", "model_only", "P2", 10.0, 0.03)
        add("selective_observed", "model_only", "P3", 1.0, 0.0)
        add("full_W1_oracle", "threshold_only", "P2", 10.0, 0.05)
        add("full_W1_oracle", "threshold_only", "P2", 1.0, -0.01)
        rows.append(
            {
                "dataset_id": "M06-T1",
                "action_source": None,
                "action_type": None,
                "policy_id": None,
                "cost_ratio": np.nan,
                "utility_change": np.nan,
            }
        )
        harm = end_to_end_action_harm(pd.DataFrame(rows))
        self.assertEqual(set(harm["dataset_id"]), {"M02-T1"})
        pooled = harm[harm["cost_scope"] == "all_cost_ratios_pooled"]
        selective = pooled[
            (pooled["summary_scope"] == "evidence_source_overall")
            & (pooled["evidence_source"] == "selective_observed")
        ].iloc[0]
        self.assertEqual(
            (selective["n"], selective["harmful_n"], selective["beneficial_n"], selective["neutral_n"]),
            (4, 2, 1, 1),
        )
        self.assertAlmostEqual(selective["harmful_rate"], 0.5)
        self.assertAlmostEqual(selective["mean_utility_change"], (-0.02 - 0.04 + 0.03) / 4)
        self.assertAlmostEqual(selective["harmful_mean_utility_change"], -0.03)
        self.assertAlmostEqual(selective["harmful_median_utility_change"], -0.03)
        everything = pooled[pooled["summary_scope"] == "all_interventions"].iloc[0]
        self.assertEqual(everything["n"], 6)
        groups = pooled[pooled["summary_scope"] == "selective_policy_group"].set_index("policy_group")
        self.assertEqual(groups.loc["random_policy", "n"], 1)
        self.assertEqual(groups.loc["targeted_policies", "n"], 3)
        single = harm[(harm["cost_scope"] == "single_cost_ratio") & (harm["summary_scope"] == "all_interventions")]
        self.assertEqual(sorted(single["cost_ratio"]), [1.0, 10.0])
        statistics = end_to_end_harm_statistics(harm)
        self.assertEqual(statistics["M02-T1"]["by_evidence_source"]["full_W1_oracle"]["harmful_n"], 1)
        json.dumps(statistics, allow_nan=False)
        self.assertEqual(len(end_to_end_action_harm(pd.DataFrame())), 0)


class CorrectionWorseRateTests(unittest.TestCase):
    def test_counts_negative_cells_below_the_full_label_budget(self) -> None:
        rows = []

        def add(population: str, method: str, metric: str, budget: float, status: str | None) -> None:
            rows.append(
                {
                    "population": population,
                    "correction_method_id": method,
                    "metric_id": metric,
                    "policy_id": "P2",
                    "budget": budget,
                    "support_status": status,
                }
            )

        add("benchmark_wide_primary", "hajek_snipw", "auprc", 0.1, "negative")
        add("benchmark_wide_primary", "hajek_snipw", "auprc", 0.2, "supported")
        add("benchmark_wide_primary", "hajek_snipw", "recall", 0.1, None)
        add("benchmark_wide_primary", "ipw_ht", "auprc", 0.1, "negative")
        add("benchmark_wide_primary", "ipw_ht", "recall", 0.1, "negative")
        add("benchmark_wide_primary", "ipw_ht", "recall", 1.0, "negative")
        add("benchmark_wide_primary", "observed_only", "auprc", 0.1, "negative")
        add("industrial_registered_subgroup", "ipw_ht", "auprc", 0.1, "negative")
        worse = correction_worse_rate(pd.DataFrame(rows))
        statistics = correction_worse_rate_statistics(worse)
        self.assertEqual(statistics["overall"], {"cells": 5, "worse_cells": 3, "worse_rate": 0.6})
        self.assertEqual(statistics["by_method"]["hajek_snipw"]["worse_cells"], 1)
        self.assertEqual(statistics["by_method"]["hajek_snipw"]["cells"], 3)
        self.assertEqual(statistics["by_method"]["ipw_ht"]["worse_rate"], 1.0)
        self.assertNotIn("observed_only", statistics["by_method"])
        self.assertEqual(statistics["by_metric"]["recall"], {"cells": 2, "worse_cells": 1, "worse_rate": 0.5})
        self.assertEqual(len(worse), 1 + 2 + 2 + 4)
        self.assertEqual(len(correction_worse_rate(pd.DataFrame(rows).iloc[6:7])), 0)


class OutputPlacementTests(unittest.TestCase):
    def test_json_ready_removes_numpy_and_non_finite_values(self) -> None:
        value = json_ready(
            {
                "a": np.float64(1.5),
                "b": np.int64(2),
                "c": float("nan"),
                "d": [np.bool_(True), None, "x"],
                0.1: np.inf,
            }
        )
        self.assertEqual(value, {"a": 1.5, "b": 2, "c": None, "d": [True, None, "x"], "0.1": None})
        json.dumps(value, allow_nan=False)

    def test_review_bundle_takes_tables_and_manifests_but_not_row_level_files(self) -> None:
        for stage in ("stage05", "stage08"):
            self.assertFalse(
                _eligible(
                    Path(
                        f"setup/run/derived/{stage}/generator_sensitivity/metric_long/A01-T1/A01-T1__split_00.parquet"
                    )
                )
            )
            self.assertFalse(
                _eligible(
                    Path(
                        f"setup/run/derived/{stage}/generator_sensitivity/decision_long/A01-T1/A01-T1__split_00.parquet"
                    )
                )
            )
        for name in (
            "generator_family_estimates.parquet",
            "generator_population_estimates.parquet",
            "statistics_summary.json",
        ):
            self.assertTrue(
                _eligible(Path(f"setup/run/derived/stage12/additional_statistics/tables/{name}"))
            )
        for name in (
            "stage05_generator_sensitivity_metric_manifest.parquet",
            "stage05_generator_sensitivity_decision_manifest.parquet",
            "stage09_additional_statistics_manifest.parquet",
        ):
            self.assertTrue(_eligible(Path(f"setup/run/manifests/{name}")))

    def test_continuation_verifies_sensitivity_manifests_when_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest_root = Path(tmp)
            self.assertEqual(_upstream_manifest_files(manifest_root), UPSTREAM_MANIFEST_FILES)
            (manifest_root / OPTIONAL_UPSTREAM_MANIFEST_FILES[1]).write_bytes(b"fixture")
            self.assertEqual(
                _upstream_manifest_files(manifest_root),
                (*UPSTREAM_MANIFEST_FILES, OPTIONAL_UPSTREAM_MANIFEST_FILES[1]),
            )
        paths = generator_sensitivity_paths(default_stage05_paths(Path("run"), PROTOCOL))
        self.assertEqual(
            {paths.metric_manifest_path.name, paths.decision_manifest_path.name},
            set(OPTIONAL_UPSTREAM_MANIFEST_FILES),
        )


if __name__ == "__main__":
    unittest.main()
