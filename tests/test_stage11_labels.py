"""Labels of the calibration rows of pipeline stage 11 and the positive-class registration of A04-T1.

The raw file of South German Credit codes `kredit` as 0 = bad (300 rows) and 1 = good (700 rows); the positive
class of the task is bad credit, the value 0. The registration names that value, and the calibration rows of
stage 11 resolve the class with the three partitions of a split.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slmr_bench import stage08  # noqa: E402
from slmr_bench.config import load_yaml  # noqa: E402
from slmr_bench.registries import load_dataset_registry  # noqa: E402
from slmr_bench.stage03 import _binary_target  # noqa: E402

PROTOCOL = ROOT / "protocol"
TASK = "A04-T1"
SPLIT = "A04-T1::split_00"
OLD_NOTATION = "bad credit(1)"
NEW_NOTATION = "bad credit(0)"


def _spec():
    return next(spec for spec in load_dataset_registry(PROTOCOL) if spec.task_id == TASK)


def _write_split(root: Path, spec) -> dict[str, pd.DataFrame]:
    """A split with the class counts of the task: 300 rows of value 0, 700 of value 1."""

    values = np.array([0] * int(spec.positive_n) + [1] * int(spec.negative_n))
    rng = np.random.default_rng(3)
    rng.shuffle(values)
    frame = pd.DataFrame(
        {"row_id": [f"r{i:04d}" for i in range(len(values))], spec.target: values}
    )
    parts = {"train": frame.iloc[:500], "validation": frame.iloc[500:750], "evaluation": frame.iloc[750:]}
    for name, part in parts.items():
        path = stage08._partition_path(root, TASK, SPLIT, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        part.reset_index(drop=True).to_parquet(path, index=False)
    return parts


class RegistrationTests(unittest.TestCase):
    def test_the_three_places_name_the_value_of_bad_credit(self) -> None:
        spec = _spec()
        self.assertEqual(spec.positive_class, NEW_NOTATION)
        self.assertEqual((spec.n, spec.positive_n, spec.negative_n), (1000, 300, 700))
        benchmark = json.loads((ROOT / "configs" / "benchmark.json").read_text(encoding="utf-8"))
        registered = [
            entry for entry in _walk(benchmark) if isinstance(entry, dict) and entry.get("task_id") == TASK
        ]
        self.assertTrue(registered)
        for entry in registered:
            self.assertEqual(entry["positive_class"], NEW_NOTATION)
        card = (ROOT / "dataset_cards" / "A04-T1_south-german-credit.md").read_text(encoding="utf-8")
        self.assertIn(f"- Positive class: `{NEW_NOTATION}`", card)
        self.assertNotIn(OLD_NOTATION, card)
        yaml_task = next(
            task for task in load_yaml(PROTOCOL / "configs" / "datasets.yaml")["tasks"] if task["task_id"] == TASK
        )
        self.assertEqual(yaml_task["positive_class"], NEW_NOTATION)

    def test_no_registered_task_needs_the_class_count_to_find_its_positive_value(self) -> None:
        # The notation of A04-T1 names the positive value directly:
        # a partition alone and the three partitions together give the same labels.
        spec = _spec()
        with tempfile.TemporaryDirectory() as directory:
            parts = _write_split(Path(directory), spec)
        reference = pd.concat([parts[name][spec.target] for name in parts], ignore_index=True)
        for part in parts.values():
            alone = _binary_target(part[spec.target], spec, part[spec.target]).to_numpy()
            together = _binary_target(part[spec.target], spec, reference).to_numpy()
            np.testing.assert_array_equal(alone, together)
            np.testing.assert_array_equal(together, (part[spec.target].to_numpy() == 0).astype(int))


class CalibrationLabelTests(unittest.TestCase):
    def test_labels_are_resolved_with_the_three_partitions(self) -> None:
        # The function is given a registration whose notation names the other value. One partition alone
        # would name the value 1; with the three partitions the registered count decides.
        old = dataclasses.replace(_spec(), positive_class=OLD_NOTATION)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parts = _write_split(root, old)
            for name, part in parts.items():
                labels = stage08._y_for_partition(root, TASK, SPLIT, name, old)
                self.assertEqual(labels["row_id"].tolist(), part["row_id"].tolist())
                np.testing.assert_array_equal(
                    labels["y_true"].to_numpy(), (part[old.target].to_numpy() == 0).astype(int)
                )
            evaluation = parts["evaluation"][old.target]
            alone = _binary_target(evaluation, old, evaluation).to_numpy()
            np.testing.assert_array_equal(alone, (evaluation.to_numpy() == 1).astype(int))

    def test_labels_with_the_corrected_registration(self) -> None:
        spec = _spec()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parts = _write_split(root, spec)
            labels = stage08._y_for_partition(root, TASK, SPLIT, "evaluation", spec)
        np.testing.assert_array_equal(
            labels["y_true"].to_numpy(), (parts["evaluation"][spec.target].to_numpy() == 0).astype(int)
        )


def _walk(value):
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from _walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk(item)


if __name__ == "__main__":
    unittest.main()
