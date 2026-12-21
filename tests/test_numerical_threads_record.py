"""The run record names the thread settings of the numerical libraries.

The record is descriptive only: taking it must not set a variable, and it must
not import a numerical library that the process had not loaded by itself.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch
import json
import os
import subprocess
import sys
import unittest

from slmr_bench.hardware import (
    THREAD_VARIABLES,
    hardware_snapshot,
    numerical_thread_snapshot,
)

ROOT = Path(__file__).resolve().parents[1]
NUMERICAL_PACKAGES = (
    "numpy",
    "scipy",
    "sklearn",
    "torch",
    "lightgbm",
    "xgboost",
    "catboost",
    "tabpfn",
    "tabicl",
)


class NumericalThreadRecordTests(unittest.TestCase):
    def test_snapshot_reports_the_three_variables_as_received(self) -> None:
        values = {
            "OMP_NUM_THREADS": "7",
            "OPENBLAS_NUM_THREADS": "5",
            "MKL_NUM_THREADS": "3",
        }
        with patch.dict(os.environ, values):
            record = numerical_thread_snapshot()
        self.assertEqual(record["variables"], values)

    def test_unset_variables_are_reported_as_unset(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            for name in THREAD_VARIABLES:
                os.environ.pop(name, None)
            record = numerical_thread_snapshot()
            after = {name: os.environ.get(name) for name in THREAD_VARIABLES}
        self.assertEqual(
            record["variables"],
            {name: "unset" for name in THREAD_VARIABLES},
        )
        # Taking the record sets nothing.
        self.assertEqual(after, {name: None for name in THREAD_VARIABLES})

    def test_record_has_the_documented_keys(self) -> None:
        record = numerical_thread_snapshot()
        self.assertEqual(
            sorted(record),
            [
                "cpu_affinity_count",
                "loaded_thread_pools",
                "torch_threads_if_loaded",
                "variables",
            ],
        )
        pools = record["loaded_thread_pools"]
        self.assertTrue(pools is None or isinstance(pools, list))
        for pool in pools or []:
            self.assertEqual(
                sorted(pool),
                ["internal_api", "num_threads", "prefix", "user_api"],
            )

    def test_hardware_snapshot_carries_the_record(self) -> None:
        snapshot = hardware_snapshot(ROOT)
        self.assertIn("numerical_threads", snapshot)
        self.assertEqual(
            sorted(snapshot["numerical_threads"]["variables"]),
            sorted(THREAD_VARIABLES),
        )
        # The record is plain data and goes into JSON reports unchanged.
        json.dumps(snapshot["numerical_threads"])

    def test_taking_the_record_imports_no_numerical_library(self) -> None:
        code = (
            "import json, sys\n"
            "from slmr_bench.hardware import numerical_thread_snapshot\n"
            "before = set(sys.modules)\n"
            "numerical_thread_snapshot()\n"
            "new = sorted({name.split('.')[0] for name in set(sys.modules) - before})\n"
            "print(json.dumps(new))\n"
        )
        environment = dict(os.environ)
        environment["PYTHONPATH"] = os.pathsep.join(
            [str(ROOT / "src"), environment.get("PYTHONPATH", "")]
        ).rstrip(os.pathsep)
        completed = subprocess.run(
            [sys.executable, "-B", "-c", code],
            capture_output=True,
            text=True,
            env=environment,
            check=True,
        )
        imported = json.loads(completed.stdout.strip().splitlines()[-1])
        self.assertEqual(
            [name for name in imported if name in NUMERICAL_PACKAGES],
            [],
        )


if __name__ == "__main__":
    unittest.main()
