import csv
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from benchcal.calibration import Observations
from benchcal.cli import main
from benchcal.tables import bench_table, check_splits, prediction_table, read_table, simulation_table
from benchcal.thermal_joint import CONTROLS

DATA = Path(__file__).resolve().parents[1] / "examples" / "thermal_joint" / "data"


class TestWorkflow(unittest.TestCase):
    def test_installed_workflow_writes_consistent_predictive_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "run"
            with redirect_stdout(io.StringIO()):
                main(["run", "--data", str(DATA), "--out", str(out), "--grid", "12"])
            summary = json.loads((out / "summary.json").read_text())
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["input_sha256"]["sim_test"],
                             hashlib.sha256((DATA / "sim_test.csv").read_bytes()).hexdigest())
            self.assertEqual(summary["bench_validation"]["specimens"], 20)
            self.assertLess(summary["surrogate_validation"]["gp_rmse_log10"],
                            summary["surrogate_validation"]["trend_rmse_log10"])
            grid = read_table(out / "posterior_grid.csv", ["mass"])
            self.assertAlmostEqual(sum(float(r["mass"]) for r in grid), 1.0)
            forecasts = read_table(out / "forecast.csv", ["p_at_or_below_target"])
            self.assertEqual(len(forecasts), 5)
            for row in forecasts:
                self.assertTrue(0 <= float(row["p_at_or_below_target"]) <= 1)
                self.assertLess(float(row["specimen_q05_cycles"]), float(row["latent_q05_cycles"]))
                self.assertGreater(float(row["specimen_q95_cycles"]), float(row["latent_q95_cycles"]))
            self.assertEqual(len(read_table(out / "next_simulations.csv", ["priority"])), 4)

    def test_leakage_rejected_for_renamed_replicates_and_simulator_rows(self):
        train_x, _ = simulation_table(DATA / "sim_train.csv")
        test_x, _ = simulation_table(DATA / "sim_test.csv")
        cal = bench_table(DATA / "bench_calibration.csv")
        holdout = bench_table(DATA / "bench_validation.csv")
        with self.assertRaisesRegex(ValueError, "identical input"):
            check_splits(train_x, train_x[:1], cal, holdout)
        x = holdout.observations.x.copy()
        x[0] = cal.observations.x[1]
        holdout.observations = Observations(x, holdout.observations.y, holdout.observations.sd)
        with self.assertRaisesRegex(ValueError, "operating condition"):
            check_splits(train_x, test_x, cal, holdout)

    def test_runouts_and_invalid_queries_fail_loudly(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bench.csv"
            original = (DATA / "bench_calibration.csv").read_text()
            path.write_text(original.replace("failure", "runout", 1))
            with self.assertRaisesRegex(ValueError, "censored likelihood"):
                bench_table(path)
            with path.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["condition_id", *CONTROLS.names, "sd_log10"])
                writer.writerow(["new", 120, 4, 300, 0.08])
            with self.assertRaisesRegex(ValueError, "pressure_mpa"):
                prediction_table(path)

    def test_generation_is_repeatable_and_a_failed_run_is_not_published(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first, second = root / "one", root / "two"
            for path in (first, second):
                with redirect_stdout(io.StringIO()):
                    main(["make-data", "--out", str(path), "--seed", "191"])
            for file in first.glob("*.csv"):
                self.assertEqual(file.read_bytes(), (second / file.name).read_bytes())
            sentinel = first / "existing.txt"
            sentinel.write_text("preserve me")
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["make-data", "--out", str(first)])
            self.assertEqual(sentinel.read_text(), "preserve me")
            (first / "sim_test.csv").write_text("cycles\n1\n")
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["run", "--data", str(first), "--out", str(root / "broken")])
            self.assertFalse((root / "broken").exists())
