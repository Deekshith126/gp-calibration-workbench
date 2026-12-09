"""Compare the calibrated posterior with the same analysis using the cheap reference solver."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from benchcal.calibration import Calibrator, Discrepancy
from benchcal.inference import BetaPrior, grid_posterior
from benchcal.tables import bench_table
from benchcal.thermal_joint import CONTROLS, PARAMETERS, reference_solver


class DirectSolver:
    def joint(self, inputs):
        return reference_solver(inputs), np.zeros((len(inputs), len(inputs)))


def compare(data_dir, run_dir):
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    table = data_dir / "bench_calibration.csv"
    if hashlib.sha256(table.read_bytes()).hexdigest() != manifest["input_sha256"]["bench_calibration"]:
        raise ValueError("the calibration table differs from the one used in the saved run")
    settings = manifest["settings"]
    prior = BetaPrior(PARAMETERS, manifest["beta_prior_alpha"], manifest["beta_prior_beta"])
    discrepancy = Discrepancy(settings["discrepancy_sd"], manifest["discrepancy_lengths_unit_box"])
    direct = Calibrator(DirectSolver(), CONTROLS, PARAMETERS, bench_table(table).observations, discrepancy)
    exact_grid = grid_posterior(direct.log_likelihood, prior, settings["grid"])
    saved = np.genfromtxt(run_dir / "posterior_grid.csv", delimiter=",", names=True)
    nodes = np.column_stack([saved[name] for name in PARAMETERS.names])
    np.testing.assert_allclose(exact_grid.points, nodes)
    distance = 0.5 * np.abs(exact_grid.mass - saved["mass"]).sum()
    print(f"Total variation distance on the common grid: {distance:.5f}")
    direct_summary = exact_grid.summary()
    gp_summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))["posterior"]
    for name in PARAMETERS.names:
        difference = gp_summary[name]["median"] - direct_summary[name]["median"]
        print(f"{name}: GP median minus direct-solver median = {difference:+.5f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        compare(args.data, args.run)
