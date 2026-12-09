"""Trace one fatigue prediction through the public API. Run from any directory."""

from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from benchcal.calibration import Calibrator, Discrepancy
from benchcal.inference import BetaPrior, grid_posterior
from benchcal.prediction import PredictiveMixture
from benchcal.surrogate import ResidualGP
from benchcal.tables import bench_table, simulation_table
from benchcal.thermal_joint import CONTROLS, DISCREPANCY_LENGTHS, INPUTS, PARAMETERS, engineering_trend

DATA = Path(__file__).resolve().parent / "data"


def main():
    # The two parameter columns are known in a simulation and unknown on the bench.
    train_x, train_y = simulation_table(DATA / "sim_train.csv")
    emulator = ResidualGP.fit(INPUTS, train_x, train_y, trend=engineering_trend)
    test_x, test_y = simulation_table(DATA / "sim_test.csv")
    sim_mean, _ = emulator.marginals(test_x)
    print(f"Simulator holdout RMSE = {np.sqrt(np.mean((sim_mean - test_y)**2)):.4f} log10 cycles")

    observations = bench_table(DATA / "bench_calibration.csv").observations
    prior = BetaPrior(PARAMETERS, [2, 2], [2, 2])
    model_bias = Discrepancy(sd=0.075, lengths=DISCREPANCY_LENGTHS)
    calibrator = Calibrator(emulator, CONTROLS, PARAMETERS, observations, model_bias)
    posterior = grid_posterior(calibrator.log_likelihood, prior, size=64)
    for name, stats in posterior.summary().items():
        print(f"{name} = {stats['median']:.3f} (90% interval {stats['q05']:.3f} to {stats['q95']:.3f})")

    # One future specimen at 120 °C swing, 5 °C/min and 11 MPa.
    startup = np.array([[120, 5, 11]])
    future = PredictiveMixture.from_grid(posterior, calibrator, startup, observation_sd=[0.09])
    print(f"Median life = {10**future.quantile(0.5)[0]:,.0f} cycles")
    print(f"P(life <= 100,000 cycles) = {future.cdf(np.log10(100_000))[0]:.1%}")


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
