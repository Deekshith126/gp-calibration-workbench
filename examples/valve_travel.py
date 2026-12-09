"""Port the same calibration logic to pneumatic actuator stroke time, in seconds."""

import numpy as np
from threadpoolctl import threadpool_limits

from benchcal.calibration import Calibrator, Discrepancy, Observations
from benchcal.design import latin_hypercube
from benchcal.domain import Box
from benchcal.inference import BetaPrior, grid_posterior
from benchcal.prediction import PredictiveMixture
from benchcal.surrogate import ResidualGP


def travel_time(inputs):
    """Synthetic steady-load approximation for one opening stroke."""
    pressure_bar, friction_bar = inputs.T
    return 0.18 + 0.90 / (pressure_bar - friction_bar)


def main():
    pressure = Box(("supply_bar",), [2], [6])
    friction = Box(("friction_equivalent_bar",), [0.2], [1.0])
    domain = pressure.join(friction)
    design = latin_hypercube(domain, 32, seed=7)
    gp = ResidualGP.fit(domain, design, travel_time(design))

    # Synthetic observations. Response, scatter, and discrepancy are all in seconds.
    tests = Observations(x=[[2.5], [3.5], [5.5]], y=[0.656, 0.479, 0.367], sd=[0.022, 0.018, 0.020])
    cal = Calibrator(gp, pressure, friction, tests, Discrepancy(sd=0.015, lengths=(0.45,)))
    posterior = grid_posterior(cal.log_likelihood, BetaPrior(friction, [2], [2]), size=101)
    median = posterior.summary()["friction_equivalent_bar"]["median"]
    future = PredictiveMixture.from_grid(posterior, cal, np.array([[4.0]]), observation_sd=[0.02])
    print(f"Median friction-equivalent pressure = {median:.3f} bar")
    print(f"90% interval for the next stroke at 4 bar = "
          f"{future.quantile(0.05)[0]:.3f} to {future.quantile(0.95)[0]:.3f} s")


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
