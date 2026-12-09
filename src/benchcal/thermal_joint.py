"""Illustrative heat-exchanger joint subjected to a linear temperature ramp.

Responses are log10(cycles). All coefficients and observations in this case
are synthetic. The reference uses two thermal modes and a local stress correction.
"""

import numpy as np

from .domain import Box

CONTROLS = Box(("swing_c", "ramp_c_min", "pressure_mpa"), [60, 1, 2], [180, 12, 14])
PARAMETERS = Box(("thermal_restraint", "pressure_factor"), [0.45, 1.2], [0.95, 2.7])
INPUTS = CONTROLS.join(PARAMETERS)

YOUNG_MPA = 175_000
EXPANSION_PER_K = 1.55e-5
RADIUS_OVER_WALL = 9.0
FATIGUE_STRENGTH_MPA = 640.0
BASQUIN_EXPONENT = -0.13
DISCREPANCY_LENGTHS = (0.55, 0.50, 0.50)


def _lag(swing, rate, tau):
    """End-of-ramp mismatch (K) for a thermal time constant in minutes."""
    return -rate * tau * np.expm1(-swing / (rate * tau))


def _log_life(lag, pressure, restraint, pressure_factor, local_factor):
    thermal_range = YOUNG_MPA * EXPANSION_PER_K * restraint * lag
    pressure_range = pressure_factor * RADIUS_OVER_WALL * pressure
    amplitude = 0.5 * (thermal_range + pressure_range) * local_factor
    # Basquin counts reversals (2N). The table reports complete cycles (N).
    return np.log10(amplitude / FATIGUE_STRENGTH_MPA) / BASQUIN_EXPONENT - np.log10(2)


def engineering_trend(inputs):
    swing, rate, pressure, restraint, pressure_factor = INPUTS.check(inputs).T
    return _log_life(_lag(swing, rate, 7.5), pressure, restraint, pressure_factor, 1.0)


def reference_solver(inputs):
    swing, rate, pressure, restraint, pressure_factor = INPUTS.check(inputs).T
    lag = 0.65 * _lag(swing, rate, 5.0) + 0.35 * _lag(swing, rate, 15.5)
    local = 1.0 + 0.12 * (swing / 180) * (rate / 12) * (pressure / 14)
    return _log_life(lag, pressure, restraint, pressure_factor, local)
