"""Recreate the public synthetic tables from scratch. Used only for data generation."""

import numpy as np

from .design import latin_hypercube
from .tables import write_table
from .thermal_joint import CONTROLS, INPUTS, reference_solver

GENERATOR_THETA = (0.70, 1.82)
DEFAULT_SEED = 709


def _specimens(controls, prefix, rng):
    unit = CONTROLS.unit(controls)
    swing, rate, pressure = unit.T
    bias = 0.075 * np.sin(np.pi * rate) * np.cos(np.pi * pressure) - 0.075 * swing * pressure + 0.025
    sd = 0.065 + 0.035 * pressure
    inputs = np.column_stack((controls, np.tile(GENERATOR_THETA, (len(controls), 1))))
    mean = reference_solver(inputs) + bias
    rows = []
    for i, control in enumerate(controls):
        condition = f"{prefix}{i + 1:02d}"
        for replicate in (1, 2):
            life = 10 ** rng.normal(mean[i], sd[i])
            rows.append((condition, f"{condition}-{replicate}", *control, life, sd[i], "failure"))
    return rows


def generate(directory, seed=DEFAULT_SEED):
    streams = np.random.SeedSequence(seed).spawn(5)
    design_seeds = [int(s.generate_state(1)[0]) for s in streams[:3]]
    for name, count, design_seed in zip(("sim_train", "sim_test"), (96, 32), design_seeds[:2]):
        x = latin_hypercube(INPUTS, count, design_seed)
        values = 10 ** reference_solver(x)
        write_table(directory / f"{name}.csv", (*INPUTS.names, "cycles"), np.column_stack((x, values)))

    # Cross the loading mechanisms. Low-pressure/fast and high-pressure/slow
    # tests help distinguish restraint from local pressure amplification.
    calibration = np.array([
        [72, 2.1, 12.2], [172, 10, 3], [95, 8.2, 3.6], [151, 1.6, 11.7],
        [123, 6, 8], [76, 10.5, 12.8], [166, 3, 4.6], [110, 4.5, 6.5],
        [145, 7.6, 12], [89, 1.8, 3.3], [160, 11, 10], [130, 5.8, 4.2],
    ])
    validation = latin_hypercube(CONTROLS, 10, design_seeds[2])
    fields = ("condition_id", "specimen_id", *CONTROLS.names, "cycles", "sd_log10", "event")
    for name, x, prefix, stream in zip(("bench_calibration", "bench_validation"),
                                        (calibration, validation), ("C", "V"), streams[3:]):
        write_table(directory / f"{name}.csv", fields, _specimens(x, prefix, np.random.default_rng(stream)))

    queries = [("slow_low", 120, 2, 4, 0.075), ("fast_low", 120, 10, 4, 0.075),
               ("slow_high", 120, 2, 12, 0.095), ("fast_high", 120, 10, 12, 0.095),
               ("mid_load", 120, 5, 11, 0.090)]
    write_table(directory / "prediction_conditions.csv",
                ("condition_id", *CONTROLS.names, "sd_log10"), queries)
