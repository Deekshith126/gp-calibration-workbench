"""CSV boundary for the thermal-joint example. Convert cycles to log10 once."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .calibration import Observations
from .thermal_joint import CONTROLS, INPUTS


def write_table(path, columns, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def read_table(path, required):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        names = reader.fieldnames or []
        missing = set(required) - set(names)
        if missing or len(names) != len(set(names)):
            raise ValueError(f"{path}: duplicate headers or missing columns {sorted(missing)}")
        rows = list(reader)
    if not rows or any(None in row or any(not row[k] for k in required) for row in rows):
        raise ValueError(f"{path}: expected complete, nonempty CSV rows")
    return rows


def _numbers(rows, columns):
    values = np.array([[float(row[k]) for k in columns] for row in rows])
    if not np.isfinite(values).all():
        raise ValueError(f"nonfinite value in {', '.join(columns)}")
    return values


def _log_cycles(rows):
    cycles = _numbers(rows, ["cycles"])[:, 0]
    if np.any(cycles <= 0):
        raise ValueError("cycles must be positive")
    return np.log10(cycles)


def simulation_table(path):
    rows = read_table(path, [*INPUTS.names, "cycles"])
    x = INPUTS.check(_numbers(rows, INPUTS.names))
    if len(np.unique(x, axis=0)) != len(x):
        raise ValueError(f"{path}: duplicated deterministic simulation")
    return x, _log_cycles(rows)


@dataclass
class BenchTable:
    observations: Observations
    conditions: list[str]
    specimens: list[str]


def bench_table(path):
    rows = read_table(path, ["condition_id", "specimen_id", *CONTROLS.names,
                             "cycles", "sd_log10", "event"])
    if any(row["event"] != "failure" for row in rows):
        raise ValueError(f"{path}: runouts need a censored likelihood; expected event=failure")
    x = CONTROLS.check(_numbers(rows, CONTROLS.names))
    data = Observations(x, _log_cycles(rows), _numbers(rows, ["sd_log10"])[:, 0])
    conditions = [r["condition_id"] for r in rows]
    specimens = [r["specimen_id"] for r in rows]
    if len(set(specimens)) != len(specimens):
        raise ValueError(f"{path}: duplicate specimen_id")
    controls_for_id = {}
    for label, settings in zip(conditions, x):
        if controls_for_id.setdefault(label, tuple(settings)) != tuple(settings):
            raise ValueError(f"{path}: {label} maps to multiple operating conditions")
    return BenchTable(data, conditions, specimens)


def check_splits(train_x, test_x, calibration, validation):
    if set(map(tuple, train_x)) & set(map(tuple, test_x)):
        raise ValueError("simulator train and test splits have an identical input")
    if set(calibration.specimens) & set(validation.specimens):
        raise ValueError("a specimen occurs in both bench splits")
    common_controls = set(map(tuple, calibration.observations.x)) & set(map(tuple, validation.observations.x))
    if common_controls or set(calibration.conditions) & set(validation.conditions):
        raise ValueError("an operating condition occurs in both bench splits")


def prediction_table(path):
    rows = read_table(path, ["condition_id", *CONTROLS.names, "sd_log10"])
    x = CONTROLS.check(_numbers(rows, CONTROLS.names))
    sd = _numbers(rows, ["sd_log10"])[:, 0]
    if np.any(sd <= 0):
        raise ValueError("sd_log10 must be positive for a future specimen prediction")
    labels = [r["condition_id"] for r in rows]
    if len(set(labels)) != len(labels):
        raise ValueError("prediction condition_id values must be unique")
    return labels, x, sd
