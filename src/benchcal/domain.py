"""Array contracts and scaling shared by the simulator, emulator and prior."""

from dataclasses import dataclass

import numpy as np


def matrix(values, width, name):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] != width or len(values) == 0:
        raise ValueError(f"{name} must be a nonempty matrix with {width} columns")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains a nonfinite value")
    return values


def vector(values, size, name):
    values = np.asarray(values, dtype=float)
    if values.shape != (size,) or not np.isfinite(values).all():
        raise ValueError(f"{name} must have {size} finite entries")
    return values


@dataclass(frozen=True, eq=False)
class Box:
    """Named physical bounds. Every public batch has shape (rows, dimensions)."""

    names: tuple[str, ...]
    low: np.ndarray
    high: np.ndarray

    def __post_init__(self):
        names = tuple(self.names)
        if not names or len(set(names)) != len(names):
            raise ValueError("domain names must be nonempty and distinct")
        low = vector(self.low, len(names), "lower bounds").copy()
        high = vector(self.high, len(names), "upper bounds").copy()
        if np.any(high <= low):
            raise ValueError("each upper bound must exceed its lower bound")
        low.setflags(write=False)
        high.setflags(write=False)
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "low", low)
        object.__setattr__(self, "high", high)

    def __len__(self):
        return len(self.names)

    def check(self, values):
        values = matrix(values, len(self), "inputs")
        bad = np.any((values < self.low) | (values > self.high), axis=0)
        if np.any(bad):
            names = ", ".join(name for name, outside in zip(self.names, bad) if outside)
            raise ValueError(f"outside the declared physical bounds for {names}")
        return values

    def unit(self, values):
        return (self.check(values) - self.low) / (self.high - self.low)

    def physical(self, unit_values):
        unit_values = matrix(unit_values, len(self), "unit inputs")
        if np.any((unit_values < 0) | (unit_values > 1)):
            raise ValueError("unit inputs must lie in [0, 1]")
        return self.low + unit_values * (self.high - self.low)

    def join(self, other):
        return Box(self.names + other.names, np.r_[self.low, other.low], np.r_[self.high, other.high])
