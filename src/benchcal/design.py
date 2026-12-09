"""Design simulator runs in physical units and select a diverse follow-up batch."""

import numpy as np
from scipy.spatial import cKDTree

from .domain import Box
from .surrogate import ResidualGP


def latin_hypercube(domain: Box, count: int, seed: int):
    if count < 1:
        raise ValueError("design needs at least one run")
    rng = np.random.default_rng(seed)
    unit = np.empty((count, len(domain)))
    for column in range(len(domain)):
        unit[:, column] = (rng.permutation(count) + rng.random(count)) / count
    return domain.physical(unit)


def next_simulations(gp: ResidualGP, candidates, count: int):
    """Choose max-variance points, conditioning on each pending noiseless run."""
    candidates = gp.domain.check(candidates)
    if not 1 <= count <= len(candidates):
        raise ValueError("batch size must be between one and the number of candidates")
    unit = gp.domain.unit(candidates)
    distance, _ = cKDTree(gp.domain.unit(gp.training_inputs)).query(unit)
    eligible = distance > 1e-9
    _, covariance = gp.joint(candidates)
    scale = max(float(np.max(np.diag(covariance))), np.finfo(float).tiny)
    chosen, deviations = [], []
    for _ in range(count):
        variances = np.where(eligible, np.diag(covariance), -np.inf)
        index = int(np.argmax(variances))
        variance = variances[index]
        if variance <= 1e-12 * scale:
            raise ValueError("too few distinct candidates with positive conditional variance")
        chosen.append(index)
        deviations.append(np.sqrt(variance))
        column = covariance[:, index].copy()
        covariance -= np.outer(column, column) / variance
        eligible &= np.max(np.abs(unit - unit[index]), axis=1) > 1e-9
    return candidates[chosen], np.asarray(deviations)
