"""Pointwise posterior predictive summaries, integrated over parameter uncertainty."""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr, ndtri

from .domain import vector


@dataclass
class PredictiveMixture:
    """One conditional Gaussian per parameter grid point, for each new condition."""

    mass: np.ndarray
    means: np.ndarray
    sds: np.ndarray

    @classmethod
    def from_grid(cls, posterior, calibrator, x_new, *, observation_sd=None):
        return cls.from_parameters(posterior.points, calibrator, x_new, weights=posterior.mass,
                                   observation_sd=observation_sd)

    @classmethod
    def from_parameters(cls, points, calibrator, x_new, *, weights=None, observation_sd=None):
        """Mix conditional forecasts. MCMC draws receive equal weight by default."""
        points = calibrator.parameters.check(points)
        mass = np.ones(len(points)) if weights is None else vector(weights, len(points), "weights")
        if np.any(mass < 0) or mass.max() <= 0:
            raise ValueError("weights must be nonnegative with positive total mass")
        mass = mass / mass.max()
        mass /= mass.sum()
        positive = mass > 0
        means, deviations = [], []
        for theta in points[positive]:
            mean, cov = calibrator.conditional(theta, x_new, observation_sd=observation_sd)
            variance = np.diag(cov)
            if np.min(variance) < -1e-9 * max(1.0, np.max(np.abs(cov))):
                raise ArithmeticError("conditional predictive variance is negative")
            means.append(mean)
            deviations.append(np.sqrt(np.maximum(variance, 0)))
        return cls(mass[positive], np.stack(means), np.stack(deviations))

    def cdf(self, threshold):
        """Probability of a response at or below threshold on the model scale."""
        difference = np.asarray(threshold) - self.means
        z = np.divide(difference, self.sds, out=np.zeros_like(difference), where=self.sds > 0)
        cdf = np.where(self.sds > 0, ndtr(z), difference >= 0)
        return np.clip(self.mass @ cdf, 0.0, 1.0)

    def quantile(self, probability):
        if not 0 < probability < 1:
            raise ValueError("quantile probability must be in (0, 1)")
        component_quantiles = self.means + ndtri(probability) * self.sds
        low, high = component_quantiles.min(axis=0), component_quantiles.max(axis=0)
        for _ in range(48):
            midpoint = (low + high) / 2
            below = self.cdf(midpoint) < probability
            low, high = np.where(below, midpoint, low), np.where(below, high, midpoint)
        return (low + high) / 2
