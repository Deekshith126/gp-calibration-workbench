"""Independent bounded priors and midpoint quadrature for low-dimensional posteriors."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.special import betaln, logsumexp

from .domain import Box, vector


@dataclass(frozen=True, eq=False)
class BetaPrior:
    domain: Box
    alpha: np.ndarray
    beta: np.ndarray

    def __post_init__(self):
        alpha = vector(self.alpha, len(self.domain), "alpha").copy()
        beta = vector(self.beta, len(self.domain), "beta").copy()
        if np.any(alpha <= 0) or np.any(beta <= 0):
            raise ValueError("beta prior shapes must be positive")
        alpha.setflags(write=False)
        beta.setflags(write=False)
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "beta", beta)
        normalizer = betaln(alpha, beta) + np.log(self.domain.high - self.domain.low)
        object.__setattr__(self, "_normalizer", normalizer)

    def logpdf(self, theta):
        """Log density per unit of physical parameter volume on the open box."""
        theta = vector(theta, len(self.domain), "theta")
        u = (theta - self.domain.low) / (self.domain.high - self.domain.low)
        if np.any((u <= 0) | (u >= 1)):
            return -np.inf
        terms = (self.alpha - 1) * np.log(u) + (self.beta - 1) * np.log1p(-u)
        return float((terms - self._normalizer).sum())


@dataclass
class GridPosterior:
    domain: Box
    size: int
    points: np.ndarray
    mass: np.ndarray

    def summary(self):
        """Marginal quantiles interpolate uniformly inside the quadrature cells."""
        grid = self.mass.reshape((self.size,) * len(self.domain))
        result = {}
        for j, name in enumerate(self.domain.names):
            other_axes = tuple(k for k in range(len(self.domain)) if k != j)
            marginal = grid.sum(axis=other_axes)
            cdf = np.cumsum(marginal)
            edges = np.linspace(self.domain.low[j], self.domain.high[j], self.size + 1)
            quantiles = []
            for q in (0.05, 0.5, 0.95):
                i = min(int(np.searchsorted(cdf, q)), self.size - 1)
                previous = cdf[i - 1] if i else 0.0
                fraction = (q - previous) / marginal[i]
                quantiles.append(float(edges[i] + fraction * (edges[i + 1] - edges[i])))
            result[name] = dict(mean=float(self.mass @ self.points[:, j]),
                                q05=quantiles[0], median=quantiles[1], q95=quantiles[2])
        return result

    def correlation(self):
        centered = self.points - self.mass @ self.points
        covariance = (centered.T * self.mass) @ centered
        sd = np.sqrt(np.diag(covariance))
        if np.any(sd == 0):
            raise ValueError("posterior collapsed to one grid coordinate; refine the grid")
        return covariance / np.outer(sd, sd)


def grid_posterior(log_likelihood, prior: BetaPrior, size: int):
    """Integrate in physical coordinates with equal-volume midpoint cells."""
    dimensions = len(prior.domain)
    if size < 3 or size**dimensions > 100_000:
        raise ValueError("choose at least 3 cells per axis and at most 100000 total cells")
    width = (prior.domain.high - prior.domain.low) / size
    axes = [lo + (np.arange(size) + 0.5) * step for lo, step in zip(prior.domain.low, width)]
    points = np.array(list(product(*axes)))
    log_density = np.array([log_likelihood(p) + prior.logpdf(p) for p in points])
    log_mass = log_density + np.log(width).sum()
    normalizer = logsumexp(log_mass)
    if not np.isfinite(normalizer):
        raise ValueError("posterior has no finite normalization on this grid")
    return GridPosterior(prior.domain, size, points, np.exp(log_mass - normalizer))
