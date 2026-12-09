"""An exact GP for the residual between a cheap engineering trend and a simulator."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern

from .domain import Box, vector


class JointPredictor(Protocol):
    def joint(self, inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the latent means and their full covariance in response units."""
        ...


def zero_mean(inputs):
    return np.zeros(len(inputs))


@dataclass
class ResidualGP:
    domain: Box
    trend: Callable
    regressor: GaussianProcessRegressor
    training_inputs: np.ndarray

    @classmethod
    def fit(cls, domain, inputs, response, trend=zero_mean, *, seed=17, restarts=1):
        inputs = domain.check(inputs)
        response = vector(response, len(inputs), "simulator response")
        if len(inputs) < 2 or len(np.unique(inputs, axis=0)) != len(inputs):
            raise ValueError("supply at least two distinct, nonduplicated simulator runs")
        residual = response - vector(trend(inputs), len(inputs), "trend")
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
            length_scale=np.ones(len(domain)), length_scale_bounds=(0.03, 50.0), nu=2.5
        )
        # alpha stabilizes deterministic training solves in standardized residual units.
        # Independent specimen scatter enters the bench likelihood once, downstream.
        gp = GaussianProcessRegressor(
            kernel=kernel, alpha=1e-8, normalize_y=True,
            n_restarts_optimizer=restarts, random_state=seed,
        )
        gp.fit(domain.unit(inputs), residual)
        return cls(domain, trend, gp, inputs.copy())

    def joint(self, inputs):
        inputs = self.domain.check(inputs)
        residual, covariance = self.regressor.predict(self.domain.unit(inputs), return_cov=True)
        mean = vector(self.trend(inputs), len(inputs), "trend") + residual
        return mean, (covariance + covariance.T) / 2

    def marginals(self, inputs):
        inputs = self.domain.check(inputs)
        residual, sd = self.regressor.predict(self.domain.unit(inputs), return_std=True)
        return vector(self.trend(inputs), len(inputs), "trend") + residual, sd
