"""A modular Gaussian likelihood and the corresponding conditional prediction."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.spatial.distance import cdist

from .domain import Box, vector
from .surrogate import JointPredictor


@dataclass(frozen=True, eq=False)
class Observations:
    """Response and known one-sigma observation scatter, both on the model scale."""

    x: np.ndarray
    y: np.ndarray
    sd: np.ndarray

    def __post_init__(self):
        x = np.array(self.x, dtype=float, copy=True)
        if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
            raise ValueError("observation controls must be a finite, nonempty matrix")
        y = vector(self.y, len(x), "observed response").copy()
        sd = vector(self.sd, len(x), "observation sd").copy()
        if np.any(sd <= 0):
            raise ValueError("observation sd must be strictly positive")
        for name, data in (("x", x), ("y", y), ("sd", sd)):
            data.setflags(write=False)
            object.__setattr__(self, name, data)


@dataclass(frozen=True)
class Discrepancy:
    """Smooth shared model error. Lengths are fractions of each control range."""

    sd: float
    lengths: tuple[float, ...]

    def covariance(self, domain, left, right):
        lengths = vector(self.lengths, len(domain), "discrepancy lengths")
        if np.any(lengths <= 0) or not np.isfinite(self.sd) or self.sd < 0:
            raise ValueError("discrepancy needs nonnegative sd and positive lengths")
        a = domain.unit(left) / lengths
        b = domain.unit(right) / lengths
        return self.sd**2 * np.exp(-0.5 * cdist(a, b, metric="sqeuclidean"))


class Calibrator:
    def __init__(self, model: JointPredictor, controls: Box, parameters: Box,
                 data: Observations, discrepancy: Discrepancy):
        self.model = model
        self.controls = controls
        self.parameters = parameters
        self.data = data
        self.discrepancy = discrepancy
        controls.check(data.x)
        self.bench_cov = discrepancy.covariance(controls, data.x, data.x) + np.diag(data.sd**2)

    def _emulator(self, x, theta):
        theta = vector(theta, len(self.parameters), "calibration parameters")
        self.parameters.check(theta[None, :])
        inputs = np.column_stack((x, np.broadcast_to(theta, (len(x), len(theta)))))
        mean, cov = self.model.joint(inputs)
        mean = vector(mean, len(x), "emulator mean")
        cov = np.asarray(cov, dtype=float)
        if cov.shape != (len(x), len(x)) or not np.isfinite(cov).all():
            raise ValueError("the emulator must return a full, finite joint covariance matrix")
        if not np.allclose(cov, cov.T, rtol=1e-8, atol=1e-12):
            raise ValueError("the emulator covariance must be symmetric")
        return mean, cov

    def log_likelihood(self, theta):
        mean, emulator_cov = self._emulator(self.data.x, theta)
        factor = cholesky(emulator_cov + self.bench_cov, lower=True)
        whitened = solve_triangular(factor, self.data.y - mean, lower=True)
        log_determinant = 2 * np.log(np.diag(factor)).sum()
        return float(-0.5 * (whitened @ whitened + log_determinant
                             + len(mean) * np.log(2 * np.pi)))

    def conditional(self, theta, x_new, *, observation_sd=None):
        """Joint prediction given the bench data at one fixed parameter vector.

        Leave observation_sd unset for latent life. Supply new specimen scatter
        to predict measurements. Both modes condition on the same calibration tests.
        """
        x_new = self.controls.check(x_new)
        x = np.vstack((self.data.x, x_new))
        mean, covariance = self._emulator(x, theta)
        covariance = covariance + self.discrepancy.covariance(self.controls, x, x)
        n = len(self.data.y)
        observed = covariance[:n, :n] + np.diag(self.data.sd**2)
        cross = covariance[:n, n:]
        factor = cholesky(observed, lower=True)
        weights = cho_solve((factor, True), self.data.y - mean[:n])
        projection = solve_triangular(factor, cross, lower=True)
        pred_mean = mean[n:] + cross.T @ weights
        pred_cov = covariance[n:, n:] - projection.T @ projection
        if observation_sd is not None:
            sd = vector(observation_sd, len(x_new), "new observation sd")
            if np.any(sd < 0):
                raise ValueError("new observation sd must be nonnegative")
            pred_cov += np.diag(sd**2)
        return pred_mean, (pred_cov + pred_cov.T) / 2
