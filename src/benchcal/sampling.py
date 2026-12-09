"""A bounded random-walk Metropolis sampler with warmup-only scale adaptation."""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

from .inference import BetaPrior


@dataclass
class Chains:
    values: np.ndarray  # chain, retained draw, physical parameter
    acceptance: np.ndarray
    step_fractions: np.ndarray


def metropolis(log_likelihood, prior: BetaPrior, *, draws=1200, warmup=600,
               chains=4, seed=17):
    if draws < 20 or warmup < 0 or chains < 2:
        raise ValueError("use at least 20 retained draws, two chains and nonnegative warmup")
    lo, span = prior.domain.low, prior.domain.high - prior.domain.low
    values = np.empty((chains, draws, len(lo)))
    acceptance, final_steps = np.empty(chains), np.empty(chains)

    def target(unit):
        theta = lo + span * unit
        log_prior = prior.logpdf(theta)
        if not np.isfinite(log_prior):
            return -np.inf
        return log_prior + log_likelihood(theta)

    for chain, stream in enumerate(np.random.SeedSequence(seed).spawn(chains)):
        rng = np.random.default_rng(stream)
        for _ in range(100):
            current = rng.random(len(lo))
            logp = target(current)
            if np.isfinite(logp):
                break
        else:
            raise ValueError("could not initialize a chain at finite posterior density")
        step = 0.12
        block_accept = sample_accept = 0
        for t in range(warmup + draws):
            proposal = current + rng.normal(0, step, size=len(lo))
            proposed_logp = target(proposal)
            accepted = np.log(rng.random()) < proposed_logp - logp
            if accepted:
                current, logp = proposal, proposed_logp
            if t < warmup:
                block_accept += accepted
                if (t + 1) % 40 == 0:
                    gain = 1 / np.sqrt((t + 1) / 40)
                    step = np.clip(step * np.exp(gain * (block_accept / 40 - 0.30)), 0.002, 0.5)
                    block_accept = 0
            else:
                sample_accept += accepted
                values[chain, t - warmup] = lo + span * current
        acceptance[chain] = sample_accept / draws
        final_steps[chain] = step
    return Chains(values, acceptance, final_steps)


def _rank_rhat(split):
    ranks = rankdata(split).reshape(split.shape)
    z = ndtri((ranks - 0.375) / (ranks.size + 0.25))
    within = np.var(z, axis=1, ddof=1).mean()
    if within == 0:
        return np.inf
    n = z.shape[1]
    between_over_n = np.var(z.mean(axis=1), ddof=1)
    return np.sqrt((n - 1) / n + between_over_n / within)


def diagnostics(samples, names):
    """Rank-normalized folded split R-hat and nonoverlapping batch-means MCSE."""
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 3 or samples.shape[2] != len(names) or not np.isfinite(samples).all():
        raise ValueError("expected finite draws with shape (chain, draw, parameter)")
    chains, draws, dimensions = samples.shape
    if chains < 2 or draws < 20:
        raise ValueError("diagnostics need at least two chains with 20 draws each")
    half = draws // 2
    split = np.concatenate((samples[:, :half], samples[:, -half:]), axis=0)
    block = int(np.sqrt(draws))
    num_blocks = draws // block
    batches = samples[:, :block * num_blocks].reshape(chains, num_blocks, block, dimensions)
    batch_means = batches.mean(axis=2)
    mcse = np.sqrt(batch_means.var(axis=1, ddof=1).mean(axis=0) / (chains * num_blocks))
    result = {}
    for j, name in enumerate(names):
        v = split[:, :, j]
        rhat = max(_rank_rhat(v), _rank_rhat(np.abs(v - np.median(v))))
        result[name] = {
            "mean": float(samples[:, :, j].mean()),
            "rhat": float(rhat) if np.isfinite(rhat) else None,
            "mcse_mean": float(mcse[j]),
        }
    return result
