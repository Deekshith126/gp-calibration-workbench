"""Compose the reusable numerical pieces for one documented engineering case."""

import hashlib
import json
import platform
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

import numpy as np
from scipy.special import ndtri

from .calibration import Calibrator, Discrepancy
from .design import latin_hypercube, next_simulations
from .inference import BetaPrior, grid_posterior
from .prediction import PredictiveMixture
from .sampling import diagnostics, metropolis
from .surrogate import ResidualGP, zero_mean
from .tables import bench_table, check_splits, prediction_table, simulation_table, write_table
from .thermal_joint import CONTROLS, DISCREPANCY_LENGTHS, INPUTS, PARAMETERS, engineering_trend


@dataclass(frozen=True)
class Settings:
    grid: int = 64
    seed: int = 17
    discrepancy_sd: float = 0.075
    target_cycles: float = 100_000
    mean: str = "physics"
    prior: str = "central"
    mcmc_draws: int = 0

    def validate(self):
        if not 8 <= self.grid <= 200:
            raise ValueError("choose between 8 and 200 grid cells per axis for this case")
        if not np.isfinite(self.target_cycles) or self.target_cycles <= 0:
            raise ValueError("target cycles must be finite and positive")
        if not np.isfinite(self.discrepancy_sd) or self.discrepancy_sd < 0:
            raise ValueError("discrepancy sd must be finite and nonnegative")
        if self.seed < 0 or self.mean not in ("physics", "constant"):
            raise ValueError("use a nonnegative seed and a physics or constant mean")
        if self.prior not in ("central", "uniform"):
            raise ValueError("choose a central or uniform prior")
        if self.mcmc_draws != 0 and self.mcmc_draws < 20:
            raise ValueError("use zero or at least 20 MCMC draws")


def _json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _input_hashes(paths):
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}


def _score_simulator(gp, x, y, output):
    mean, sd = gp.marginals(x)
    baseline = engineering_trend(x)
    half = ndtri(0.95) * sd
    covered = np.abs(y - mean) <= half
    rows = np.column_stack((x, y, baseline, mean, sd, mean - half, mean + half))
    write_table(output / "sim_validation.csv",
                (*INPUTS.names, "actual_log10", "engineering_trend_log10", "gp_mean_log10",
                 "gp_sd_log10", "gp_q05_log10", "gp_q95_log10"), rows)
    return {"runs": len(y), "trend_rmse_log10": float(np.sqrt(np.mean((baseline - y)**2))),
            "gp_rmse_log10": float(np.sqrt(np.mean((mean - y)**2))),
            "covered_90": int(covered.sum()), "coverage_90": float(covered.mean())}


def _predict(posterior, calibrator, holdout, queries, settings, output):
    obs = holdout.observations
    x, noise = obs.x, obs.sd
    if queries is not None:
        labels, new_x, new_sd = queries
        x, noise = np.vstack((x, new_x)), np.r_[noise, new_sd]
    latent = PredictiveMixture.from_grid(posterior, calibrator, x)
    future = PredictiveMixture(latent.mass, latent.means, np.hypot(latent.sds, noise))
    lo, med, hi = (future.quantile(q) for q in (0.05, 0.50, 0.95))
    risk = future.cdf(np.log10(settings.target_cycles))
    life_columns = ("specimen_q05_cycles", "specimen_median_cycles", "specimen_q95_cycles",
                    "p_at_or_below_target")
    n = len(obs.y)
    records = zip(holdout.conditions, holdout.specimens, *obs.x.T, obs.sd, 10**obs.y,
                  10**lo[:n], 10**med[:n], 10**hi[:n], risk[:n])
    write_table(output / "bench_validation.csv",
                ("condition_id", "specimen_id", *CONTROLS.names, "sd_log10", "observed_cycles",
                 *life_columns), records)
    if queries is not None:
        latent_lo, latent_hi = (latent.quantile(q)[n:] for q in (0.05, 0.95))
        records = zip(labels, *new_x.T, new_sd, 10**latent_lo, 10**latent_hi,
                      10**lo[n:], 10**med[n:], 10**hi[n:], risk[n:])
        write_table(output / "forecast.csv",
                    ("condition_id", *CONTROLS.names, "sd_log10", "latent_q05_cycles",
                     "latent_q95_cycles", *life_columns), records)
    covered = (obs.y >= lo[:n]) & (obs.y <= hi[:n])
    error = med[:n] - obs.y
    worst = int(np.argmax(error))
    return {"specimens": n, "unique_conditions": len(set(holdout.conditions)),
            "covered_90": int(covered.sum()), "coverage_90": float(covered.mean()),
            "median_prediction_rmse_log10": float(np.sqrt(np.mean(error**2))),
            "mean_signed_error_log10": float(error.mean()),
            "largest_median_to_observed_ratio": float(10**error[worst]),
            "specimen_with_largest_ratio": holdout.specimens[worst]}


def _sensitivity(make_calibrator, prior, posterior, settings, output):
    rows = []
    for sd in sorted({0.0, settings.discrepancy_sd, 2 * settings.discrepancy_sd}):
        fit = posterior
        if sd != settings.discrepancy_sd:
            fit = grid_posterior(make_calibrator(sd).log_likelihood, prior, settings.grid)
        correlation = fit.correlation()[0, 1]
        for name, stats in fit.summary().items():
            rows.append((sd, name, stats["mean"], stats["q05"], stats["median"],
                         stats["q95"], correlation))
    write_table(output / "sensitivity.csv",
                ("discrepancy_sd_log10", "parameter", "mean", "q05", "median", "q95", "correlation"),
                rows)


def _sample(calibrator, prior, posterior, settings, output):
    warmup = max(200, settings.mcmc_draws // 2)
    chains = metropolis(calibrator.log_likelihood, prior, draws=settings.mcmc_draws,
                        warmup=warmup, seed=settings.seed)
    rows = ((i + 1, j + 1, *theta) for i, chain in enumerate(chains.values)
            for j, theta in enumerate(chain))
    write_table(output / "chains.csv", ("chain", "draw", *PARAMETERS.names), rows)
    stats = diagnostics(chains.values, PARAMETERS.names)
    grid = posterior.summary()
    for name in PARAMETERS.names:
        stats[name]["mean_minus_grid_mean"] = stats[name]["mean"] - grid[name]["mean"]
    return {"warmup_per_chain": warmup, "draws_per_chain": settings.mcmc_draws,
            "acceptance_by_chain": chains.acceptance.tolist(),
            "final_step_fractions": chains.step_fractions.tolist(), "parameters": stats}


def run(data_dir: Path, output: Path, settings: Settings, query_file=None):
    """Read four data splits, fit, calibrate, and write the decision quantities."""
    settings.validate()
    paths = {name: data_dir / f"{name}.csv" for name in (
        "sim_train", "sim_test", "bench_calibration", "bench_validation")}
    if query_file is None and (data_dir / "prediction_conditions.csv").exists():
        query_file = data_dir / "prediction_conditions.csv"
    if query_file is not None:
        paths["prediction_conditions"] = Path(query_file)
    input_hashes = _input_hashes(paths)
    queries = prediction_table(query_file) if query_file is not None else None
    train_x, train_y = simulation_table(paths["sim_train"])
    test_x, test_y = simulation_table(paths["sim_test"])
    bench = bench_table(paths["bench_calibration"])
    holdout = bench_table(paths["bench_validation"])
    check_splits(train_x, test_x, bench, holdout)

    trend = engineering_trend if settings.mean == "physics" else zero_mean
    gp = ResidualGP.fit(INPUTS, train_x, train_y, trend=trend, seed=settings.seed)
    sim_scores = _score_simulator(gp, test_x, test_y, output)
    shape = 2.0 if settings.prior == "central" else 1.0
    prior = BetaPrior(PARAMETERS, [shape, shape], [shape, shape])

    def make_calibrator(sd):
        discrepancy = Discrepancy(sd, DISCREPANCY_LENGTHS)
        return Calibrator(gp, CONTROLS, PARAMETERS, bench.observations, discrepancy)

    calibrator = make_calibrator(settings.discrepancy_sd)
    posterior = grid_posterior(calibrator.log_likelihood, prior, settings.grid)
    write_table(output / "posterior_grid.csv", (*PARAMETERS.names, "mass"),
                np.column_stack((posterior.points, posterior.mass)))
    bench_scores = _predict(posterior, calibrator, holdout, queries, settings, output)
    _sensitivity(make_calibrator, prior, posterior, settings, output)

    coarse = grid_posterior(calibrator.log_likelihood, prior, settings.grid // 2)
    fine_stats, coarse_stats = posterior.summary(), coarse.summary()
    summary = {
        "target_cycles": settings.target_cycles, "surrogate_validation": sim_scores,
        "bench_validation": bench_scores, "posterior": fine_stats,
        "parameter_correlation": float(posterior.correlation()[0, 1]),
        "grid_check": {"coarse_cells_per_axis": coarse.size, "fine_cells_per_axis": posterior.size,
                       "fine_minus_coarse_median": {
                           k: fine_stats[k]["median"] - coarse_stats[k]["median"] for k in PARAMETERS.names}},
    }
    if settings.mcmc_draws:
        summary["mcmc"] = _sample(calibrator, prior, posterior, settings, output)
    candidates = latin_hypercube(INPUTS, 256, seed=settings.seed + 1)
    selected, sd = next_simulations(gp, candidates, 4)
    write_table(output / "next_simulations.csv", ("priority", *INPUTS.names, "conditional_sd_log10"),
                ((i + 1, *row, s) for i, (row, s) in enumerate(zip(selected, sd))))
    kernel = gp.regressor.kernel_
    if _input_hashes(paths) != input_hashes:
        raise ValueError("a source CSV changed during this run; repeat with a stable input snapshot")
    try:
        package_version = metadata.version("gp-calibration-workbench")
    except metadata.PackageNotFoundError:
        package_version = "uninstalled source tree"
    manifest = {
        "case": "thermal_joint", "package_version": package_version,
        "settings": vars(settings), "python": platform.python_version(),
        "versions": {k: metadata.version(k) for k in
                     ("numpy", "scipy", "scikit-learn", "threadpoolctl")},
        "input_sha256": input_hashes,
        "input_order": INPUTS.names, "lower_bounds": INPUTS.low.tolist(), "upper_bounds": INPUTS.high.tolist(),
        "training_runs": len(train_y), "calibration_specimens": len(bench.specimens),
        "calibration_conditions": len(set(bench.conditions)),
        "matern_nu": 2.5, "gp_kernel": str(kernel),
        "gp_length_scales_unit_box": dict(zip(INPUTS.names, kernel.k2.length_scale.tolist())),
        "gp_residual_standardized_variance": float(kernel.k1.constant_value),
        "gp_training_nugget_standardized": gp.regressor.alpha,
        "discrepancy_lengths_unit_box": DISCREPANCY_LENGTHS,
        "beta_prior_alpha": prior.alpha.tolist(), "beta_prior_beta": prior.beta.tolist(),
        "design_candidates": len(candidates), "design_seed": settings.seed + 1,
    }
    _json(output / "summary.json", summary)
    _json(output / "manifest.json", manifest)
    return summary
