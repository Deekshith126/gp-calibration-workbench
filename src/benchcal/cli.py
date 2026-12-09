"""Console entry points for regenerating the case and running the analysis."""

import argparse
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from .demo_data import DEFAULT_SEED, generate
from .workflow import Settings, run


@contextmanager
def fresh_directory(destination):
    """Publish a complete result directory after all fits and writes succeed."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"{destination} exists; choose a new output directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".benchcal-") as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir()
        yield stage
        stage.rename(destination)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="benchcal", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("make-data", help="generate the five synthetic case tables")
    gen.add_argument("--out", required=True, type=Path)
    gen.add_argument("--seed", type=int, default=DEFAULT_SEED)
    fit = commands.add_parser("run", help="fit and validate the thermal-joint case")
    fit.add_argument("--data", required=True, type=Path, help="directory containing the four data splits")
    fit.add_argument("--out", required=True, type=Path, help="new results directory")
    fit.add_argument("--queries", type=Path, help="custom prediction conditions CSV")
    fit.add_argument("--grid", type=int, default=64, help="midpoint cells per parameter")
    fit.add_argument("--discrepancy-sd", type=float, default=0.075, help="shared bias sd in log10 cycles")
    fit.add_argument("--target-cycles", type=float, default=100_000)
    fit.add_argument("--seed", type=int, default=17)
    fit.add_argument("--mean", choices=["physics", "constant"], default="physics")
    fit.add_argument("--prior", choices=["central", "uniform"], default="central",
                     help="scaled Beta(2,2) or a uniform density on each parameter range")
    fit.add_argument("--mcmc-draws", type=int, default=0,
                     help="optional retained draws per chain for a four-chain check")
    args = parser.parse_args(argv)
    try:
        with fresh_directory(args.out) as stage:
            if args.command == "make-data":
                generate(stage, seed=args.seed)
            else:
                settings = Settings(grid=args.grid, seed=args.seed, discrepancy_sd=args.discrepancy_sd,
                                    target_cycles=args.target_cycles, mean=args.mean,
                                    prior=args.prior, mcmc_draws=args.mcmc_draws)
                with threadpool_limits(limits=1, user_api="blas"):
                    summary = run(args.data, stage, settings, args.queries)
    except (ValueError, OSError, ArithmeticError, np.linalg.LinAlgError) as exc:
        parser.exit(2, f"benchcal: {exc}\n")
    if args.command == "run":
        sim, bench = summary["surrogate_validation"], summary["bench_validation"]
        print(f"GP holdout RMSE {sim['gp_rmse_log10']:.4f} log10 cycles")
        print(f"90% specimen intervals covered {bench['covered_90']}/{bench['specimens']} held-out lives")
    print(f"Wrote {args.out}")
