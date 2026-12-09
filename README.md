# GP Calibration Workbench

Deekshith Basvoju maintains this Python project for Bayesian calibration and Gaussian process surrogates in engineering.

Estimate the fatigue life of a heat-exchanger tube-to-tubesheet joint from simulator runs and a small set of bench tests. How much thermal expansion does the joint restrain? How strongly does it amplify pressure loading? How uncertain is the life of the *next specimen* at a proposed startup?

The worked case uses public, reproducible synthetic data. A cheap two-mode thermal model stands in for a finite-element solver, so you can check every inference against the original simulator on a laptop. The Python package also accepts other deterministic simulators and scalar responses.

## Run the case

From the repository root, use Python 3.11 or newer. The commands below work on macOS and Linux. In Windows PowerShell, replace the activation line with `.\.venv\Scripts\Activate.ps1`.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
benchcal run --data examples/thermal_joint/data --out runs/joint
```

Open `runs/joint/summary.json` for the fitted parameters and validation scores. Open `runs/joint/forecast.csv` for life intervals and the probability of failing by 100,000 cycles at five proposed startups. Each run writes to a new directory.

If you are learning the logic, start with the short [Python walkthrough](examples/thermal_joint/walkthrough.py). It fits the GP, checks the simulation holdout, builds the likelihood, and makes one prediction through the public API.

```sh
python examples/thermal_joint/walkthrough.py
python -m unittest discover -s tests -v
```

## What happened on the example data?

| Check | Reference run |
| --- | --- |
| Error on 32 unseen simulator runs | Engineering trend RMSE **0.1421** log10 cycles. Adding the GP reduced it to **0.0032**. |
| Calibration using 24 specimens at 12 conditions | Thermal restraint **0.674** (90% interval **0.634–0.715**). Pressure factor **1.875** (**1.798–1.952**). |
| Predictions at 10 unseen bench conditions | **18 of 20** specimen lives fell within their 90% intervals. The largest ratio of predicted median to observed life was **1.50**. |
| Dependence between the two parameters | Posterior correlation **−0.51**. An increase in pressure amplification can partly offset a decrease in thermal restraint. |

![Held-out simulator errors, joint posterior mass for the two parameters, and 90% life intervals for independent bench specimens](docs/thermal-joint-results.png)

For a 120 °C swing, a 5 °C/min ramp, and an 11 MPa pressure swing, the estimated chance of failure by 100,000 cycles is **28.8%**. The case notes trace the largest held-out overestimate and show what changes when the assumed model bias is doubled. [Read the case study](examples/thermal_joint/README.md) · [Inspect the five forecasts](examples/thermal_joint/reference/forecast.csv).

## Find the logic you need

| Engineering question | Code to read | Output to inspect |
| --- | --- | --- |
| How do I build a surrogate around an engineering trend? | [Residual GP](src/benchcal/surrogate.py) | `sim_validation.csv` gives reference lives, trend predictions, GP means, and latent intervals for held-out runs. |
| How do replicates, unequal test scatter, and shared model bias enter a likelihood? | [Calibration and conditioning](src/benchcal/calibration.py) | `sensitivity.csv` gives parameter intervals under three discrepancy assumptions. |
| How do I integrate over parameters and check the answer? | [Grid integration](src/benchcal/inference.py) and [Metropolis sampling](src/benchcal/sampling.py) | `posterior_grid.csv` and the grid-refinement check in `summary.json`. Optional `chains.csv` contains every retained draw. |
| How likely is an early failure at a new condition? | [Predictive mixture](src/benchcal/prediction.py) | `forecast.csv` gives latent and individual-specimen intervals. `bench_validation.csv` pairs each held-out specimen with its prediction. |
| Which expensive simulator runs should I add? | [Experimental design](src/benchcal/design.py) | `next_simulations.csv` lists four candidates ranked by uncertainty remaining after each pending run. |
| How do I reproduce the fit? | [Run orchestration](src/benchcal/workflow.py) | `manifest.json` records input hashes, bounds, priors, fitted kernel scales, versions, and seeds. |

For the equations and numerical choices, see [How the calibration works](docs/methods.md). To bring a solver export, see [Data contracts and adaptation](docs/using-your-data.md). A second, short example uses the same API to estimate friction and forecast stroke time in seconds. [Pneumatic valve example](examples/valve_travel.py).

## Reproduce the checks

```sh
# Four independent chains, checked against the low-dimensional grid.
benchcal run --data examples/thermal_joint/data --out runs/chains --mcmc-draws 1600

# Rerun the calibration using the synthetic reference solver directly.
python examples/thermal_joint/audit_surrogate.py --data examples/thermal_joint/data --run runs/joint

# Rebuild the tables from the original generator seed.
benchcal make-data --out runs/regenerated --seed 709
```

To reproduce the figure, install the optional plotting dependency and render the saved tables.

```sh
python -m pip install -e ".[plot]"
python examples/thermal_joint/plot_results.py --run runs/joint --out runs/joint/results.png
```

The documented run used Python 3.12. Its numerical package versions are listed in [reference.txt](requirements/reference.txt). To use those versions, install with `python -m pip install -c requirements/reference.txt -e ".[plot]"`.

## Scope and license

The worked case covers positive, uncensored fatigue lives under a repeated startup cycle. The illustrative coefficients and generated tests support software verification and teaching. A component assessment needs material-specific fatigue data and a verified structural model. Code and synthetic tables use the [MIT license](LICENSE).
