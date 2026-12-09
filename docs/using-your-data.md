# Bring your own runs and observations

## Reuse the fatigue example with a solver export

Create four CSV tables with the filenames below. Each simulator row contains the operating controls and the parameter settings *used in that run*. Each bench row contains the controls, the measured life, and an estimate of specimen scatter. The two unknown parameters are inferred jointly from all calibration rows.

| File | Required columns | Role |
| --- | --- | --- |
| `sim_train.csv` | `swing_c,ramp_c_min,pressure_mpa,thermal_restraint,pressure_factor,cycles` | Fits the residual GP and its hyperparameters. |
| `sim_test.csv` | Same as `sim_train.csv` | Scores the emulator at reserved solver inputs. |
| `bench_calibration.csv` | `condition_id,specimen_id,swing_c,ramp_c_min,pressure_mpa,cycles,sd_log10,event` | Fits the shared parameters and conditions the discrepancy. |
| `bench_validation.csv` | Same as `bench_calibration.csv` | Checks predictions for independent operating conditions. |
| `prediction_conditions.csv` *(optional)* | `condition_id,swing_c,ramp_c_min,pressure_mpa,sd_log10` | Produces forecasts for proposed operating points. |

The reader matches columns by name. Supply raw positive `cycles`. It applies `log10` exactly once. Use `event=failure` for completed fatigue failures. A test stopped before failure provides a lower bound on life and needs a survival likelihood. The reader rejects it so a runout cannot silently become a failure time.

| Quantity | Meaning | Domain in the worked case |
| --- | --- | --- |
| `swing_c` | Startup temperature **change**, in °C | 60–180 |
| `ramp_c_min` | Heating rate, in °C/min | 1–12 |
| `pressure_mpa` | Pressure change over the cycle, in MPa | 2–14 |
| `thermal_restraint` | Fraction of free thermal expansion converted to elastic stress | 0.45–0.95 |
| `pressure_factor` | Multiplier on nominal pressure stress range | 1.2–2.7 |
| `sd_log10` | One standard deviation of a specimen observation in log10 cycles | Positive and supplied per row |
| `condition_id` / `specimen_id` | A nominal load condition / one individual tested specimen | Reuse a condition ID across replicates. Give every specimen a distinct ID. |

Split simulator input settings before fitting the GP. For bench splits, keep replicates of an operating condition together. If lot, rig, or campaign effects could transfer information between splits, reserve whole groups upstream. The CSV checks detect identical simulator inputs, repeated specimen IDs, shared condition IDs, and identical bench controls across splits. Where commands were recorded with floating-point jitter, assign stable nominal condition IDs before splitting.

Use test characterization or independent repeatability data to estimate `sd_log10`. A one-sigma multiplicative life factor of 1.25 corresponds to `log10(1.25)`, about 0.097. If the inputs are already logged, convert the response back to cycles for these CSVs, or call the Python API directly on your chosen response scale.

```sh
benchcal run --data my_exports --out runs/my_joint
benchcal run --data my_exports --out runs/my_startups --queries proposed_startups.csv --target-cycles 150000
benchcal run --data my_exports --out runs/prior_check --prior uniform
```

Keep the five physical bounds consistent with the scope of the new solver. For an expanded domain, update the case definition and add simulator support in the expanded region. A point can lie inside the box and still be poorly supported by local training data. Examine held-out errors and candidate conditional standard deviations around the intended operating region. [Case definition](../src/benchcal/thermal_joint.py) · [CSV validation](../src/benchcal/tables.py).

## Adapt to another response or digital twin

The standalone valve example fits synthetic opening-stroke time from supply pressure and an unknown friction-equivalent pressure. Its response and uncertainty are in seconds. It uses the same calibrator, prior, and predictive code. Run it directly.

```sh
python examples/valve_travel.py
```

1. Define a `Box` for measured controls and another for unknown parameters. Construct simulator inputs as `controls.join(parameters)` in that column order.
2. Load a matrix of simulator inputs and a vector of simulator outputs. `ResidualGP.fit` accepts a callable engineering trend. Omitting the callable fits a constant-mean GP through residual centering.
3. Construct `Observations(x, y, sd)` on your response scale. Choose the discrepancy amplitude in the same units and its lengths as fractions of the control ranges. Fix their values using engineering knowledge or inspect sensitivity across plausible values.
4. Call `grid_posterior(cal.log_likelihood, prior, size=...)` for a small parameter count. For a larger calibration, the general `metropolis` function returns draws with shape `(chains, draws, parameters)`. The example command-line report always computes its two-dimensional grid.
5. For a fixed parameter vector, `cal.conditional(theta, controls_new)` returns a latent mean vector and joint covariance. Pass `observation_sd` to forecast a future measurement. `PredictiveMixture.from_grid` integrates over a grid posterior. To use retained MCMC draws, pass `chains.values.reshape(-1, len(parameters))` to `PredictiveMixture.from_parameters(draws, cal, controls_new, observation_sd=...)`. Equal weights include repeated states from rejected proposals.

For an existing surrogate, implement one method. Given an `(n, d)` input matrix, `joint(inputs)` returns an `(n,)` mean and an `(n, n)` symmetric latent covariance in squared response units. A deterministic analytic solver supplies its predictions and an all-zero covariance. The runnable [direct-solver audit](../examples/thermal_joint/audit_surrogate.py) uses this interface.

The example assumes one scalar response and a common parameter vector across specimens. Correlated sensor channels, censored life tests, unknown noise scales, and heat-to-heat variability change the likelihood. The block-conditioning and likelihood functions are adjacent in [calibration.py](../src/benchcal/calibration.py).
