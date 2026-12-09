# Working on the project

Create a virtual environment, install `python -m pip install -e .` and run `python -m unittest discover -s tests -v` from the repository root. Tests use the standard-library runner. The GitHub Actions workflow also exercises the installed `benchcal` command on Python 3.11, 3.12, and 3.13.

For a numerical change, identify a case with a known answer. The current tests compare the correlated likelihood with a multivariate normal, the posterior with a truncated normal, and the conditional prediction with the Gaussian block formula. Changes to physical units or uncertainty conventions belong in the case notes and the CSV contract.

To contribute another case, keep its physical model and data generation separate from the calibration package's general numerical routines. The [valve example](examples/valve_travel.py) is the smallest complete example.

## Publish your copy from a source archive

After extracting the archive, run the following from the directory containing `pyproject.toml`. The final command requires an authenticated GitHub CLI account and creates a public repository under that account.

```sh
git init -b main
git add .
git commit -m "Add GP calibration workbench and engineering examples"
gh repo create gp-calibration-workbench --public --source=. --remote=origin --push \
  --description "Bayesian calibration and Gaussian process surrogates for engineering test data. Maintained by Deekshith Basvoju."
```

For an existing empty GitHub repository, use its remote URL and push the `main` branch.
