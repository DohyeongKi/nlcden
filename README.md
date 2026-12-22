# nlcden

[![PyPI version](https://img.shields.io/pypi/v/nlcden)](https://pypi.org/project/nlcden/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![GitHub](https://img.shields.io/badge/GitHub-DohyeongKi%2Fnlcden-black?logo=github)](https://github.com/DohyeongKi/nlcden)

`nlcden` is a Python package for nearly log-concave (NLC) density
estimation for univariate data. NLC extends log-concave density
estimation by allowing controlled departures from log-concavity. The
package fits NLC density estimators via convex optimization and provides
cross-validation tools for hyperparameter selection. For more details on
the methodology, see the [paper](https://arxiv.org/abs/2612.34126).


## Installation

Install `nlcden` from PyPI:

```bash
pip install nlcden
```


### Optional: MOSEK

[MOSEK](https://www.mosek.com/) is recommended for faster and more
reliable optimization, although it is not required. By default, `nlcden`
uses MOSEK if it is installed; otherwise, it falls back to CLARABEL and
then SCS.

To install `nlcden` with MOSEK support:

```bash
pip install nlcden[mosek]
```

MOSEK is commercial software, but free academic licenses are available
through the [MOSEK Academic Licenses program](https://www.mosek.com/products/academic-licenses/).
After installing the Python package, follow MOSEK's instructions to
obtain a license and set up the license file.


## Quick Start

```python
import numpy as np
from nlcden import NLCDensity

# Generate one-dimensional samples
rng = np.random.default_rng(0)
X = rng.standard_normal(1000)

# Fit an NLC density estimator
nlc_model = NLCDensity(V=1.0)
nlc_model.fit(X)

# Compute the log-likelihood of the samples
log_likelihood = nlc_model.score(X)

# Compute the log-density at new points
X_eval = np.linspace(-3, 3, 100)
log_density = nlc_model.score_samples(X_eval)
```


## API Overview

| Class / Function | Description |
|------------------|-------------|
| `NLCDensity` | Nearly log-concave density estimator |
| `ParameterSearchCV` | Hyperparameter search using K-fold cross-validation |

`NLCDensity` follows a scikit-learn-style estimator interface. Key
methods:

- `fit(X)` — fit the estimator to univariate data
- `score_samples(X)` — evaluate the log-density at given points
- `score(X)` — compute the log-likelihood of the data
- `get_params()` / `set_params()` — get or set estimator parameters


## Hyperparameter

For NLC, `V` is the single hyperparameter. It bounds the total upward
variation of the log-density slope.

```python
nlc_model = NLCDensity(V=1.0)
```

You can also pass a sequence of `V` values to fit multiple NLC density
estimators at once:

```python
nlc_model = NLCDensity(V=[1.0, 2.0, 3.0])

# Equivalent: values are automatically sorted
# nlc_model = NLCDensity(V=[3.0, 1.0, 2.0])

# Disable warm starts
# nlc_model = NLCDensity(V=[1.0, 2.0, 3.0], warm_start=False)

nlc_model.fit(X)

# Values of V for which fitting was successful
print(nlc_model.V_)
```

When multiple values are provided, they are processed in increasing
order, regardless of the order in which they are specified. If fitting
fails for a particular value of `V`, larger values are not tried. After
fitting, the values of `V` for which fitting was successful are stored
in `nlc_model.V_`. The methods `score_samples()` and `score()` return
results only for those values.

By default, the solution obtained for one value of `V` is used to
initialize the optimization for the next value. This warm-start behavior
can be disabled by setting `warm_start=False`.


## Optimization Solver

`nlcden` fits density estimators by solving a convex optimization
problem using CVXPY. By default, the package tries the following solvers
in order: MOSEK (if installed), CLARABEL, and then SCS.

You can override the default behavior with the `solver` argument. You
can pass a single solver name or a list of solver names; when multiple
solvers are given, they are tried in order until one succeeds.

You can display optimization progress by setting `verbose=True`.

```python
# Use a specific solver or fallback sequence
nlc_model = NLCDensity(V=[1.0, 2.0, 3.0], solver="CLARABEL")
# nlc_model = NLCDensity(V=[1.0, 2.0, 3.0], solver=["CLARABEL", "MOSEK"])

# Print optimization progress
# nlc_model = NLCDensity(V=[1.0, 2.0, 3.0], verbose=True)
```


## Rounding

Training data are automatically rounded before fitting. Since the
optimizer repeatedly uses the gaps between consecutive distinct data
values in sorted order, rounding improves numerical stability when
those gaps are very small.

By default, training data are rounded to 3 decimal places. This behavior
can be modified using the `round_digits` argument and can be disabled
by setting `round_digits=None`. Ties are combined, and each distinct
value is weighted by its relative frequency. Fitting requires at least
two distinct data values after rounding.

```python
# Round training data to 2 decimal places
nlc_model = NLCDensity(V=[1.0, 2.0, 3.0], round_digits=2)

# Disable rounding
# nlc_model = NLCDensity(V=[1.0, 2.0, 3.0], round_digits=None)
```

After fitting a density to rounded data, `nlcden` extends its support by
half a rounding unit on each side to account for rounding. It linearly
extrapolates the log-density over the added intervals.


## Integration Grid

During optimization, `nlcden` uses the trapezoidal rule to approximate
the integral of the density being fitted. The `subintervals_per_gap`
argument specifies the number of equal-length trapezoidal panels between
each pair of consecutive distinct training data values in sorted order.
It must be a positive integer and defaults to 2.

```python
nlc_model = NLCDensity(V=1.0, subintervals_per_gap=3)
```

Because the optimizer uses an approximate integral, the fitted function
can have total mass different from one. After optimization, `nlcden`
normalizes the fitted density using its exact integral over the full
support, including the support extensions when rounding is enabled.


## Estimation Methods

`NLCDensity` selects the estimation method through the `method` argument.

| Method | Description |
|---------|-------------|
| `"nlc"` | Nearly log-concave (NLC) density estimation (default) |
| `"lc"` | Log-concave (LC) density estimation (see Samworth (2018) and references therein) |
| `"tv"` | Total variation (TV) regularized density estimation (Koenker and Mizera (2007)) |

LC corresponds to the zero upward variation case (`V=0`) of NLC. For LC,
the estimator ignores `V`.

For TV, `V` bounds the total variation of the log-density slope, which
includes both positive and negative variations. The integration grid
points set by `subintervals_per_gap` also serve as the allowed knots at
which the log-density slope can change. With the default of 2, the grid
contains the distinct training data values and the midpoint of each gap.

```python
# Create an LC density estimator
lc_model = NLCDensity(method="lc")

# Create a TV density estimator
tv_model = NLCDensity(method="tv", V=[1.0, 2.0, 3.0])
```


## Cross-Validation

`nlcden` also provides tools for hyperparameter selection of `V`.
`ParameterSearchCV` performs K-fold cross-validation over a given
sequence of candidate values for `V`. In addition to storing the
cross-validation results, it refits the density estimator on the
full training dataset using the selected value of `V`.

```python
import numpy as np
from nlcden import NLCDensity, ParameterSearchCV

# Generate one-dimensional samples
rng = np.random.default_rng(0)
X = rng.standard_normal(1000)

# Create an NLC density estimator
nlc_model = NLCDensity()

# Perform 5-fold cross-validation
parameter_search = ParameterSearchCV(nlc_model, V=[1.0, 2.0, 3.0], cv=5)
parameter_search.fit(X)

# Cross-validation results
cv_results = parameter_search.cv_results_
best_V = parameter_search.best_V_
best_model = parameter_search.best_estimator_

# Compute the log-likelihood of the samples using the selected model
log_likelihood = parameter_search.score(X)

# Compute the log-density at new points using the selected model
X_eval = np.linspace(-3, 3, 100)
log_density = parameter_search.score_samples(X_eval)
```

For NLC, the fitted density is supported on the range of training data
used for fitting, with an extension when rounding is enabled. During
K-fold cross-validation, some validation data may fall outside the
support of the density fitted on the corresponding training fold and
receive a log-density score of negative infinity. To address this issue,
`nlcden` evaluates validation performance using only those validation data
that have finite log-density scores. When the sample size is sufficiently
large, this excludes only a small fraction of the validation data.

The number of folds can be specified through the `cv` argument. The
randomness used for shuffling data before K-fold splitting can be
controlled by the `random_state` argument. Progress messages during
hyperparameter search can be displayed by setting `verbose=True`.

```python
# Perform 5-fold cross-validation
parameter_search = ParameterSearchCV(nlc_model, V=[1.0, 2.0, 3.0], cv=5)

# Set the random seed for data shuffling before K-fold splitting
# parameter_search = ParameterSearchCV(
#     nlc_model, V=[1.0, 2.0, 3.0], cv=5, random_state=910
# )

# Display progress messages during hyperparameter search
# parameter_search = ParameterSearchCV(
#     nlc_model, V=[1.0, 2.0, 3.0], cv=5, verbose=True
# )
```


### Parallelization

`ParameterSearchCV` also supports parallel hyperparameter search using
`joblib`. The number of parallel jobs can be specified through the
`n_jobs` argument. Setting `n_jobs=-1` uses all available processors.

```python
# Run hyperparameter search using 2 parallel jobs
parameter_search = ParameterSearchCV(
    nlc_model, V=[1.0, 2.0, 3.0], cv=5, n_jobs=2
)

# Use all available processors
# parameter_search = ParameterSearchCV(
#     nlc_model, V=[1.0, 2.0, 3.0], cv=5, n_jobs=-1
# )
```


## Example

We conclude with an example illustrating the use of `nlcden`. The data
are generated from a mixture of shifted lognormal distributions adapted
from (Koenker and Mizera, 2007). Since this distribution exhibits
multiple modes, it provides a useful benchmark for density estimation
methods that allow departures from log-concavity.

```python
import numpy as np
import matplotlib.pyplot as plt

# Mixture of shifted lognormal distributions
MIXTURE_WEIGHTS = np.array([1 / 3, 1 / 3, 1 / 3])
MIXTURE_SHIFTS = np.array([0.4, 1.2, 2.4])
MIXTURE_LOG_MEANS = np.array([0.5, 1.1, 2.6])
MIXTURE_LOG_STANDARD_DEVIATIONS = np.array([0.2, 0.3, 0.2])
N_COMPONENTS = MIXTURE_WEIGHTS.size


class LognormalMixture:
    """Fixed mixture of shifted lognormal distributions."""

    def evaluate(self, x):
        """Evaluate the mixture density at the given points."""
        x = np.asarray(x, dtype=float).ravel()
        component_densities = np.zeros((N_COMPONENTS, x.size), dtype=float)
        for component_idx in range(N_COMPONENTS):
            component_densities[component_idx, :] = self._shifted_lognormal_pdf(
                x,
                MIXTURE_SHIFTS[component_idx],
                MIXTURE_LOG_MEANS[component_idx],
                MIXTURE_LOG_STANDARD_DEVIATIONS[component_idx],
            )

        return np.sum(
            component_densities * MIXTURE_WEIGHTS.reshape(-1, 1), axis=0
        )

    def sample(self, n_samples, *, random_seed=910):
        """Draw and sort a sample from the mixture."""
        rng = np.random.default_rng(seed=random_seed)
        component_indices = rng.choice(
            N_COMPONENTS, size=n_samples, p=MIXTURE_WEIGHTS
        )
        z = rng.standard_normal(size=n_samples)
        x = (
            MIXTURE_SHIFTS[component_indices]
            + np.exp(
                MIXTURE_LOG_MEANS[component_indices]
                + MIXTURE_LOG_STANDARD_DEVIATIONS[component_indices] * z
            )
        )
        return np.sort(x)

    @staticmethod
    def _shifted_lognormal_pdf(x, shift, log_mean, log_standard_deviation):
        density = np.zeros_like(x, dtype=float)
        in_support = x > shift
        shifted_x = x[in_support] - shift
        z = (np.log(shifted_x) - log_mean) / log_standard_deviation
        density[in_support] = (
            LognormalMixture._standard_normal_pdf(z)
            / (log_standard_deviation * shifted_x)
        )
        return density

    @staticmethod
    def _standard_normal_pdf(z):
        return np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)

# Generate simulated data
lognormal_mixture = LognormalMixture()
X = lognormal_mixture.sample(3000, random_seed=910)

# Evaluate the true density on a plotting grid
plot_grid = np.linspace(0, 30, 10000)
true_density = lognormal_mixture.evaluate(plot_grid)

# Plot the histogram of the data together with the true density
plt.figure(figsize=(6.5, 5))
plt.hist(X, bins=30, density=True, color='gray', alpha=0.6)
plt.plot(plot_grid, true_density, label='True density', color='black')
plt.xlabel("x")
plt.ylabel("Density")
plt.title("Lognormal Mixture")
plt.legend()
plt.tight_layout()
plt.show()
```

The histogram of the simulated data and the true density function are
shown below:

![Histogram of Simulated Data and True Density](https://raw.githubusercontent.com/DohyeongKi/nlcden/v0.1.0/docs/images/lognormal_mixture.png)

We fit an NLC density estimator to the data using MOSEK, with `V`
selected via 10-fold cross-validation.

```python
from nlcden import NLCDensity, ParameterSearchCV

# Create an NLC density estimator
nlc_model = NLCDensity(solver="MOSEK")

# Select V using 10-fold cross-validation
parameter_search = ParameterSearchCV(
    nlc_model, V=np.logspace(-1, 2, num=10), cv=10, random_state=910,
    n_jobs=-1
)
parameter_search.fit(X)

# Evaluate the fitted density on the plotting grid
nlc_density = np.exp(parameter_search.score_samples(plot_grid))

# Plot the fitted density together with the true density
plt.figure(figsize=(6.5, 5))
plt.plot(plot_grid, nlc_density, label="NLC estimate", color='red')
plt.plot(plot_grid, true_density, label='True density', color='black')
plt.xlabel("x")
plt.ylabel("Density")
plt.title("Lognormal Mixture")
plt.legend()
plt.tight_layout()
plt.show()
```

The NLC density estimate with the selected value of `V`, together with
the true density, is shown below:

![True Density and Fitted Density](https://raw.githubusercontent.com/DohyeongKi/nlcden/v0.1.0/docs/images/nlc_estimate.png)

The [standalone example](examples/lognormal_mixture.py) regenerates both
figures in `docs/images/`. Run these commands from the repository root
after setting up a MOSEK license. [MOSEK setup](#optional-mosek)

```bash
python -m pip install -e '.[mosek]' matplotlib
python examples/lognormal_mixture.py
```


## Citation

If you use `nlcden` in your research, please cite:

- Ki, D., A. K. H. Kim, and A. Guntuboyina (2026+). Nearly log-concave
density estimation. Available at
[https://arxiv.org/abs/2612.34126](https://arxiv.org/abs/2612.34126).


## References

- Samworth, R. J. (2018). Recent progress in log-concave density
estimation. *Statistical Science*, **33**(4), 493–509.

- Koenker, R., and I. Mizera (2007). Density estimation by total
variation regularization. In *Advances in Statistical Modeling and
Inference*. Volume 3 of *Series in Biostatistics*. pp. 613–633. World
Scientific.
