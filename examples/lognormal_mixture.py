"""Generate the README plots for a shifted lognormal mixture."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from nlcden import NLCDensity, ParameterSearchCV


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


def main():
    lognormal_mixture = LognormalMixture()
    X = lognormal_mixture.sample(3000, random_seed=910)

    plot_grid = np.linspace(0, 30, 10000)
    true_density = lognormal_mixture.evaluate(plot_grid)

    nlc_model = NLCDensity(solver="MOSEK")

    parameter_search = ParameterSearchCV(
        nlc_model, V=np.logspace(-1, 2, num=10), cv=10, random_state=910,
        n_jobs=-1
    )
    parameter_search.fit(X)

    nlc_density = np.exp(parameter_search.score_samples(plot_grid))

    histogram = Figure(figsize=(6.5, 5))
    ax = histogram.subplots()
    ax.hist(X, bins=30, density=True, color="gray", alpha=0.6)
    ax.plot(plot_grid, true_density, label="True density", color="black")
    ax.set(xlabel="x", ylabel="Density", title="Lognormal Mixture")
    ax.legend()

    comparison = Figure(figsize=(6.5, 5))
    ax = comparison.subplots()
    ax.plot(plot_grid, nlc_density, label="NLC estimate", color="red")
    ax.plot(plot_grid, true_density, label="True density", color="black")
    ax.set(xlabel="x", ylabel="Density", title="Lognormal Mixture")
    ax.legend()

    output_dir = Path(__file__).resolve().parents[1] / "docs" / "images"
    output_dir.mkdir(parents=True, exist_ok=True)
    for figure, filename in (
        (histogram, "lognormal_mixture.png"), (comparison, "nlc_estimate.png")
    ):
        figure.tight_layout()
        figure.savefig(output_dir / filename)

    print(f"Selected V = {parameter_search.best_V_:.6g}")
    print(f"Saved figures to {output_dir}")


if __name__ == "__main__":
    main()
