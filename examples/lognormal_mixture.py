"""Generate the README plots for a shifted lognormal mixture."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from nlcden import NLCDensity, ParameterSearchCV


class LognormalMixture:
    n_components = 3
    mix_w = np.array([1/3, 1/3, 1/3])
    mix_gamma = np.array([0.4, 1.2, 2.4])
    mix_mu = np.array([0.5, 1.1, 2.6])
    mix_sigma = np.array([0.2, 0.3, 0.2])

    def evaluate(self, x):
        x = np.asarray(x, dtype=float).ravel()
        density = np.zeros((LognormalMixture.n_components, x.size), dtype=float)
        for mix_idx in range(LognormalMixture.n_components):
            density[mix_idx, :] = self._shifted_lognormal_pdf(
                x, LognormalMixture.mix_gamma[mix_idx],
                LognormalMixture.mix_mu[mix_idx],
                LognormalMixture.mix_sigma[mix_idx]
            )

        return np.sum(density * LognormalMixture.mix_w.reshape(-1, 1), axis=0)

    def _phi(self, z):
        return np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)

    def _shifted_lognormal_pdf(self, x, gamma, mu, sigma):
        density = np.zeros_like(x, dtype=float)
        in_support = x > gamma
        shifted_x = x[in_support] - gamma
        z = (np.log(shifted_x) - mu) / sigma
        density[in_support] = self._phi(z) / (sigma * shifted_x)
        return density

    def sample(self, n_samples, random_seed=2026):
        rng = np.random.default_rng(seed=random_seed)
        comp_idx = rng.choice(
            LognormalMixture.n_components,
            size=n_samples, p=LognormalMixture.mix_w
        )
        z = rng.standard_normal(size=n_samples)
        x = (
            LognormalMixture.mix_gamma[comp_idx]
            + np.exp(
                LognormalMixture.mix_mu[comp_idx]
                + LognormalMixture.mix_sigma[comp_idx] * z
            )
        )
        return np.sort(x)


def main():
    lognormal_mixture = LognormalMixture()
    X = lognormal_mixture.sample(3000, random_seed=2026)

    plot_grid = np.linspace(0, 30, 10000)
    true_density = lognormal_mixture.evaluate(plot_grid)

    nlc_model = NLCDensity(solver="MOSEK")

    parameter_search = ParameterSearchCV(
        nlc_model, V=np.logspace(-1, 2, num=10), cv=10, random_state=2026,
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
