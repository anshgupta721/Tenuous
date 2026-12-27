import matplotlib.pyplot as plt
import numpy as np
from gravity_field import coef_table


def plot_grav_error_vs_degree(errors, prior_sigma, est_degree):
    """errors: {nav: (runs, crafts, n_coef)} final-time estimate minus truth, mu excluded."""
    tab = coef_table(est_degree)
    deg = np.array([n for n, _, _ in tab])
    sig = prior_sigma[1 : 1 + len(tab)]
    degrees = np.arange(2, est_degree + 1)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for nav, e in errors.items():
        z2 = (e / sig) ** 2  # normalized squared error
        per_run = np.array(
            [np.sqrt(z2[..., deg == n].mean(axis=(1, 2))) for n in degrees]
        )
        lo, med, hi = np.nanpercentile(
            per_run, [5, 50, 95], axis=1
        )  # (degree, runs) -> over runs
        ax.plot(degrees, med, marker="o", linestyle="none", label=nav)
        # ax.fill_between(degrees, lo, hi, alpha=0.2)

    ax.axhline(1, color="k", ls=":", lw=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("Degree n")
    ax.set_ylabel("RMS error / prior σ")
    ax.legend()
    ax.grid(alpha=0.3)
    return fig
