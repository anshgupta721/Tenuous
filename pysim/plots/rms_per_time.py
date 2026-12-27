import matplotlib.pyplot as plt
import numpy as np
from gravity_field import coef_table


def plot_grav_error_vs_time(errors_t, t, prior_sigma, est_degree, degrees=(2,)):
    """errors_t: {nav: (runs, T, crafts, n_coef)} estimate minus truth, mu excluded."""
    tab = coef_table(est_degree)
    deg = np.array([n for n, _, _ in tab])
    sig = prior_sigma[1 : 1 + len(tab)]

    fig, axes = plt.subplots(
        1, len(degrees), figsize=(5 * len(degrees), 4), squeeze=False
    )
    for ax, n in zip(axes[0], degrees):
        for nav, e in errors_t.items():
            z2 = ((e / sig) ** 2)[..., deg == n]
            rms = np.sqrt(z2.mean(axis=(2, 3)))  # (runs, T)
            lo, med, hi = np.nanpercentile(rms, [5, 50, 95], axis=0)
            ax.plot(t, med, label=nav)
            # ax.fill_between(t, lo, hi, alpha=0.2)
        ax.axhline(1, color="k", ls=":", lw=0.8)
        ax.set_title(f"Degree {n}")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("RMS error / prior σ")
    axes[0, 0].legend()
    return fig
