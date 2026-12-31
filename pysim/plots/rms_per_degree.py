import matplotlib.pyplot as plt
import numpy as np
from gravity_field import coef_table


def plot_grav_error_vs_degree(errors, prior_sigma, est_degree):
    """errors: {nav: (runs, crafts, n_coef)} final-time estimate minus truth, mu excluded.

    Markers show the median over runs of the per-run RMS (normalized by prior sigma);
    shaded bands show the 5th to 95th percentile across runs.
    """
    tab = coef_table(est_degree)
    deg = np.array([n for n, _, _ in tab])
    sig = prior_sigma[1 : 1 + len(tab)]
    degrees = np.arange(2, est_degree + 1)

    navs = list(errors.keys())
    offsets = np.linspace(-0.15, 0.15, max(len(navs), 2))[: len(navs)]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for off, nav in zip(offsets, navs):
        e = errors[nav]
        z2 = (e / sig) ** 2
        # per_run[d, r]: RMS over orders and crafts for degree d in run r
        per_run = np.array(
            [np.sqrt(np.nanmean(z2[..., deg == n], axis=(1, 2))) for n in degrees]
        )
        lo, med, hi = np.nanpercentile(per_run, [5, 50, 95], axis=1)
        x = degrees + off
        line, = ax.plot(x, med, marker="o", ls="none", label=nav)
        ax.errorbar(x, med, yerr=[med - lo, hi - med], fmt="none",
                    ecolor=line.get_color(), capsize=3, alpha=0.8)

    ax.axhline(1, color="k", ls=":", lw=0.8)
    ax.set_xticks(degrees)
    ax.set_xlabel("Degree n")
    ax.set_ylabel("RMS error / prior σ")
    ax.set_title("Final-time gravity error by degree (median, 5–95% across runs)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig