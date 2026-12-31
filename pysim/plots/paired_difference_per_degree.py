import matplotlib.pyplot as plt
import numpy as np
from gravity_field import coef_table


def plot_paired_diff_vs_degree(errors, prior_sigma, est_degree,
                               reference="centralized", n_boot=5000, seed=0):
    tab = coef_table(est_degree)
    deg = np.array([n for n, _, _ in tab])
    sig = prior_sigma[1 : 1 + len(tab)]
    degrees = np.arange(2, est_degree + 1)
    rng = np.random.default_rng(seed)

    def per_run_rms(e):
        z2 = (e / sig) ** 2
        return np.array([np.sqrt(z2[..., deg == n].mean(axis=(1, 2))) for n in degrees]).T  # (runs, degrees)

    ref = per_run_rms(errors[reference])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    offsets = np.linspace(-0.15, 0.15, max(len(errors) - 1, 1))
    k = 0
    for nav, e in errors.items():
        if nav == reference:
            continue
        d = per_run_rms(e) - ref                      # (runs, degrees), paired per run
        mean = d.mean(axis=0)
        idx = rng.integers(0, d.shape[0], size=(n_boot, d.shape[0]))
        boot = d[idx].mean(axis=1)                     # (n_boot, degrees)
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        x = degrees + offsets[k]
        ax.errorbar(x, mean, yerr=[mean - lo, hi - mean], fmt="o", capsize=3, label=nav)
        k += 1

    ax.axhline(0, color="k", ls=":", lw=0.8)
    ax.set_xlabel("Degree n")
    ax.set_ylabel(f"RMS/σ minus {reference} (paired, mean ± 95% CI)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig