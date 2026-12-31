import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2


def plot_chi2(t, data, dims, title, craft_reduce="mean"):
    """ANEES and tightness ratio per architecture, one column per NEES block.

    Parameters
    ----------
    t : (T,) times in seconds.
    data : {nav: {block: (N_runs, T, n_craft) NEES array}}
        Use the same block keys as `dims`, e.g. "spacecraft", "gravity".
    dims : {block: degrees of freedom for that block}
    title : figure suptitle prefix.
    craft_reduce : "mean" averages NEES over crafts before the run average;
        "none" keeps each craft as its own line (for the appendix).

    Returns
    -------
    fig : matplotlib figure.
    counts : {nav: {block: (T,) valid runs per step}}
    """
    blocks = list(dims.keys())
    navs = list(data.keys())
    fig, axes = plt.subplots(
        2, len(blocks), figsize=(5.5 * len(blocks), 6.5), squeeze=False,
        sharex=True, height_ratios=[3, 2],
    )
    counts = {nav: {} for nav in navs}

    for col, block in enumerate(blocks):
        ax_a, ax_t = axes[0, col], axes[1, col]
        d = dims[block]

        for nav in navs:
            arr = np.asarray(data[nav][block], dtype=float)   # (runs, T, craft)
            if craft_reduce == "mean":
                arr = arr.mean(axis=2, keepdims=True)         # one NEES per run and step
            n_runs = arr.shape[0]

            valid = np.isfinite(arr)
            n = valid.sum(axis=0)                             # (T, craft)
            n_safe = np.where(n > 0, n, np.nan)
            anees = np.where(valid, arr, 0.0).sum(axis=0) / n_safe

            # Pointwise 95% bounds on the average of n chi-square(d) values
            lo = chi2.ppf(0.025, n_safe * d) / n_safe
            hi = chi2.ppf(0.975, n_safe * d) / n_safe
            tight = np.sqrt(anees / d)

            counts[nav][block] = n[:, 0] if craft_reduce == "mean" else n

            for c in range(anees.shape[1]):
                label = nav if craft_reduce == "mean" else f"{nav} craft {c}"
                (line,) = ax_a.plot(t, anees[:, c], label=label)
                color = line.get_color()
                ax_a.fill_between(t, lo[:, c], hi[:, c], color=color, alpha=0.12, lw=0)
                ax_t.plot(t, tight[:, c], color=color)

        ax_a.axhline(d, color="k", lw=0.8)
        ax_a.set_yscale("log")
        ax_a.set_title(f"{title}: {block} (expected {d})")
        ax_a.set_ylabel("ANEES")
        ax_a.grid(alpha=0.3)
        ax_a.legend(fontsize="small")

        ax_t.axhline(1.0, color="k", lw=0.8)
        ax_t.set_ylabel("√(ANEES / d)")
        ax_t.set_xlabel("Time (s)")
        ax_t.grid(alpha=0.3)

    fig.tight_layout()
    return fig, counts