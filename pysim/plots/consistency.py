import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2


def plot_chi2(t, data, dims, title):
    """Plot the run-averaged chi-square statistic, ignoring non-finite values.

    Parameters
    ----------
    t : (T,) array of times in seconds.
    data : {name: (N_runs, T, n_craft) array}
    dims : {name: expected value (degrees of freedom)}
    title : prefix for the subplot titles.

    Returns
    -------
    fig : the matplotlib figure.
    counts : {name: (T, n_craft) int array of valid runs}
    """
    fig, axes = plt.subplots(
        2, len(data), figsize=(5 * len(data), 5.5), squeeze=False,
        sharex=True, height_ratios=[3, 1],
    )
    counts = {}

    for (ax, ax_n), (name, arr) in zip(axes.T, data.items()):
        d = dims[name]
        n_runs, _, n_craft = arr.shape

        valid = np.isfinite(arr)  # excludes inf as well as NaN
        n = valid.sum(axis=0)     # (T, n_craft)
        counts[name] = n
        n_safe = np.where(n > 0, n, np.nan)  # leaves a gap if no runs are valid

        mean = np.where(valid, arr, 0.0).sum(axis=0) / n_safe
        lower = chi2.ppf(0.025, n_safe * d) / n_safe
        upper = chi2.ppf(0.975, n_safe * d) / n_safe

        complete = valid.all(axis=1).sum(axis=0)  # runs valid at every time step

        for i in range(n_craft):
            (line,) = ax.plot(t, mean[:, i], label=f"craft {i}")
            color = line.get_color()
            ax.fill_between(t, lower[:, i], upper[:, i], color=color, alpha=0.15, lw=0)
            ax_n.plot(t, n[:, i], color=color)

            # print(
            #     f"{name}, craft {i}: valid runs per step "
            #     f"min {n[:, i].min()}, final {n[-1, i]}, of {n_runs}; "
            #     f"{complete[i]} valid at all steps"
            # )

        ax.axhline(d, color="k", lw=0.8)
        ax.set_yscale("log")
        ax.set_title(f"{title}: {name} (expected {d})")
        ax.legend(fontsize="small")

        ax_n.set_ylim(0, n_runs * 1.05)
        ax_n.set_ylabel("Valid runs")
        ax_n.set_xlabel("Time (s)")

    fig.tight_layout()
    return fig, counts