"""Heatmap of communication link availability over time."""
import matplotlib.pyplot as plt
import numpy as np


def plot_comm_links(t, links, labels, n_bins=20, annotate=True):
    """
    t      : (T,) step edges in seconds
    links  : (T-1, n_pairs) bool, links[k] covers t[k] to t[k+1]
    labels : n_pairs strings such as "0-1"
    """
    t = np.asarray(t, dtype=float)
    links = np.asarray(links, dtype=float)
    n_pairs = links.shape[1]
    n_bins = min(n_bins, len(links))

    # Time-weighted fraction of each bin during which each link is up
    chunks = np.array_split(np.arange(len(links)), n_bins)
    dt = np.diff(t)
    frac = np.array([np.average(links[c], axis=0, weights=dt[c]) for c in chunks]).T
    edges = np.append(t[[c[0] for c in chunks]], t[-1]) / 1e6

    with plt.rc_context({"font.family": "serif",
                         "font.serif": ["Times New Roman", "STIXGeneral"],
                         "mathtext.fontset": "stix"}):
        fig, ax = plt.subplots(figsize=(11, 1.4 + 0.45 * n_pairs),
                               layout="constrained")
        mesh = ax.pcolormesh(edges, np.arange(n_pairs + 1), frac, cmap="Blues",
                             vmin=0, vmax=1, edgecolors="black", linewidth=0.6)

        if annotate:
            centers = 0.5 * (edges[:-1] + edges[1:])
            for i in range(n_pairs):
                for x, v in zip(centers, frac[i]):
                    ax.text(x, i + 0.5, f"{v:.2f}", ha="center", va="center",
                            fontsize=8, fontweight="bold",
                            color="white" if v > 0.55 else "black")

        ax.set_yticks(np.arange(n_pairs) + 0.5, labels)
        ax.invert_yaxis()
        ax.tick_params(length=0)
        ax.set_xlabel(r"Time ($10^6$ s)")
        ax.set_ylabel("Link")
        ax.set_title("Fraction of time each communication link is up")
        fig.colorbar(mesh, ax=ax, ticks=np.linspace(0, 1, 5), pad=0.015)
    return fig