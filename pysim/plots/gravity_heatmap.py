import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gravity_field import coef_table


def plot_grav_error_heatmap(
    errors, prior_sigma, est_degree, shared_navs=("centralized",), csv_dir=None
):
    """RMS (over runs) of error / prior sigma as lower-triangular C and S tables.

    errors: {nav: array (runs, crafts, n_coef)} estimate minus truth, mu excluded.
    prior_sigma: 1-D array with mu first, then coefficients.
    shared_navs: navigators whose crafts share one gravity estimate; they get a single
        panel row. All other navigators get one row per craft.
    csv_dir: if given, saves one CSV per navigator (created if missing).
        Rows = parameter (e.g. C2_0, S3_1), columns = craft. Shared navigators
        have a single "shared" column.
    """
    tab = coef_table(est_degree)
    sig = prior_sigma[1 : 1 + len(tab)]
    param_labels = [f"{kind}{n}_{m}" for (n, m, kind) in tab]

    panels = {}
    nav_cols = {}  # {nav: [column labels]}
    for nav, e in errors.items():
        if nav in shared_navs:
            panels[nav] = e  # pooled over crafts
            nav_cols[nav] = ["shared"]
        else:
            nav_cols[nav] = []
            for c in range(e.shape[1]):
                panels[f"{nav} craft {c}"] = e[:, c : c + 1]  # keep the craft axis
                nav_cols[nav].append(f"craft_{c}")

    size = est_degree + 1
    grids = []  # one (C grid, S grid) pair per panel
    rms_by_panel = []
    for e in panels.values():
        rms = np.sqrt(((e / sig) ** 2).mean(axis=(0, 1)))
        rms_by_panel.append(rms)
        g = {"C": np.full((size, size), np.nan), "S": np.full((size, size), np.nan)}
        for val, (n, m, kind) in zip(rms, tab):
            g[kind][n, m] = val
        grids.append((g["C"], g["S"]))

    # ---- save CSVs: one per navigator, parameter = row, craft = column -------
    if csv_dir is not None:
        os.makedirs(csv_dir, exist_ok=True)
        rms_iter = iter(rms_by_panel)  # same order as panels
        for nav, cols in nav_cols.items():
            df = pd.DataFrame(
                {col: next(rms_iter) for col in cols},
                index=pd.Index(param_labels, name="parameter"),
            )
            df.to_csv(os.path.join(csv_dir, f"{nav}.csv"), float_format="%.6g")

    # ---- plot ----------------------------------------------------------------
    vmax = max(1.0, np.nanmax(grids))  # one scale, so all tables are comparable
    shading_cutoff = 0.5 * vmax
    side = max(5.0, 0.6 * size)  # inches, keeps the cell text readable
    fig, axes = plt.subplots(
        len(grids),
        2,
        figsize=(2.3 * side, side * len(grids)),
        layout="constrained",
        squeeze=False,
    )
    ticks = np.arange(size)
    bounds = np.arange(-0.5, size, 1)

    for row, pair, name in zip(axes, grids, panels):
        for ax, g, kind in zip(row, pair, ("C", "S")):
            im = ax.imshow(g, cmap="Blues", vmin=0.0, vmax=vmax)

            # numeric annotations inside the cells
            for (i, j), val in np.ndenumerate(g):
                if not np.isnan(val):
                    ax.text(
                        j,
                        i,
                        f"{val:.2f}",
                        ha="center",
                        va="center",
                        color="white" if val > shading_cutoff else "black",
                    )

            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.set_xticks(bounds, minor=True)
            ax.set_yticks(bounds, minor=True)
            ax.grid(which="minor", color="black", linestyle="-", linewidth=2)
            ax.spines[:].set_visible(False)
            ax.set_title(rf"{name}: RMS Error / Prior $\sigma$ in ${kind}[l,m]$")
            fig.colorbar(im, ax=ax, shrink=0.8)

    return fig