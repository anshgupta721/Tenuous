import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gravity_field import coef_table


def plot_grav_error_heatmap(errors, prior_sigma, est_degree, shared_navs=("centralized",),
                            csv_dir=None):
    """RMS (over runs) of error / prior sigma on a degree x signed-order grid.

    errors: {nav: array (runs, crafts, n_coef)} estimate minus truth, mu excluded.
    prior_sigma: 1-D array with mu first, then coefficients.
    shared_navs: navigators whose crafts share one gravity estimate; they get a single
        panel. All other navigators get one panel per craft.
    csv_dir: if given, saves one CSV per navigator (created if missing).
        Rows = parameter (e.g. C2_0, S3_1), columns = craft. Shared navigators
        have a single "shared" column.
    """
    tab = coef_table(est_degree)
    sig = prior_sigma[1:1 + len(tab)]
    param_labels = [f"{kind}{n}_{m}" for (n, m, kind) in tab]

    panels = {}
    nav_cols = {}                                             # {nav: {column label: rms vector}}
    for nav, e in errors.items():
        if nav in shared_navs:
            panels[nav] = e                                   # pooled over crafts
            nav_cols[nav] = {"shared": None}
        else:
            nav_cols[nav] = {}
            for c in range(e.shape[1]):
                panels[f"{nav} craft {c}"] = e[:, c:c + 1]    # keep the craft axis
                nav_cols[nav][f"craft_{c}"] = None

    grids = []
    rms_by_panel = []
    for e in panels.values():
        rms = np.sqrt(((e / sig) ** 2).mean(axis=(0, 1)))
        rms_by_panel.append(rms)
        g = np.full((est_degree + 1, 2 * est_degree + 1), np.nan)
        for val, (n, m, kind) in zip(rms, tab):
            g[n, est_degree + (m if kind == "C" else -m)] = val    # S on negative side
        grids.append(g)

    # ---- save CSVs: one per navigator, parameter = row, craft = column -------
    if csv_dir is not None:
        os.makedirs(csv_dir, exist_ok=True)
        rms_iter = iter(rms_by_panel)                         # same order as panels
        for nav, cols in nav_cols.items():
            df = pd.DataFrame({col: next(rms_iter) for col in cols},
                              index=pd.Index(param_labels, name="parameter"))
            df.to_csv(os.path.join(csv_dir, f"{nav}.csv"), float_format="%.6g")

    # ---- plot ----------------------------------------------------------------
    vmax = max(1.0, np.nanmax(grids))
    fig, axes = plt.subplots(1, len(grids), figsize=(3.6 * len(grids), 3.8),
                             sharey=True, squeeze=False)
    for ax, g, title in zip(axes[0], grids, panels):
        im = ax.imshow(g, origin="lower", aspect="auto", cmap="viridis_r", vmin=0, vmax=vmax,
                       extent=[-est_degree - .5, est_degree + .5, -.5, est_degree + .5])
        ax.set_title(title)
        ax.set_xlabel("Order m (S: m<0, C: m≥0)")
    axes[0, 0].set_ylabel("Degree n")
    fig.colorbar(im, ax=axes.ravel().tolist(), label="RMS error / prior σ")
    return fig