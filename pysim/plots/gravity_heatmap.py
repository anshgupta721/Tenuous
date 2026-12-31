import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gravity_field import coef_table


def save_tikz_heatmap(path, pair, name, vmax, shading_cutoff, cmap_name="Blues"):
    """Write one panel (C and S tables plus a colorbar) as a tikzpicture."""
    cmap = plt.get_cmap(cmap_name)
    size = pair[0].shape[0]
    safe_name = name.replace("_", r"\_")

    def color(frac):
        r, g, b, _ = cmap(min(max(frac, 0.0), 1.0))
        return f"{{rgb,1:red,{r:.3f};green,{g:.3f};blue,{b:.3f}}}"

    lines = [r"\begin{tikzpicture}[x=0.9cm, y=0.9cm, font=\small]"]

    for k, (grid, kind) in enumerate(zip(pair, ("C", "S"))):
        lines.append(rf"\begin{{scope}}[shift={{({k * (size + 2)},0)}}]")

        for (n, m), val in np.ndenumerate(grid):
            if np.isnan(val):
                continue
            text = "white" if val > shading_cutoff else "black"
            lines.append(
                rf"\fill[fill={color(val / vmax)}] ({m},{-n}) rectangle ++(1,-1);"
            )
            lines.append(
                rf"\node[text={text}] at ({m + 0.5},{-n - 0.5}) {{{val:.2f}}};"
            )

        lines.append(rf"\draw[line width=1pt] (0,0) grid ({size},{-size});")

        for i in range(size):
            lines.append(rf"\node[left] at (0,{-i - 0.5}) {{{i}}};")
            lines.append(rf"\node[below] at ({i + 0.5},{-size}) {{{i}}};")

        lines.append(
            rf"\node at ({size / 2},0.6) "
            rf"{{{safe_name}: RMS error / prior $\sigma$ in ${kind}[l,m]$}};"
        )
        lines.append(r"\end{scope}")

    # colorbar, built from thin strips
    x0 = 2 * size + 3
    steps = 100
    h = size / steps
    for i in range(steps):
        y = -size + i * h
        lines.append(
            rf"\fill[fill={color((i + 0.5) / steps)}] "
            rf"({x0},{y:.4f}) rectangle ({x0 + 0.5},{y + h:.4f});"
        )
    lines.append(rf"\draw ({x0},0) rectangle ({x0 + 0.5},{-size});")
    for frac in np.linspace(0, 1, 5):
        y = -size + frac * size
        lines.append(
            rf"\draw ({x0 + 0.5},{y:.4f}) -- ++(0.15,0) node[right] {{{frac * vmax:.2f}}};"
        )

    lines.append(r"\end{tikzpicture}")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

def plot_grav_error_heatmap(
    errors,
    prior_sigma,
    est_degree,
    shared_navs=("centralized",),
    csv_dir=None,
    save_dir="plots/heatmaps",
):
    """RMS (over runs) of error / prior sigma as lower-triangular C and S tables.

    errors: {nav: array (runs, crafts, n_coef)} estimate minus truth, mu excluded.
    prior_sigma: 1-D array with mu first, then coefficients.
    shared_navs: navigators whose crafts share one gravity estimate; they get a single
        figure. All other navigators get one figure per craft.
    csv_dir: if given, saves one CSV per navigator (created if missing).
        Rows = parameter (e.g. C2_0, S3_1), columns = craft. Shared navigators
        have a single "shared" column.
    save_dir: folder for the figures (created if missing).

    Returns the list of saved figure paths.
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

    # ---- plot: one figure per panel ------------------------------------------
    vmax = max(1.0, np.nanmax(grids))  # one scale, so all figures are comparable
    shading_cutoff = 0.5 * vmax
    side = max(5.0, 0.6 * size)  # inches, keeps the cell text readable
    ticks = np.arange(size)
    bounds = np.arange(-0.5, size, 1)
    os.makedirs(save_dir, exist_ok=True)

    paths = []
    for pair, name in zip(grids, panels):
        fig, axes = plt.subplots(1, 2, figsize=(2.3 * side, side), layout="constrained")

        for ax, g, kind in zip(axes, pair, ("C", "S")):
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

        path = os.path.join(save_dir, f"{name.replace(' ', '_')}.png")
        fig.savefig(path, dpi=200)
        plt.close(fig)
        paths.append(path)
        
        tikz_path = os.path.splitext(path)[0] + ".tex"
        save_tikz_heatmap(tikz_path, pair, name, vmax, shading_cutoff)
        paths.append(tikz_path)

    return paths
