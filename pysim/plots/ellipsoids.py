import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from scipy.stats import chi2

def ellipsoid_surface(center, cov3, n_sigma=None, conf=0.9973, n=30):
    """Surface points of the confidence ellipsoid of a 3x3 covariance."""
    # Scale for 3 dof: use a chi-square quantile (conf) unless n_sigma is given
    k = n_sigma if n_sigma is not None else np.sqrt(chi2.ppf(conf, df=3))
    w, V = np.linalg.eigh(cov3)
    w = np.clip(w, 0.0, None)                 # guard against tiny negatives
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, n), np.linspace(0, np.pi, n))
    sphere = np.stack([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)])
    pts = (V * (k * np.sqrt(w))) @ sphere.reshape(3, -1)
    pts = pts.reshape(3, n, n) + np.asarray(center)[:, None, None]
    return pts


def plot_ellipsoids(nav, est, truth, cov, snap_idx, craft, run=0,
                    which="pos", conf=0.9973, title=None):
    """
    est, truth: (T, craft, ...) arrays for one run
    cov: (n_snaps, craft, EST, EST) full covariances
    snap_idx: step index for each snapshot
    which: "pos" -> states 0:3, "vel" -> states 3:6
    """
    sl = slice(0, 3) if which == "pos" else slice(3, 6)
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(projection="3d")

    for j, k in enumerate(snap_idx):
        c = est[k, craft, sl]
        P = cov[j, craft, sl, sl]
        X, Y, Z = ellipsoid_surface(c, P, conf=conf)
        ax.plot_surface(X, Y, Z, alpha=0.15, linewidth=0)
        ax.scatter(*truth[k, craft, sl], marker="x", color="k")   # truth
        ax.scatter(*c, marker=".", color="r")                     # estimate

    ax.plot(*est[:, craft, sl].T, lw=0.5, color="r", label="estimate")
    ax.plot(*truth[:, craft, sl].T, lw=0.5, color="k", label="truth")
    ax.set_title(title or f"[{nav}] {which} {conf:.2%} ellipsoids, craft {craft}, run {run}")
    ax.legend()
    ax.set_box_aspect((1, 1, 1))
    return fig