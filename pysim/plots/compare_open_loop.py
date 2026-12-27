"""Compare open-loop CI against the independent and centralized filters."""

import os

import matplotlib.pyplot as plt
import numpy as np

NAVS = ("independent", "open_ci", "centralized")
COLORS = {"independent": "C0", "open_ci": "C1", "centralized": "C2"}


def _stack(dicts, nav, key):
    return np.asarray([d[nav][key] for d in dicts])


def compare_navs(dicts, true_fields, prior_sigma, craft_states, save_dir=None):
    """Plot gravity accuracy and consistency for the three navigators.

    Errors are divided by the prior sigma, so 1.0 means "no better than the prior".
    mu is left out of the RMS (as in the other error plots) but is part of NEES.
    """
    t = np.asarray(dicts[0]["independent"]["t"])
    n_grav = prior_sigma.size
    scale = prior_sigma[1:]
    truth = true_fields[:, None, None, 1:n_grav]
    first = craft_states + 1  # first gravity coefficient after mu

    est, var, actual, nees = {}, {}, {}, {}
    for nav in NAVS:
        est[nav] = _stack(dicts, nav, "estimates")  # (runs, T, craft, state)
        var[nav] = _stack(dicts, nav, "var")
        err = (est[nav][..., first:] - truth) / scale
        actual[nav] = np.sqrt(np.mean(err**2, axis=(0, 3)))  # (T, craft)
        nees[nav] = _stack(dicts, nav, "nees_grav_par").mean(axis=0)  # (T, craft)

    n_runs, _, crafts, _ = est["independent"].shape

    fig, axes = plt.subplots(
        2,
        crafts,
        figsize=(4 * crafts, 7),
        sharex=True,
        sharey="row",
        squeeze=False,
        layout="constrained",
    )
    for c in range(crafts):
        for nav in NAVS:
            color = COLORS[nav]
            axes[0, c].plot(t, actual[nav][:, c], color=color, label=nav)
            axes[1, c].plot(t, nees[nav][:, c], color=color, label=nav)
        axes[1, c].axhline(n_grav, color="k", ls=":", label="expected")
        axes[0, c].set_title(f"craft {c}")
        axes[0, c].set_yscale("log")
        axes[1, c].set_yscale("log")
        axes[1, c].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("RMS error / prior sigma")
    axes[1, 0].set_ylabel("Gravity NEES (mean over runs)")
    axes[1, 0].legend()
    fig.suptitle(f"Open-loop CI comparison, {n_runs} runs")

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fig.savefig(os.path.join(save_dir, "open_loop_comparison.png"), dpi=150)

    _print_checks(dicts, est, var, craft_states)
    return fig

def _print_checks(dicts, est, var, craft_states):
    """Properties that must hold if open loop really does not feed back."""
    sc_diff = np.abs(
        est["open_ci"][..., :craft_states] - est["independent"][..., :craft_states]
    ).max()
    print(f"\nmax |open_ci - independent|, position/velocity: {sc_diff:.3e} (expect 0)")

    graph = _stack(dicts, "independent", "graph").astype(bool)  # (runs, T-1, n, n)
    linked = (graph & ~np.eye(graph.shape[-1], dtype=bool)).any(axis=-1)
    diff = np.abs(
        est["open_ci"][..., craft_states:] - est["independent"][..., craft_states:]
    )
    diff = (diff / np.sqrt(var["independent"][..., craft_states:]))[:, 1:]

    if (~linked).any():
        print(f"max gravity difference with no links: {diff[~linked].max():.3e} sigma (expect ~0)")
    else:
        print("every craft had a link at every step, so the no-link check was skipped")
    for c, share in enumerate(linked.mean(axis=(0, 1))):
        print(f"craft {c}: had at least one link in {share:.1%} of steps")

    nees_full = _stack(dicts, "open_ci", "nees_full")
    bad = np.count_nonzero(~np.isfinite(nees_full) | (nees_full < 0))
    print(f"open_ci full-state NEES: {bad} of {nees_full.size} values NaN, inf or negative")