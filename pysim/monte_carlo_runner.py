"""Run the simulation entry point."""
import os
for var in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import threading
threading.stack_size(128 * 1024 * 1024)  # 256 MB per new thread

import numpy as np
import matplotlib.pyplot as plt

from config import PlotConfig
from plots.orbit_3d import plot_orbit_3d
from plots.three_sigma import plot_run_overlay
from plots.consistency import plot_chi2
from plots.gravity_heatmap import plot_grav_error_heatmap
from plots.compare_open_loop import compare_navs

from gravity_field import (
    load_gravity_field,
    load_gravity_field_covariance,
    length_from_degree,
    degree_from_length,
    gravity_state_names,
)
from plots.rms_per_degree import plot_grav_error_vs_degree
from plots.rms_per_time import plot_grav_error_vs_time
import os
from concurrent.futures import ThreadPoolExecutor

from scipy.linalg import block_diag

from pyfrontend import pysim_runner  # pylint: disable=no-name-in-module  # type: ignore[attr-defined]

# OUTPUT_CSV = "sim_output.csv"


def one_run(
    run,
    base_seed,
    epoch_0,
    x_0,
    p0,
    q0,
    nominal_gravity,
    nominal_gravity_cov,
    nominal_est,
    t_span,
    dt,
    save_every,
    full_cov,
    high_coeffs,
):
    crafts, craft_states = x_0.shape
    seed = base_seed + run
    rng = np.random.default_rng(seed)

    true_gravity = rng.multivariate_normal(nominal_gravity, nominal_gravity_cov)
    # true_gravity[nominal_est.shape[1]:] = 0.0
    sc_noise = np.array(
        [
            rng.multivariate_normal(
                np.zeros(craft_states), p0[c, :craft_states, :craft_states]
            )
            for c in range(crafts)
        ]
    )
    est_x_0 = np.concatenate((x_0 + sc_noise, nominal_est), axis=1)

    # Sampled low-degree terms plus fixed high-degree terms (truth only)
    full_truth = np.concatenate((true_gravity, high_coeffs))

    print("Starting a rust sim")
    out = pysim_runner(
        epoch_0,
        x_0,
        est_x_0,
        p0,
        q0,
        full_truth,
        list(t_span),
        dt,
        save_every,
        full_cov,
        seed,
    )
    return out, true_gravity


def run_monte_carlo(
    n_runs,
    epoch_0,
    x_0,
    p0,
    q0,
    estimated_degree,
    nominal_gravity,
    nominal_gravity_cov,
    t_span,
    dt,
    save_every,
    high_coeffs,
    base_seed=0,
    full_cov=False,
    workers=1,
):
    crafts = x_0.shape[0]
    nominal_est = np.repeat(
        nominal_gravity[None, : length_from_degree(estimated_degree) + 1],
        crafts,
        axis=0,
    )

    def task(run):
        return one_run(
            run,
            base_seed,
            epoch_0,
            x_0,
            p0,
            q0,
            nominal_gravity,
            nominal_gravity_cov,
            nominal_est,
            t_span,
            dt,
            save_every,
            full_cov,
            high_coeffs,
        )

    if workers == 1:
        pairs = [task(r) for r in range(n_runs)]
    else:
        with ThreadPoolExecutor(max_workers=workers or os.cpu_count()) as pool:
            pairs = list(pool.map(task, range(n_runs)))

    results, true_fields = zip(*pairs)
    return list(results), np.asarray(true_fields)


def plot_nav(
    nav,
    dicts,
    truth_states,
    true_fields,
    t,
    plots,
    picks,
    prior_sigma,
    crafts,
    craft_states,
    est_grav_states,
    grav_names,
    save_dir=None,
):
    """All plots for one swarm navigator."""
    est = np.asarray([d[nav]["estimates"] for d in dicts])  # (runs, T, craft, EST)
    var = np.asarray([d[nav]["var"] for d in dicts])
    grav_units = ["m³/s²"] + ["-"] * (est_grav_states - 1)

    err_sc_all = est[..., :craft_states] - truth_states[..., :craft_states]
    err_g_all = est[..., craft_states:] - true_fields[:, None, None, :est_grav_states]
    sig_sc_all = np.sqrt(var[..., :craft_states])
    sig_g_all = np.sqrt(var[..., craft_states:])

    for craft in range(crafts):
        plot_run_overlay(
            t,
            err_sc_all[picks, :, craft],
            sig_sc_all[picks, :, craft].mean(axis=0),
            plots.sc_state_names,
            plots.sc_units,
            f"[{nav}] Spacecraft error, craft {craft}",
            (12, 8),
        )
        plot_run_overlay(
            t,
            err_g_all[picks, :, craft],
            sig_g_all[picks, :, craft].mean(axis=0),
            grav_names,
            grav_units,
            f"[{nav}] Gravity error, craft {craft}",
            (12, 8),
        )

    nees = {
        "spacecraft": np.asarray([d[nav]["nees_sc"] for d in dicts]),
        "gravity": np.asarray([d[nav]["nees_grav_par"] for d in dicts]),
        "full": np.asarray([d[nav]["nees_full"] for d in dicts]),
    }
    dims = {
        "spacecraft": craft_states,
        "gravity": est_grav_states,
        "full": craft_states + est_grav_states,
    }
    plot_chi2(t, nees, dims, f"NEES [{nav}]")

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        for i, num in enumerate(plt.get_fignums()):
            plt.figure(num).savefig(f"{save_dir}/{nav}_{i}.png", dpi=150)
        plt.close("all")  # avoid mixing figures across navs
    return err_g_all[..., 1:]


if __name__ == "__main__":
    epoch_0 = "2019-06-13T11:23:27.30 UTC"
    MEAN_COEFFS_STR = "pysim/data/chesley_coeffs.csv"
    COVAR_COEFFS_STR = "pysim/data/chesley_coeffs_covariance.csv"
    estimated_degree = 10
    truth_degree = 10
    sc_states = 6
    truth_x_0 = np.array(
        [
            [
                -3.1692472046834945,
                412.3953141001931,
                -729.7868654819404,
                0.03910188314933706,
                -0.060762273523674026,
                -0.034505965508815344,
            ],
            [
                444.65341544090427,
                -1040.802573232927,
                236.57079297436422,
                -0.01718688207090233,
                0.0012303859951472453,
                0.060971641221451656,
            ],
            [
                -521.4810255319568,
                404.45742665375127,
                1189.9418876146608,
                -0.016119531620416738,
                0.04867548280510919,
                -0.028252894560242926,
            ],
            [
                -5.229815643764868,
                680.5248457454761,
                -1204.2767632866742,
                0.03014922274921362,
                -0.0468503092860619,
                -0.026605573862741035,
            ],

            # Set of four in same orbit (1000 m)
            # [-3.4209612886970024,445.1493727254684,-787.7494100566926,0.03757613774821658,-0.058391345273586866,-0.03315955162932961],
            # [484.64935844512627,-845.3657812808335,-261.83753660996996,-0.0029268259793253214,-0.028996223436029304,0.06289159422008152],
            # [4.140587764997016,-538.7900916602265,953.4587777830907,-0.031045474679242686,0.048243037731148825,0.02739648303882037],
            # [-483.2144040702087,658.643691792489,592.2664327317881,-0.003448632433992826,0.03890335109198759,-0.05726548799720074]
        ]
    )
    truth_x_0 = np.atleast_2d(np.asarray(truth_x_0, dtype=np.float64))

    # Extract gravitational mean values and covariance
    mu = 4.89044967462
    nominal_gravity_field = np.concatenate(
        ([mu], load_gravity_field(MEAN_COEFFS_STR, truth_degree))
    )
    truth_gravity_cov = load_gravity_field_covariance(COVAR_COEFFS_STR, truth_degree)
    HIGH_COEFFS_STR = "pysim/data/coeffs_deg20.csv"
    high_degree = 20
    high_coeffs = load_gravity_field(HIGH_COEFFS_STR, high_degree)[
        length_from_degree(truth_degree):
    ]
    assert high_coeffs.size == (
        length_from_degree(high_degree) - length_from_degree(truth_degree)
    )


    CRAFT_STATES = truth_x_0.shape[1]
    EST_GRAV_STATES = (
        length_from_degree(estimated_degree) + 1
    )  # Plus 1 to account for Mu
    CRAFTS = truth_x_0.shape[0]
    N_STATES = CRAFT_STATES + EST_GRAV_STATES

    gravity_p_0 = truth_gravity_cov[:EST_GRAV_STATES, :EST_GRAV_STATES]

    sc_p_0 = np.diag(
        [2**2, 2**2, 2**2, 0.00003**2, 0.00003**2, 0.00003**2]
    )  # defined variances for SC states
    sc_p_0 = np.asarray(sc_p_0, dtype=np.float64)
    I = np.eye(3)

    p_single = np.asarray(block_diag(sc_p_0, gravity_p_0), dtype=np.float64)


    p_0 = np.repeat(p_single[None], CRAFTS, axis=0)
    Q0 = np.zeros((N_STATES, N_STATES))
    Q0[:3, :3] = 1e-8**2 * np.eye(3)
    q = np.repeat(Q0[None], CRAFTS, axis=0)

    dt = 3600
    save_every = 3600
    t_span = (0.0, 5000000)
    seed = 42

    n_runs = 50
    runs_to_plot = 10

    NAVS = (
        "independent",
        "centralized",
        "open_ci"
    )  # match Rust NAV_NAMES
    workers = 3
    print("starting sim")
    dicts, true_fields = run_monte_carlo(
        n_runs,
        epoch_0,
        truth_x_0,
        p_0,
        q,
        estimated_degree,
        nominal_gravity_field,
        truth_gravity_cov,
        t_span,
        dt,
        save_every,
        high_coeffs=high_coeffs,
        base_seed=seed,
        full_cov=False,
        workers=workers,
    )

    print("finished simulation")

    def stack(nav, key):
        return np.asarray([d[nav][key] for d in dicts])

    for nav in NAVS:
        for key in ("nees_full", "nees_sc", "nees_grav_par", "nis_pos_vel"):
            a = dicts[0][nav][key]
            bad = np.where(np.isnan(a).any(axis=1))[0]
            # print(f"{nav:26s} {key:14s} first NaN:", bad[0] if len(bad) else None, "of", a.shape[0])

    # Communication graph check (graph is shared, so read it from the first navigator)
    g = np.asarray(dicts[0][NAVS[0]]["graph"]).astype(bool)  # (T-1, n_craft, n_craft)

    rows, cols = np.triu_indices(CRAFTS, k=1)  # every unique pair i < j
    links = g[:, rows, cols]  # (T-1, n_pairs)
    labels = [f"{i}-{j}" for i, j in zip(rows, cols)]
    n_pairs = len(labels)

    print("symmetric:", np.array_equal(g, g.transpose(0, 2, 1)))
    for label, link in zip(labels, links.T):
        changes = np.count_nonzero(np.diff(link.astype(int)))
        print(f"link {label}: up {link.mean():.1%} of steps, {changes} changes")

    if n_pairs:  # a single craft has no links to plot
        t_edges = dicts[0][NAVS[0]]["t"]  # T edges; graph[k] fills t[k] to t[k + 1]
        fig_link, ax = plt.subplots(
            figsize=(8, 1.5 + 0.3 * n_pairs), layout="constrained"
        )
        ax.pcolormesh(
            t_edges,
            np.arange(n_pairs + 1),
            links.T.astype(float),
            cmap="Greys",
            vmin=0,
            vmax=1,
        )
        ax.set_yticks(np.arange(n_pairs) + 0.5, labels)
        ax.invert_yaxis()  # first pair on top
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Link (dark = up)")
        fig_link.savefig("plots/comm_link.png", dpi=150)
        plt.close(fig_link)
    plots = PlotConfig(length_unit="m")
    t = dicts[0][NAVS[0]]["t"]
    truth_states = np.asarray([d[NAVS[0]]["truth"] for d in dicts])
    plot_orbit_3d(truth_states[0], (10, 8), plots)

    plt.show()
    # plt.close("all")  # truth is shared, plot once

    picks = np.sort(
        np.random.default_rng(0).choice(
            n_runs, size=min(runs_to_plot, n_runs), replace=False
        )
    )

    prior_sigma = np.sqrt(np.diag(truth_gravity_cov))[:EST_GRAV_STATES]
    errors_t = {}
    for nav in NAVS:
        errors_t[nav] = plot_nav(
            nav,
            dicts,
            truth_states,
            true_fields,
            t,
            plots,
            picks,
            prior_sigma,
            CRAFTS,
            CRAFT_STATES,
            EST_GRAV_STATES,
            gravity_state_names(EST_GRAV_STATES, estimated_degree),
            save_dir="plots",
        )

    final_errors = {
        nav: e[:, -1] for nav, e in errors_t.items()
    }  # (runs, crafts, n_coef)

    fig = plot_grav_error_heatmap(
        final_errors,
        prior_sigma,
        estimated_degree,
        shared_navs=("centralized",),
        csv_dir="plots/heatmap_csvs",
    )
    fig.savefig("plots/gravity_error_heatmap.png", dpi=200)

    fig = plot_grav_error_vs_degree(final_errors, prior_sigma, estimated_degree)
    fig.savefig("plots/rms_vs_degree.png", dpi=200)

    fig = plot_grav_error_vs_time(
        errors_t,
        t,
        prior_sigma,
        estimated_degree,
        degrees=range(2, estimated_degree + 1),
    )
    fig.savefig("plots/rms_vs_time.png", dpi=200)
    compare_navs(dicts, true_fields, prior_sigma, CRAFT_STATES, save_dir="plots")
