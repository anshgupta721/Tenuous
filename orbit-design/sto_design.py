#!/usr/bin/env python3
"""Sun-terminator orbit (STO) designer for Bennu, screened over OSIRIS-REx Orbital B.

    python sto_design.py orbits.json              # writes sto_states.csv / .json
    python sto_design.py orbits.json -o myrun     # writes myrun.csv / .json

Output states are Bennu-centred, inertial, J2000 equatorial (ICRF) axes, km and km/s.
Epochs are TDB. Requires numpy only.

Theory: Scheeres, Sutter & Rosengren, AAS 13-411 (equation numbers "AAS");
        Scheeres, Acta Astronautica 72 (2012) ("AA").

Sun-orbit frame used for the design:
    d = unit vector Sun -> Bennu,  z = Bennu heliocentric orbit normal,  y = z x d
"""

import argparse
import csv
import itertools
import json
import sys
from datetime import datetime

import numpy as np

AU = 1.495978707e8  # km
MU_SUN = 1.32712440018e11  # km^3/s^2
P0 = 1.0e8  # kg km^3 / s^2 / m^2, solar flux constant (AAS Eq. 5)
OBLIQUITY = np.radians(23.4392911)  # ecliptic J2000 -> equatorial J2000

DEFAULTS = {
    "mission": {
        "epoch": "2019-06-12T00:00:00",  # Orbital B insertion
        "duration_days": 55.0,  # to 2019-08-06
    },
    "bennu": {
        "mu_m3_s2": 4.892,  # measured by OSIRIS-REx
        # heliocentric elements, ecliptic J2000, epoch JD 2455562.5
        "a_au": 1.12639103,
        "e": 0.20374508,
        "i_deg": 6.03494377,
        "node_deg": 2.06086620,
        "argp_deg": 66.22306084,
        "M_deg": 101.703952,
        "epoch_jd": 2455562.5,
        # optional: [x,y,z,vx,vy,vz] of Bennu w.r.t. Sun at mission epoch,
        # J2000 equatorial, km and km/s (e.g. from SPICE). Overrides the elements.
        "helio_state_j2000": None,
    },
    "limits": {
        "min_a_km": 0.7,  # AAS: lower orbits not long-term stable
        "min_periapsis_km": 0.6,  # design margin (my choice)
        "max_terminator_angle_deg": 15.0,  # Orbital B plane constraint
    },
    # per-orbit defaults; any of these can be overridden or swept
    "orbit": {
        "a_km": 1.0,
        "direction": "antisun",  # h away from Sun ("antisun") or toward it ("sun")
        "phase_deg": 0.0,  # mean anomaly from the frozen-orbit periapsis direction
        "e": "frozen",  # "frozen" (e = cos Lambda) or a number, 0 = circular
        "node_offset_deg": 0.0,  # rotation of the orbit plane out of the terminator
        "B_kg_m2": 62.0,  # spacecraft mass-to-area ratio
        "rho": 0.4,  # reflectance
    },
}


# --------------------------------------------------------------------- astronomy
def julian_date(iso):
    dt = datetime.fromisoformat(iso)
    return 2451545.0 + (dt - datetime(2000, 1, 1, 12)).total_seconds() / 86400.0


def solve_kepler(M, e):
    M = np.mod(M, 2 * np.pi)
    E = M if e < 0.8 else np.pi
    for _ in range(60):
        step = (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        E -= step
        if abs(step) < 1e-14:
            break
    return E


def rot_x(t):
    return np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])


def rot_z(t):
    return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])


def elements_to_state(a, e, i, node, argp, M, mu):
    E = solve_kepler(M, e)
    b = np.sqrt(1 - e * e)
    r = a * np.array([np.cos(E) - e, b * np.sin(E), 0.0])
    v = np.sqrt(mu * a) / np.linalg.norm(r) * np.array([-np.sin(E), b * np.cos(E), 0.0])
    R = rot_z(node) @ rot_x(i) @ rot_z(argp)
    return R @ r, R @ v


class Heliocentric:
    """Two-body Bennu orbit about the Sun in J2000 equatorial axes."""

    def __init__(self, bennu, epoch_jd):
        given = bennu.get("helio_state_j2000")
        if given:
            r, v = np.array(given[:3], float), np.array(given[3:], float)
        else:
            n = np.sqrt(MU_SUN / (bennu["a_au"] * AU) ** 3)
            M = np.radians(bennu["M_deg"]) + n * (epoch_jd - bennu["epoch_jd"]) * 86400
            r, v = elements_to_state(
                bennu["a_au"] * AU,
                bennu["e"],
                np.radians(bennu["i_deg"]),
                np.radians(bennu["node_deg"]),
                np.radians(bennu["argp_deg"]),
                M,
                MU_SUN,
            )
            r, v = rot_x(OBLIQUITY) @ r, rot_x(OBLIQUITY) @ v
        self.r0, self.v0 = r, v
        h = np.cross(r, v)
        evec = np.cross(v, h) / MU_SUN - r / np.linalg.norm(r)
        self.e = np.linalg.norm(evec)
        self.a = 1 / (2 / np.linalg.norm(r) - v @ v / MU_SUN)
        self.z = h / np.linalg.norm(h)
        self.P = evec / self.e
        self.Q = np.cross(self.z, self.P)
        self.nu0 = np.arctan2(r @ self.Q, r @ self.P)
        E0 = 2 * np.arctan(np.sqrt((1 - self.e) / (1 + self.e)) * np.tan(self.nu0 / 2))
        self.M0 = E0 - self.e * np.sin(E0)
        self.n = np.sqrt(MU_SUN / self.a**3)

    def at(self, days):
        """(true anomaly unwrapped from epoch, Sun distance km) after `days`."""
        M = self.M0 + self.n * days * 86400
        E = solve_kepler(M, self.e)
        nu = 2 * np.arctan2(
            np.sqrt(1 + self.e) * np.sin(E / 2), np.sqrt(1 - self.e) * np.cos(E / 2)
        )
        dnu = np.mod(nu - self.nu0, 2 * np.pi)
        if days < 1e-9:
            dnu = 0.0
        return dnu, self.a * (1 - self.e * np.cos(E))


# ------------------------------------------------------------------ design chain
def design_orbit(spec, bennu, limits, helio, days):
    mu = bennu["mu_m3_s2"] * 1e-9
    a, B, rho = float(spec["a_km"]), float(spec["B_kg_m2"]), float(spec["rho"])
    if spec["direction"] not in ("sun", "antisun"):
        raise ValueError("direction must be 'sun' or 'antisun'")
    s = 1.0 if spec["direction"] == "antisun" else -1.0

    # Step 4: perturbation angle (AAS Eq. 16)
    tanL = (
        3
        * (1 + rho)
        * P0
        / (2 * B)
        * np.sqrt(a / (mu * MU_SUN * helio.a * (1 - helio.e**2)))
    )
    cosL = 1 / np.sqrt(1 + tanL**2)

    # Step 5: elements in the Sun-orbit frame
    e = cosL if spec["e"] == "frozen" else float(spec["e"])
    if not 0 <= e < 1:
        raise ValueError("e must be in [0, 1)")
    d = helio.r0 / np.linalg.norm(helio.r0)
    z = helio.z
    y = np.cross(z, d)
    off = np.radians(float(spec["node_offset_deg"]))
    h_hat = s * (np.cos(off) * d + np.sin(off) * y)
    p_hat = -s * z  # periapsis direction
    q_hat = np.cross(h_hat, p_hat)

    # state in Bennu-centred J2000
    E = solve_kepler(np.radians(float(spec["phase_deg"])), e)
    b = np.sqrt(1 - e * e)
    r = a * ((np.cos(E) - e) * p_hat + b * np.sin(E) * q_hat)
    v = (
        np.sqrt(mu * a)
        / np.linalg.norm(r)
        * (-np.sin(E) * p_hat + b * np.cos(E) * q_hat)
    )

    # Secular evolution over the phase (AAS Eq. 15).
    # In (d, y, z) components, u = e+h and w = e-h each rotate rigidly.
    basis = np.array([d, y, z])
    e0, h0 = basis @ (e * p_hat), basis @ (b * h_hat)
    times = np.linspace(0, days, max(int(days * 8), 2) + 1)
    nus, dist = np.array([helio.at(t) for t in times]).T

    def rotate(vec, axis):
        k = axis / np.linalg.norm(axis)
        th = nus * np.linalg.norm(axis)
        return (
            np.outer(np.cos(th), vec)
            + np.outer(np.sin(th), np.cross(k, vec))
            + np.outer(1 - np.cos(th), k * (k @ vec))
        )

    u = rotate(e0 + h0, np.array([tanL, 0, -1.0]))
    w = rotate(e0 - h0, np.array([-tanL, 0, -1.0]))
    e_t = np.linalg.norm((u + w) / 2, axis=1)
    h_t = (u - w) / 2
    cosang = np.clip(s * h_t[:, 0] / np.linalg.norm(h_t, axis=1), -1, 1)
    term_angle = np.degrees(np.arccos(cosang))

    # Steps 1-3: SRP strength and size limits, at closest Sun distance in the window
    d_min = dist.min()
    alpha = (1 + rho) * P0 / (B * d_min**2)  # km/s^2 (AAS Eq. 5)
    a_max = 0.25 * np.sqrt(mu / alpha)  # AA Eq. 15
    rp_min = (a * (1 - e_t)).min()

    fails = []
    if a < limits["min_a_km"]:
        fails.append("a below gravity limit")
    if a > a_max:
        fails.append("a above escape bound")
    if rp_min < limits["min_periapsis_km"]:
        fails.append("periapsis too low")
    if term_angle.max() > limits["max_terminator_angle_deg"]:
        fails.append("plane leaves terminator limit")

    return {
        "x_km": r[0] * 1000.0,
        "y_km": r[1] * 1000.0,
        "z_km": r[2] * 1000.0,
        "vx_km_s": v[0] * 1000.0,
        "vy_km_s": v[1] * 1000.0,
        "vz_km_s": v[2] * 1000.0,
        "a_km": a,
        "e": e,
        "direction": spec["direction"],
        "phase_deg": float(spec["phase_deg"]),
        "node_offset_deg": float(spec["node_offset_deg"]),
        "B_kg_m2": B,
        "rho": rho,
        "Lambda_deg": np.degrees(np.arctan(tanL)),
        "e_frozen": cosL,
        "period_h": 2 * np.pi * np.sqrt(a**3 / mu) / 3600,
        "a_max_km": a_max,
        "e_max_phase": e_t.max(),
        "periapsis_min_km": rp_min,
        "terminator_angle_max_deg": term_angle.max(),
        "survives": not fails,
        "reasons": "; ".join(fails),
    }


def expand(config):
    """Yield (name, spec) for every explicit orbit and every sweep combination."""
    base = {**DEFAULTS["orbit"], **config.get("orbit_defaults", {})}
    entries = list(config.get("orbits", []))
    sweep = config.get("sweep")
    if sweep:
        keys = list(sweep)
        for n, combo in enumerate(itertools.product(*(sweep[k] for k in keys)), 1):
            entries.append({"name": f"sweep{n:03d}", **dict(zip(keys, combo))})
    if not entries:
        raise ValueError("config has no 'orbits' and no 'sweep'")
    for n, entry in enumerate(entries, 1):
        unknown = set(entry) - set(base) - {"name"}
        if unknown:
            raise ValueError(f"unknown orbit key(s): {sorted(unknown)}")
        yield entry.get("name", f"orbit{n}"), {**base, **entry}


def run(config):
    for section in config:
        if section not in (
            "mission",
            "bennu",
            "limits",
            "orbit_defaults",
            "orbits",
            "sweep",
        ):
            raise ValueError(f"unknown config section: {section}")
    mission, bennu, limits = (
        {**DEFAULTS[k], **config.get(k, {})} for k in ("mission", "bennu", "limits")
    )
    helio = Heliocentric(bennu, julian_date(mission["epoch"]))
    results = [
        {
            "name": name,
            "epoch_tdb": mission["epoch"],
            **design_orbit(spec, bennu, limits, helio, float(mission["duration_days"])),
        }
        for name, spec in expand(config)
    ]
    return {
        "frame": "Bennu-centred inertial, J2000 equatorial (ICRF) axes",
        "units": "km, km/s",
        "mission": mission,
        "bennu": bennu,
        "limits": limits,
        "orbits": results,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", help="JSON config file")
    ap.add_argument("-o", "--out", default="sto_states", help="output file stem")
    args = ap.parse_args()
    with open(args.config) as f:
        out = run(json.load(f))
    rows = out["orbits"]
    with open(args.out + ".csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    with open(args.out + ".json", "w") as f:
        json.dump(out, f, indent=2, default=lambda o: o.item())

    print(
        f"{'name':<10}{'a km':>6}{'e':>7}{'T h':>6}{'e max':>7}{'rp min':>8}{'angle':>7}  result"
    )
    for o in rows:
        print(
            f"{o['name']:<10}{o['a_km']:>6.3f}{o['e']:>7.3f}{o['period_h']:>6.1f}"
            f"{o['e_max_phase']:>7.3f}{o['periapsis_min_km']:>8.3f}"
            f"{o['terminator_angle_max_deg']:>7.1f}  "
            f"{'OK' if o['survives'] else 'FAIL: ' + o['reasons']}"
        )
    print(
        f"\n{sum(o['survives'] for o in rows)}/{len(rows)} pass. "
        f"Wrote {args.out}.csv and {args.out}.json"
    )


if __name__ == "__main__":
    sys.exit(main())
