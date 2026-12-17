import numpy as np
import pandas as pd
import math


def load_gravity_field(filename: str, degree: int) -> np.ndarray:
    """Loads gravitational field from CSV"""
    data = np.loadtxt(filename, delimiter=",", skiprows=1)  # columns: n, m, c, s
    rows = data[(data[:, 0] >= 2) & (data[:, 0] <= degree)]
    return np.array([x for n, m, c, s in rows for x in ((c,) if m == 0 else (c, s))])


def load_gravity_field_covariance(filename: str, degree: int) -> np.ndarray:
    """Loads gravitational covariance matrix"""
    cov = pd.read_csv(filename, index_col=0, float_precision="round_trip").to_numpy()
    n_terms = (degree + 1) ** 2 - 3
    return cov[:n_terms, :n_terms]


def length_from_degree(degree: int):
    """Outputs length from a spherical harmonic degree"""
    return (degree + 1) * (degree + 1) - 4


def degree_from_length(length: int) -> int:
    """Inverse of length_from_degree: recover the max degree from a coefficient count."""
    root = math.isqrt(length + 4)
    if root * root != length + 4 or root < 3:
        raise ValueError(
            f"{length} is not a valid coefficient count (expected (n+1)^2 - 4 for n >= 2)"
        )
    return root - 1


def coef_table(est_degree, n_min=2):
    """(n, m, kind) for each gravity state after mu, in the same order as load_gravity_field."""
    tab = []
    for n in range(n_min, est_degree + 1):
        for m in range(n + 1):
            tab.append((n, m, "C"))
            if m > 0:
                tab.append((n, m, "S"))
    assert len(tab) == length_from_degree(est_degree)
    return tab


def gravity_state_names(n_states, max_degree):
    """Names for [mu, coefficients...], ordered C_n0, C_n1, S_n1, ..., S_nn."""
    n_coef = n_states - 1
    # coefficients from degree m to N number (N+1)^2 - m^2
    min_degree = round(max((max_degree + 1) ** 2 - n_coef, 0) ** 0.5)
    names = ["mu"]
    for n in range(min_degree, max_degree + 1):
        names.append(f"C{n},0")
        for m in range(1, n + 1):
            names += [f"C{n},{m}", f"S{n},{m}"]
    if len(names) != n_states:
        raise ValueError(f"built {len(names)} names for {n_states} states")
    return names
