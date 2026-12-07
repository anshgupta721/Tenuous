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
