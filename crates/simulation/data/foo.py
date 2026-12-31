
"""
Generate four equally phased spacecraft in a Bennu
Sun-terminator orbit using ANISE.

Output:
    truth_x_0: (4, 6) array in metres and metres/second
"""

import numpy as np

from anise import Almanac
from anise.astro import Frame
from anise.constants import Frames
from anise.time import Epoch


# ============================================================
# CONFIGURATION
# ============================================================

# Use the same kernels as your Rust simulation
BSP_FILE = "de440s.bsp"
PCA_FILE = "pck11.pca"
BENNU_BSP_FILE = "sb-101955-118.bsp"
BENNU_PCA_FILE = "bennu_v14.pca"

EPOCH_STR = "2019-06-12T11:23:27.30 UTC"

# Bennu parameters
BENNU_NAIF_ID = 2101955
J2000_ID = 1

MU = 4.89044967462       # m^3/s^2
R_ORBIT = 1000.0         # metres from Bennu centre

PHASES_DEG = [0, 90, 180, 270]


# ============================================================
# LOAD ANISE KERNELS
# ============================================================

almanac = Almanac(BSP_FILE)
almanac = almanac.load(PCA_FILE)
almanac = almanac.load(BENNU_BSP_FILE)
almanac = almanac.load(BENNU_PCA_FILE)

epoch = Epoch(EPOCH_STR)

# Bennu-centred inertial frame, J2000 orientation
BENNU_INERTIAL = Frame(BENNU_NAIF_ID, J2000_ID)

# Sun-centred frame, J2000 orientation
SUN_FRAME = Frames.SUN_J2000


# ============================================================
# GET SUN POSITION RELATIVE TO BENNU
# ============================================================

sun_state = almanac.translate(
    SUN_FRAME,
    BENNU_INERTIAL,
    epoch,
    None
)

# ANISE returns position in km
sun_position = np.array([
    sun_state.x_km,
    sun_state.y_km,
    sun_state.z_km
])

sun_hat = sun_position / np.linalg.norm(sun_position)

print("\nSUN GEOMETRY")
print("=" * 60)
print("Sun position relative to Bennu (km):", sun_position)
print("Sun unit vector:", sun_hat)


# ============================================================
# CONSTRUCT SUN-TERMINATOR ORBIT PLANE
# ============================================================

# The terminator plane is perpendicular to the Sun direction.
# Its normal (orbital angular momentum direction) is therefore
# parallel to the Sun direction.

HAT_H = sun_hat.copy()

# Construct two orthogonal unit vectors in the orbital plane.
# Choose a reference vector that is not parallel to HAT_H.

reference = np.array([0.0, 0.0, 1.0])

if abs(np.dot(reference, HAT_H)) > 0.95:
    reference = np.array([0.0, 1.0, 0.0])

REF_R = np.cross(reference, HAT_H)
REF_R /= np.linalg.norm(REF_R)

REF_T = np.cross(HAT_H, REF_R)
REF_T /= np.linalg.norm(REF_T)

# Verify the orbital plane is perpendicular to the Sun direction
print("\nORBIT PLANE")
print("=" * 60)
print("Orbital normal:", HAT_H)
print("Dot(normal, Sun):", np.dot(HAT_H, sun_hat))


# ============================================================
# GENERATE FOUR SPACECRAFT
# ============================================================

v_circular = np.sqrt(MU / R_ORBIT)

truth_x_0 = []

for phase_deg in PHASES_DEG:

    theta = np.deg2rad(phase_deg)

    r_hat = (
        np.cos(theta) * REF_R
        + np.sin(theta) * REF_T
    )

    t_hat = (
        -np.sin(theta) * REF_R
        + np.cos(theta) * REF_T
    )

    position = R_ORBIT * r_hat
    velocity = v_circular * t_hat

    truth_x_0.append(
        np.concatenate((position, velocity))
    )

truth_x_0 = np.asarray(truth_x_0, dtype=np.float64)


# ============================================================
# VERIFY INITIAL CONDITIONS
# ============================================================

print("\nINITIAL SPACECRAFT STATES")
print("=" * 75)

for i, state in enumerate(truth_x_0):

    r = state[:3]
    v = state[3:]

    radius = np.linalg.norm(r)
    speed = np.linalg.norm(v)

    h = np.cross(r, v)
    h_hat = h / np.linalg.norm(h)

    radial_velocity = np.dot(r, v) / radius

    print(f"\nSpacecraft {i}")
    print("Position (m):", np.round(r, 6))
    print("Velocity (m/s):", np.round(v, 9))
    print(f"Radius: {radius:.6f} m")
    print(f"Speed: {speed:.9f} m/s")
    print(f"Radial velocity: {radial_velocity:.3e} m/s")
    print(f"Orbital normal error: "
          f"{np.linalg.norm(h_hat - HAT_H):.3e}")


# ============================================================
# PAIRWISE PHASE VERIFICATION
# ============================================================

print("\nPAIRWISE ANGULAR SEPARATIONS")
print("=" * 60)

for i in range(4):
    for j in range(i + 1, 4):

        ri = truth_x_0[i, :3]
        rj = truth_x_0[j, :3]

        cosine = np.dot(ri, rj) / (
            np.linalg.norm(ri) * np.linalg.norm(rj)
        )

        angle = np.rad2deg(
            np.arccos(np.clip(cosine, -1.0, 1.0))
        )

        print(f"Link {i}-{j}: {angle:.6f} degrees")


# ============================================================
# AUTOMATED CHECKS
# ============================================================

radii = np.linalg.norm(truth_x_0[:, :3], axis=1)
speeds = np.linalg.norm(truth_x_0[:, 3:], axis=1)

assert np.allclose(radii, R_ORBIT, atol=1e-8)
assert np.allclose(speeds, v_circular, atol=1e-10)

for state in truth_x_0:

    r = state[:3]
    v = state[3:]

    assert abs(np.dot(r, v)) < 1e-7

    h_hat = np.cross(r, v)
    h_hat /= np.linalg.norm(h_hat)

    assert np.allclose(h_hat, sun_hat, atol=1e-12)

print("\nAll initial-condition checks passed!")


# ============================================================
# OUTPUT FOR YOUR EXISTING SIMULATION
# ============================================================

print("\nCOPY INTO YOUR SIMULATION:")
print("truth_x_0 = np.array([")

for state in truth_x_0:
    print("    [" + ", ".join(f"{x:.15g}" for x in state) + "],")

print("], dtype=np.float64)")
