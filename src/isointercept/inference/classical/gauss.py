"""
Gauss's method of initial orbit determination.

Three observations give three directions, not distances. If
they are close in time, the positions at the first and third
time follow from the middle one through the Lagrange series
truncated after the first terms, and the distance r2 from the
Sun at the middle time solves one polynomial of degree 8.

The result is a starting point, not a final orbit: the series
are truncated and light time is ignored. Differential
correction on all observations refines it.

Reference: Curtis, Orbital Mechanics for Engineering Students,
algorithm 5.5.
"""

import numpy as np

from isointercept.observers.ground import observer_state


DAY = 86400.0    # s


# --- Gauss method ---


def gauss(mjd, ra, dec, mu):
    """
    Candidate orbits of one object from three observations.

    Each real positive root r2 of the degree-8 polynomial with a
    positive distance rho2 from the observer gives a candidate;
    on short arcs more than one may survive, which is the range
    ambiguity of angles-only orbit determination.

    mjd : array (3,), times as MJD in TDB
    ra  : array (3,), right ascensions (rad)
    dec : array (3,), declinations (rad)
    mu  : float, gravitational parameter of the Sun (km^3/s^2)

    Returns candidates, t2: a list of (r2, v2) pairs, arrays (3,)
    with the heliocentric position (km) and velocity (km/s) at
    the middle time, and that time t2 as MJD in TDB.
    """
    mjd = np.asarray(mjd, dtype=np.float64)
    ra  = np.asarray(ra,  dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)

    # 1. times relative to the middle observation (s)
    tau1 = (mjd[0] - mjd[1]) * DAY
    tau3 = (mjd[2] - mjd[1]) * DAY
    tau  = tau3 - tau1

    # 2. observed directions
    L = np.stack([np.cos(dec) * np.cos(ra),
                  np.cos(dec) * np.sin(ra),
                  np.sin(dec)], axis=1)
    L1, L2, L3 = L[0], L[1], L[2]

    # 3. Rubin's heliocentric positions
    R, _ = observer_state(mjd)
    R1, R2, R3 = R[0], R[1], R[2]

    # 4. cross products
    p1 = np.cross(L2, L3)
    p2 = np.cross(L1, L3)
    p3 = np.cross(L1, L2)
    D0 = np.dot(L1, p1)

    # 5. D_ij = R_i . p_j
    D11, D12, D13 = np.dot(R1, p1), np.dot(R1, p2), np.dot(R1, p3)
    D21, D22, D23 = np.dot(R2, p1), np.dot(R2, p2), np.dot(R2, p3)
    D31, D32, D33 = np.dot(R3, p1), np.dot(R3, p2), np.dot(R3, p3)

    # 6. coefficients A, B, E
    A = (-D12 * tau3 / tau + D22 + D32 * tau1 / tau) / D0
    B = (D12 * (tau3**2 - tau**2) * tau3 / tau
         + D32 * (tau**2 - tau1**2) * tau1 / tau) / (6 * D0)
    E = np.dot(R2, L2)

    # 7. polynomial r2^8 + a r2^6 + b r2^3 + c = 0
    a = -(A**2 + 2 * A * E + np.dot(R2, R2))
    b = -2 * mu * B * (A + E)
    c = -mu**2 * B**2

    # 8. real positive roots
    roots     = np.roots([1, 0, a, 0, 0, b, 0, 0, c])
    real      = np.abs(roots.imag) < 1e-6 * np.abs(roots)
    r2_values = roots[real & (roots.real > 0)].real

    # 9. one candidate per root with the object in front of us
    candidates = []
    for r2 in r2_values:
        rho2 = A + mu * B / r2**3
        if rho2 <= 0:
            continue

        rho1 = ((6 * (D31 * tau1 / tau3 + D21 * tau / tau3) * r2**3
                 + mu * D31 * (tau**2 - tau1**2) * tau1 / tau3)
                / (6 * r2**3 + mu * (tau**2 - tau3**2)) - D11) / D0
        rho3 = ((6 * (D13 * tau3 / tau1 - D23 * tau / tau1) * r2**3
                 + mu * D13 * (tau**2 - tau3**2) * tau3 / tau1)
                / (6 * r2**3 + mu * (tau**2 - tau1**2)) - D33) / D0

        r1_vec = R1 + rho1 * L1
        r2_vec = R2 + rho2 * L2
        r3_vec = R3 + rho3 * L3

        # Lagrange series truncated after the first terms
        f1 = 1 - mu * tau1**2 / (2 * r2**3)
        f3 = 1 - mu * tau3**2 / (2 * r2**3)
        g1 = tau1 - mu * tau1**3 / (6 * r2**3)
        g3 = tau3 - mu * tau3**3 / (6 * r2**3)

        v2_vec = (-f3 * r1_vec + f1 * r3_vec) / (f1 * g3 - f3 * g1)

        candidates.append((r2_vec, v2_vec))

    return candidates, mjd[1]
