"""
Prior population of interstellar objects.

Interstellar objects are assumed to move like the nearby G
stars: a Gaussian velocity ellipsoid around the local standard
of rest (LSR), turned by the vertex deviation. Seen from the
Sun, the Sun's own motion relative to the LSR is subtracted,
so most objects arrive from the solar apex.

References:
Hoover, Seligman, Payne, PSJ 3, 71 (2022), Tab. 1 (G stars);
Schoenrich, Binney, Dehnen, MNRAS 403, 1829 (2010) (Sun-LSR);
ESA, The Hipparcos Catalogue, SP-1200 (1997) (Galactic axes).
"""

import numpy as np


SIGMA   = np.array([26.0, 18.0, 15.0])     # km/s, along R, phi, z
VERTEX  = np.radians(12.0)                 # vertex deviation
SUN_LSR = np.array([11.1, 12.24, 7.25])    # km/s, Sun relative to LSR
Q_MAX   = 5 * 1.495978707e8                # km, largest perihelion kept

# columns: Galactic unit vectors written in ICRS axes
ICRS_FROM_GAL = np.array([
    [-0.0548755604,  0.4941094279, -0.8676661490],
    [-0.8734370902, -0.4448296300, -0.1980763734],
    [-0.4838350155,  0.7469822445,  0.4559837762],
])


# --- Velocity at infinity ---


def sample_v_inf(rng, n):
    """
    Velocities at infinity of n interstellar objects, that is
    while they are still far from the Sun.

    Rotations use np.einsum, not @: on Apple processors NumPy
    2.2's matmul raises false 'divide by zero' warnings for
    large arrays (the values themselves are correct).

    rng : np.random.Generator
    n   : int, number of objects

    Returns v_inf: array (n, 3), velocities relative to the
    Sun, ICRS axes (km/s).
    """
    # Gaussian ellipsoid around the LSR, Galactic axes
    w = rng.normal(size=(n, 3)) * SIGMA

    # turn the ellipsoid by the vertex deviation about z
    cos_v    = np.cos(VERTEX)
    sin_v    = np.sin(VERTEX)
    rotation = np.array([
        [cos_v, -sin_v, 0.0],
        [sin_v,  cos_v, 0.0],
        [0.0,    0.0,   1.0],
    ])
    v_lsr = np.einsum("ij,nj->ni", rotation, w)

    # seen from the Sun: subtract the Sun's motion relative to
    # the LSR
    v_sun_frame = v_lsr - SUN_LSR

    # Galactic axes to ICRS axes
    return np.einsum("ij,nj->ni", ICRS_FROM_GAL, v_sun_frame)


# --- Perihelion state ---


def perihelion_state(rng, v_inf, mu):
    """
    Perihelion positions and velocities of interstellar objects
    with given velocities at infinity.

    The impact parameter b is drawn uniform over a disc
    perpendicular to v_inf, p(b) ~ b, out to the b_max that
    gives a perihelion Q_MAX; gravitational focusing makes
    b_max larger for slow objects:
        b_max^2 = Q_MAX^2 + 2 mu Q_MAX / v_inf^2.
    The perihelion q and eccentricity e follow from b and
    v_inf, and the perihelion direction lies in the plane of
    v_inf and b, turned by the bending of the orbit.

    rng   : np.random.Generator
    v_inf : array (n, 3), velocities at infinity, ICRS axes (km/s)
    mu    : float, gravitational parameter of the Sun (km^3/s^2)

    Returns r_p, v_p: arrays (n, 3), perihelion positions (km)
    and velocities (km/s), ICRS axes.
    """
    n     = len(v_inf)
    s     = np.linalg.norm(v_inf, axis=1)
    v_hat = v_inf / s[:, None]

    # impact parameter: uniform over the disc, p(b) ~ b
    b_max = np.sqrt(Q_MAX**2 + 2 * mu * Q_MAX / s**2)
    b     = b_max * np.sqrt(rng.uniform(size=n))

    # its direction: random, perpendicular to v_hat
    a     = rng.normal(size=(n, 3))
    a     = a - np.sum(a * v_hat, axis=1)[:, None] * v_hat
    b_hat = a / np.linalg.norm(a, axis=1)[:, None]

    # perihelion distance, eccentricity, perihelion speed
    q  = mu / s**2 * (np.sqrt(1 + (b * s**2 / mu)**2) - 1)
    e  = 1 + q * s**2 / mu
    vp = np.sqrt(s**2 + 2 * mu / q)

    # directions at perihelion: e -> infinity gives p_hat =
    # b_hat (straight line), e -> 1 gives p_hat = v_hat
    c1    = (1 / e)[:, None]
    c2    = (np.sqrt(e**2 - 1) / e)[:, None]
    p_hat = c1 * v_hat + c2 * b_hat
    u_hat = c2 * v_hat - c1 * b_hat

    r_p = q[:, None] * p_hat
    v_p = vp[:, None] * u_hat

    return r_p, v_p
