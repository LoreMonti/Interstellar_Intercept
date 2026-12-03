# Interstellar Intercept

When an interstellar object is discovered, only a few nights of observations
exist, its orbit is uncertain, and the launch window is closing. This project
asks how likely an intercept is, given those first observations, and whether it
is better to launch now or to wait for more data. Classical short-arc orbit
determination is compared with simulation-based neural inference on simulated
discoveries never seen in training, and the whole pipeline is replayed on the
real discoveries of 1I/'Oumuamua, 2I/Borisov and 3I/ATLAS.

> Work in progress: Steps 0 (literature) and 1 (simulator) are done; the
> simulator reproduces JPL Horizons for 1I/'Oumuamua to 0.03 arcsec. Results,
> figures and key numbers will be added as each step is completed.

## Contents

1. [Physics](#physics)
2. [Method](#method)
3. [Baselines](#baselines)
4. [Results](#results)
5. [Discussion and limitations](#discussion-and-limitations)
6. [Getting started](#getting-started)
7. [Repository layout](#repository-layout)
8. [Tests](#tests)
9. [Roadmap](#roadmap)
10. [References](#references)
11. [License](#license)

## Physics

The simulator turns an interstellar object, drawn from a prior population, into
the angles a telescope would measure. Each part below is one module of
`src/isointercept`, and each is checked against an independent value (see
[Tests](#tests)).

### Two-body motion with universal variables

Far from planets, an interstellar object moves on a heliocentric hyperbola,
$`\ddot{\mathbf r} = -\mu\,\mathbf r / r^3`$. Classical Kepler equations
differ for ellipses and hyperbolas and break down near $`e = 1`$; the universal
variable $`\chi`$ covers every conic with one equation [1, 2]. With
$`\alpha = 1/a = 2/r_0 - v_0^2/\mu`$ (negative for a hyperbola) and
$`z = \alpha\chi^2`$, the time of flight is

```math
\sqrt{\mu}\,\Delta t = \frac{r_0 v_{r0}}{\sqrt{\mu}}\,\chi^2 C(z) + (1 - \alpha r_0)\,\chi^3 S(z) + r_0\,\chi ,
```

with the Stumpff functions

```math
C(z) = \frac{1 - \cos\sqrt{z}}{z}, \qquad S(z) = \frac{\sqrt{z} - \sin\sqrt{z}}{\sqrt{z}^{\,3}} ,
```

continued to $`z \lt 0`$ with $`\cosh`$ and $`\sinh`$ and replaced by their
limits $`1/2`$ and $`1/6`$ for $`|z| \lt 10^{-8}`$, where the closed forms lose
all digits to cancellation.

The equation is solved for $`\chi`$ with the Laguerre–Conway step [3]

```math
\Delta\chi = \frac{5F}{F' + \operatorname{sign}(F')\sqrt{\left|16F'^2 - 20FF''\right|}} ,
```

which reduces to Newton's step $`F/F'`$ where the curvature $`F''`$ is small.
Plain Newton failed on about 1 orbit in 20 000 (nearly parabolic or very
eccentric ones), where the tangent overshoots; Laguerre–Conway converged on
all 400 000 orbits tested, in at most 22 iterations. The starting guess for a
hyperbola is Vallado's logarithmic one [2], because $`\chi`$ grows only like
$`\ln\Delta t`$ there and a linear guess overflows $`\cosh`$. The state then
follows from the Lagrange coefficients

```math
\mathbf r = f\,\mathbf r_0 + g\,\mathbf v_0, \qquad \mathbf v = \dot f\,\mathbf r_0 + \dot g\,\mathbf v_0 ,
```

```math
f = 1 - \frac{\chi^2}{r_0} C, \quad g = \Delta t - \frac{\chi^3}{\sqrt{\mu}} S, \quad \dot f = \frac{\sqrt{\mu}}{r\,r_0}\,(zS - 1)\,\chi, \quad \dot g = 1 - \frac{\chi^2}{r} C .
```

### The prior population

Interstellar objects are assumed to share the kinematics of nearby G stars, as
in [4]: a Gaussian velocity ellipsoid around the local standard of rest (LSR)
with dispersions $`(\sigma_R, \sigma_\phi, \sigma_z) = (26, 18, 15)`$ km/s,
turned by a vertex deviation of 12°. Seen from the Sun, the Sun's own motion
relative to the LSR, $`(11.1, 12.24, 7.25)`$ km/s [5], is subtracted:

```math
\mathbf v_\infty = R(v_d)\,\mathbf w - \mathbf v_\odot, \qquad \mathbf w \sim \mathcal N\big(0, \operatorname{diag}(\sigma_R^2, \sigma_\phi^2, \sigma_z^2)\big) .
```

The median $`v_\infty`$ is 34 km/s (90 % between 13 and 65 km/s; 'Oumuamua had
26 km/s, Borisov 32 km/s), and objects arrive mostly from the solar apex.

The impact parameter $`b`$ is uniform over a disc perpendicular to
$`\mathbf v_\infty`$, $`p(b) \propto b`$, out to the value that gives a
perihelion $`q = 5`$ au. Gravitational focusing bends the path towards the Sun,
so slow objects reach $`q`$ from larger $`b`$:

```math
q = \frac{\mu}{v_\infty^2}\left(\sqrt{1 + \frac{b^2 v_\infty^4}{\mu^2}} - 1\right), \qquad e = 1 + \frac{q\,v_\infty^2}{\mu}, \qquad b_{\max}^2 = q_{\max}^2 + \frac{2\mu\,q_{\max}}{v_\infty^2} .
```

The perihelion state is exact, not a far-away approximation: with
$`\hat{\mathbf v}`$ and $`\hat{\mathbf b}`$ the unit vectors of the asymptote
and of the impact parameter,

```math
\mathbf r_p = q\left(\tfrac{1}{e}\,\hat{\mathbf v} + \tfrac{\sqrt{e^2 - 1}}{e}\,\hat{\mathbf b}\right), \qquad \mathbf v_p = \sqrt{v_\infty^2 + \tfrac{2\mu}{q}}\left(\tfrac{\sqrt{e^2 - 1}}{e}\,\hat{\mathbf v} - \tfrac{1}{e}\,\hat{\mathbf b}\right),
```

which tends to a straight line ($`\hat{\mathbf r}_p = \hat{\mathbf b}`$) as
$`e \to \infty`$ and puts the perihelion on the far side
($`\hat{\mathbf r}_p = \hat{\mathbf v}`$) as $`e \to 1`$.

### Observer and light time

The observer is the Rubin Observatory (MPC code X05). Its heliocentric position
is Earth minus Sun from the JPL ephemeris DE440s [6], plus the geocentric site:

```math
\mathbf r_{\text{obs}} = (\mathbf r_\oplus - \mathbf r_\odot) + \boldsymbol\rho_{\text{site}} .
```

The Sun term matters: the Sun moves about the solar-system barycentre by up to
$`1.4\times10^6`$ km, more than a degree seen from an object at 0.3 au. The
site term (6400 km) is the diurnal parallax, about 9 arcsec at 0.1 au, ninety
times the astrometric noise, and it is one of the few handles on distance in a
short arc.

Light reaching the telescope at $`t`$ left the object at $`t - \tau`$:

```math
\boldsymbol\rho = \mathbf r_{\text{obj}}(t - \tau) - \mathbf r_{\text{obs}}(t), \qquad \tau = \frac{|\boldsymbol\rho|}{c} .
```

At 1 au this shifts the object by about 20 arcsec. $`\tau`$ is found by
iteration; each pass shrinks its error by $`v/c \sim 10^{-4}`$, so three passes
suffice. The angles are $`\alpha = \operatorname{atan2}(\rho_y, \rho_x)`$,
$`\delta = \arcsin(\rho_z/\rho)`$. They are astrometric positions, as the
Minor Planet Center publishes: measured against nearby stars that share the
annual aberration, so no aberration is applied.

### Brightness, visibility and cadence

The apparent magnitude follows the H, G system [7], with $`r`$ and $`\Delta`$ in
au and the phase angle $`\phi`$ between the directions to the Sun and to the
observer:

```math
V = H + 5\log_{10}(r\Delta) - 2.5\log_{10}\big[(1 - G)\,\Phi_1 + G\,\Phi_2\big], \qquad \Phi_i = \exp\!\left[-A_i \left(\tan\tfrac{\phi}{2}\right)^{B_i}\right],
```

with $`G = 0.15`$, $`(A_1, B_1) = (3.33, 0.63)`$, $`(A_2, B_2) = (1.87, 1.22)`$.
An object is observable when $`V \lt 24.5`$, its altitude is above 30°
(airmass below 2) and the Sun is below $`-12°`$. The cadence imitates LSST: one
night every three days, and in each night the first two visible times 30 min
apart, the pair that LSST uses to link a moving object. Each angle receives
Gaussian noise of $`\sigma = 0.1`$ arcsec on the sky, so the noise on
$`\alpha`$ is $`\sigma/\cos\delta`$.

## Method

*To be written with Step 2: the simulator, the inference methods and their
training setup.*

## Baselines

*Gauss initial orbit with differential correction, systematic ranging, and
MCMC as the reference posterior.*

## Results

*Pending.*

## Discussion and limitations

*Pending.*

## Getting started

### Installation

```bash
git clone https://github.com/LoreMonti/Interstellar_Intercept.git
cd Interstellar_Intercept
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Results so far were produced with Python 3.10.13, NumPy 2.2.6, SciPy 1.14.1,
astropy 6.1.7 and jplephem 2.24. The DE440s ephemeris (about 30 MB) is
downloaded by astropy on first use and read from its cache afterwards.

### Usage

*Pending.*

## Repository layout

```
Interstellar_Intercept/
├── src/isointercept/
│   ├── dynamics/
│   │   └── kepler.py    # universal-variable propagation (Laguerre–Conway)
│   ├── observers/
│   │   └── ground.py    # Rubin site relative to the Sun, zenith
│   ├── population/
│   │   └── prior.py     # v_inf from G-star kinematics, perihelion state
│   ├── simulate/
│   │   ├── astrometry.py # light-time corrected ra, dec
│   │   └── cadence.py   # magnitude, visibility, LSST-like cadence, noise
│   ├── inference/
│   │   ├── classical/   # Gauss + least squares, systematic ranging, MCMC
│   │   └── neural/      # set encoders, NPE, flow matching, importance sampling
│   ├── transfer/        # Lambert solver, porkchop grids, learned surrogate
│   ├── decision/        # feasibility probability, value of information, policies
│   └── evaluation/      # calibration (SBC, TARP) and metrics
├── studies/             # one folder per step: scripts, figures, notes
├── tests/               # one test per physical claim
└── data/                # downloaded ephemerides and astrometry (not tracked)
```

`src/` holds only tested physics and methods; every experiment lives in
`studies/`, so each result in the README is reproduced by one script there.

## Tests

```bash
python -m pytest -q -W error
```

Warnings are errors, so a silent `nan` or overflow fails the suite. Every test
compares with a value known independently of the code.

- **Propagation** (`test_kepler.py`): Stumpff values at $`z = \pm 1`$ by hand,
  their limits and continuity at the small-$`z`$ threshold; a quarter turn on a
  circle; 40 000 random hyperbolas and ellipses solved to a residual below
  $`10^{-10}`$, including the nearly parabolic cases where Newton failed;
  conservation of energy and angular momentum (a wrong sign in $`f, g, \dot f,
  \dot g`$ breaks one of them); forward-then-back round trips.
- **Observer** (`test_ground.py`): Rubin's heliocentric state against JPL
  Horizons to 1 km (a missing Sun term would be off by $`10^6`$ km, a missing
  site by 6400 km); the site distance from Earth's centre.
- **Prior** (`test_prior.py`): median $`v_\infty`$ and the solar-apex radiant (a
  wrong sign of the Sun's motion would put it at the antapex); perihelion
  geometry and energy $`v_\infty^2/2`$; the straight-line limit; back-propagation
  over a million years recovering $`\mathbf v_\infty`$.
- **Astrometry** (`test_astrometry.py`): 1I/'Oumuamua against Horizons to
  0.1 arcsec over four days (without light time the error would be 20 arcsec),
  across $`\alpha = 360°`$.
- **Brightness and cadence** (`test_cadence.py`): magnitude against Horizons to
  0.005 mag (distances in km instead of au would add 82 mag); visible hours
  against Horizons altitudes; the pair cadence; noise of 0.1 arcsec within 5 %.
- **End to end** (`test_end_to_end.py`): a least-squares fit to noiseless
  simulated angles, started 1 % away, returns the true state to $`10^{-6}`$, so
  frames, units, times and light time are consistent across all modules.

## Roadmap

Progress, step by step with the lessons learned, is tracked in
[ROADMAP.md](ROADMAP.md).

## References

1. H. D. Curtis, *Orbital Mechanics for Engineering Students*, 4th ed., Butterworth-Heinemann (2020), ch. 3.
2. D. A. Vallado, *Fundamentals of Astrodynamics and Applications*, 4th ed., Microcosm Press (2013), algorithm KEPLER.
3. B. A. Conway, *An improved algorithm due to Laguerre for the solution of Kepler's equation*, Celestial Mechanics 39, 199 (1986).
4. D. J. Hoover, D. Z. Seligman, M. J. Payne, *The population of interstellar objects detectable with the LSST and accessible for in situ rendezvous with various mission designs*, Planetary Science Journal 3, 71 (2022).
5. R. Schönrich, J. Binney, W. Dehnen, *Local kinematics and the local standard of rest*, MNRAS 403, 1829 (2010).
6. R. S. Park, W. M. Folkner, J. G. Williams, D. H. Boggs, *The JPL planetary and lunar ephemerides DE440 and DE441*, Astronomical Journal 161, 105 (2021).
7. E. Bowell et al., *Application of photometric models to asteroids*, in *Asteroids II*, University of Arizona Press (1989), 524.

The full literature review of Step 0, with the works that define the novelty of
this project, is in [studies/0_literature](studies/0_literature/README.md).

## License

MIT, © 2026 Lorenzo Monti. See [LICENSE](LICENSE).
