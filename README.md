# Interstellar Intercept

When an interstellar object is discovered, only a few nights of observations
exist, its orbit is uncertain, and the launch window is closing. This project
asks how likely an intercept is, given those first observations, and whether it
is better to launch now or to wait for more data. Classical short-arc orbit
determination is compared with simulation-based neural inference on simulated
discoveries never seen in training, and the whole pipeline is replayed on the
real discoveries of 1I/'Oumuamua, 2I/Borisov and 3I/ATLAS.

> Work in progress: Steps 0 (literature) and 1 (simulator) are done, and of
> Step 2 the classical methods C1, C2 and C3 (two independent samplers) and the
> neural methods N1, N1b, N2 and N2b. Results, figures and key numbers will be added as
> each step is completed.

**Key results so far**

- The simulator reproduces JPL Horizons for 1I/'Oumuamua to 0.03 arcsec, and
  Rubin's position to 39 m.
- On two-night arcs, a least-squares orbit holds the truth inside its 95 %
  covariance ellipsoid in only 29 % of 100 simulated discoveries; systematic
  ranging does so in 93 %.
- From three nights on both are calibrated (90–95 %), with least squares 17 to
  24 times faster (0.2–0.3 s against 4–7 s per arc).
- An MCMC sampler that evaluates the exact posterior gives the same median
  distance as ranging, to 0.4 % of the 90 % interval on the typical arc; it
  converges on 295 arcs out of 300. A second sampler (NUTS) started without
  ranging agrees with it to 4 % of the interval on three and five nights.
- A neural posterior trained on a million simulated arcs is calibrated
  (92–96 % inside its 95 % region) and 300 times faster than MCMC
  (0.13 s per arc), but on five nights its distance interval is 22 times
  wider than the exact one; diagnostic runs place the loss in the encoder.
- Given the Laplace estimate of the distance as an input and asked only for
  the correction to it (N2b), the network matches the exact posterior: its
  distance interval is 1.00 and 1.12 times as wide on three and five nights,
  with 93–95 % coverage, still at 0.13 s per arc.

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

continued to $`z \lt 0`$ with $`\cosh`$ and $`\sinh`$. Near $`z = 0`$ the
closed forms subtract nearly equal numbers and lose digits as $`\varepsilon/z`$
(a relative error of $`4\times10^{-9}`$ at $`z = 5\times10^{-8}`$, which a
30-minute step reaches), so for $`|z| \lt 10^{-2}`$ they are replaced by their
Taylor series to $`z^4`$, accurate to $`10^{-18}`$ there.

The equation is solved for $`\chi`$ with the Laguerre–Conway step [3]

```math
\Delta\chi = \frac{5F}{F' + \mathrm{sign}(F')\sqrt{\left|16F'^2 - 20FF''\right|}} ,
```

which reduces to Newton's step $`F/F'`$ where the curvature $`F''`$ is small.
Plain Newton failed on about 1 orbit in 20 000 (nearly parabolic or very
eccentric ones), where the tangent overshoots; Laguerre–Conway converged on
all 400 000 orbits tested, in at most 22 iterations.

For a hyperbola $`\chi`$ grows only like $`\ln\Delta t`$, so a linear
starting guess overflows $`\cosh`$ on long times, and Vallado's logarithmic
guess $`\chi_{0,\mathrm{V}}`$ [2] is used there. That guess is asymptotic: on a
fast hyperbola over a few days it was 80 times too large or even had the wrong
sign. The guess is therefore the smaller in size of the two forms,

```math
\chi_0 = \mathrm{sign}(\Delta t)\,\min\left(\frac{\sqrt{\mu}\,|\Delta t|}{r_0},\ |\chi_{0,\mathrm{V}}|\right),
```

the first from $`d\chi/dt = \sqrt{\mu}/r`$ at short times. Near perihelion
$`F' = r`$ is small and even the Laguerre step can land far beyond the root.
Since $`F' = r \gt 0`$, $`F`$ is increasing and its sign tells on which side of
the root $`\chi`$ lies, so each object keeps a bracket
$`[\chi_{\mathrm{lo}}, \chi_{\mathrm{hi}}]`$ and bisects when a step leaves it.
Both fixes came from systematic ranging (see [Method](#method)), which tries
exactly the orbits a random test rarely contains; with them, 2.8 million
random orbits converge. The state then follows from the Lagrange coefficients

```math
\mathbf r = f\,\mathbf r_0 + g\,\mathbf v_0, \qquad \mathbf v = \dot{f}\,\mathbf r_0 + \dot{g}\,\mathbf v_0 ,
```

```math
f = 1 - \frac{\chi^2}{r_0} C, \quad g = \Delta t - \frac{\chi^3}{\sqrt{\mu}} S, \quad \dot{f} = \frac{\sqrt{\mu}}{r\,r_0}\,(zS - 1)\,\chi, \quad \dot{g} = 1 - \frac{\chi^2}{r} C .
```

### The prior population

Interstellar objects are assumed to share the kinematics of nearby G stars, as
in [4]: a Gaussian velocity ellipsoid around the local standard of rest (LSR)
with dispersions $`(\sigma_R, \sigma_\phi, \sigma_z) = (26, 18, 15)`$ km/s,
turned by a vertex deviation of 12°. Seen from the Sun, the Sun's own motion
relative to the LSR, $`(11.1, 12.24, 7.25)`$ km/s [5], is subtracted:

```math
\mathbf v_\infty = R(v_d)\,\mathbf w - \mathbf v_\odot, \qquad \mathbf w \sim \mathcal N\big(0, \mathrm{diag}(\sigma_R^2, \sigma_\phi^2, \sigma_z^2)\big) .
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
suffice. The angles are $`\alpha = \mathrm{atan2}(\rho_y, \rho_x)`$,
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

The question of Step 2 is what a few nights of angles say about the orbit.
Every method below gets the same arcs and returns either one orbit with a
covariance or a distribution over orbits; Step 3 turns that into a probability
of intercept.

### The benchmark

Five hundred discoveries are simulated once and shared by every method
(`studies/2_inference/make_benchmark.py`, seed 2026). For each object the
prior gives the perihelion state; the time of perihelion is uniform over a
year of survey, with a 180-day margin so that objects found before and after
perihelion both occur. One year of the cadence above is run, and an object
counts as discovered at the first run of at least 2 nights with a visible
pair, no two in a row more than 15 days apart. The limit matters because an
object can pass near the Sun in the sky and come back months later: two pairs
that far apart would not be linked to the same object. The arc ends with the
run, or after 10 nights. To vary the arc length, `first_nights` cuts each arc
to its first 2, 3, 5 or 10 nights; an arc with fewer is used whole (of the
first 100, 3 have fewer than 3 nights, 7 fewer than 5, 16 fewer than 10).
It took 1478 draws to get 500 discoveries:
most objects of the prior never become brighter than $`V = 24.5`$. The median
arc has 20 observations and the median $`H`$ of the discovered objects is
16.9, against $`H \in [15, 23]`$ drawn.

| Parameter | Value | Why |
|---|---|---|
| Objects | 500 (first 100 used below) | enough for a 95 % coverage to $`\pm 2`$ % at 500 |
| Survey start | MJD 61000 | inside the LSST era |
| Survey length | 122 nights (1 year) | one full season of every sky region |
| Nights kept | 10 | longer arcs no longer change the decision |
| Discovery | 2 nights with a pair | an LSST-like tracklet linkage |
| Longest gap between nights | 15 days | pairs further apart would not be linked |
| $`H`$ | uniform, 15 to 23 | from Borisov-sized to small 'Oumuamua-like bodies |

### C1: Gauss initial orbit and least squares

Gauss's method [1, ch. 5] uses three observations, at times
$`t_1 \lt t_2 \lt t_3`$ with directions $`\hat{\mathbf L}_i`$ and observer
positions $`\mathbf R_i`$. If the arc is short, the positions at $`t_1, t_3`$
follow from the middle one through the Lagrange series truncated after the
first terms,

```math
f_i \approx 1 - \frac{\mu\,\tau_i^2}{2r_2^3}, \qquad g_i \approx \tau_i - \frac{\mu\,\tau_i^3}{6r_2^3}, \qquad \tau_i = t_i - t_2 ,
```

and requiring the three positions $`\mathbf R_i + \rho_i\hat{\mathbf L}_i`$ to
lie in one plane gives the distance $`\rho_2 = A + \mu B / r_2^3`$ in terms of
determinants of the directions. With $`r_2^2 = |\mathbf R_2 + \rho_2\hat{\mathbf L}_2|^2`$
this becomes one polynomial of degree 8,

```math
r_2^8 + a\,r_2^6 + b\,r_2^3 + c = 0, \qquad a = -(A^2 + 2AE + R_2^2), \quad b = -2\mu B (A + E), \quad c = -\mu^2 B^2 ,
```

with $`E = \mathbf R_2\cdot\hat{\mathbf L}_2`$. Each positive real root with
$`\rho_2 \gt 0`$ is a candidate orbit; more than one can survive, which is the
range ambiguity of angles-only orbit determination. Gauss ignores light time,
which sets a floor of about $`6\times10^4`$ km on its error however short the
arc, so it is only a starting point.

Differential correction then fits all $`N`$ observations with the exact model
(propagation and light time). The residuals, computed minus observed, are
angles on the sky divided by the noise,

```math
r_{\alpha,j} = \frac{(\alpha_j^{\mathrm{c}} - \alpha_j)\cos\delta_j}{\sigma}, \qquad r_{\delta,j} = \frac{\delta_j^{\mathrm{c}} - \delta_j}{\sigma},
```

with $`\Delta\alpha`$ wrapped to $`(-\pi, \pi]`$. Because they are in units of
$`\sigma`$, Gauss–Newton gives the covariance of the state directly:

```math
P = (J^TJ)^{-1}, \qquad \Delta\mathbf x = -P\,J^T\mathbf r ,
```

with $`J`$ by central differences (steps $`10^{-7}|\mathbf r|`$ and
$`10^{-7}|\mathbf v|`$). A step that raises the cost is halved; when no
halving helps the fit is at the minimum. The loop stops when every
$`|\Delta x_k| \lt 10^{-3}\sqrt{P_{kk}}`$. Every Gauss candidate is corrected
and the one with the lowest cost is kept. On a noiseless arc the fit returns
the true state to 2 m.

The weakness is built in: $`P`$ is the curvature of the cost at its minimum,
a Gaussian ellipsoid. On two nights the cost valley in distance is long and
curved, and an ellipsoid cannot follow it.

### C2: systematic ranging

Ranging [8] parameterises an orbit at the mid-arc epoch $`t_0`$ by what the
angles fix well, the *attributable* $`A = (\alpha, \delta, \dot\alpha, \dot\delta)`$,
and by what they hardly fix, the distance $`\rho`$ from the observer and the
radial velocity $`\dot\rho`$. With $`\hat{\mathbf u}(\alpha, \delta)`$ the line
of sight,

```math
\mathbf r = \mathbf R + \rho\,\hat{\mathbf u}, \qquad \mathbf v = \dot{\mathbf R} + \dot\rho\,\hat{\mathbf u} + \rho\left(\dot\alpha\,\partial_\alpha\hat{\mathbf u} + \dot\delta\,\partial_\delta\hat{\mathbf u}\right),
```

where $`|\partial_\alpha\hat{\mathbf u}| = \cos\delta`$. The unknown pair
$`(\rho, \dot\rho)`$ is covered by a grid: 60 values of $`\ln\rho`$ from 0.003
to 10 au and 61 of $`\dot\rho`$ from $`-100`$ to $`100`$ km/s. At each node the
attributable is fitted to all observations (Gauss–Newton as in C1, all nodes
at once), which makes every node a full orbit with cost
$`Q = \sum r^2`$, and the node gets the weight

```math
w \propto e^{-Q/2}\,p(\rho, \dot\rho), \qquad p \propto \rho\;[v_\infty \lt 200\ \mathrm{km/s}] ,
```

where the factor $`\rho`$ is the cell size of a grid uniform in $`\ln\rho`$
and the cut keeps every hyperbola up to 200 km/s; the prior used for
asteroids, as in JPL's Scout, does not admit hyperbolic orbits at all.

On three nights this plain grid fails, and the reason shapes the method. The
posterior in $`(\rho, \dot\rho)`$ becomes a ridge so thin and so diagonal that
$`\ln\rho`$ and $`\dot\rho`$ are correlated to better than 0.9999: at a
given $`\rho`$ only a band of $`\dot\rho`$ a few hundredths of a km/s wide
fits the data, while the grid step is 3.3 km/s. The nodes then miss the ridge, and refining a box around the best
of them zooms into the wrong place: on 'Oumuamua the best node had
$`Q = 49`$ against $`Q = 1.2`$ on the ridge, and the truth lay outside the
95 % region. So the grid follows the ridge instead:

1. On the coarse grid the attributable is fitted at every node.
2. At each $`\rho`$ of the grid, $`\dot\rho`$ is fitted together with the
   attributable (five parameters), starting from the best node of that row.
   This gives the ridge $`\dot\rho^*(\rho)`$, $`A^*(\rho)`$ and its width
   across $`\dot\rho`$, $`\sigma = \sqrt{P_{55}}`$ with $`P = (J^TJ)^{-1}`$.
3. From each of these 60 points the whole orbit is fitted, $`\rho`$ included
   (six parameters). Each start slides to the bottom of its own valley, and
   the distinct minima inside the prior are the peaks of the posterior. 13
   distances are laid across each peak and join the axis.
4. At each distance, 31 values of $`\dot\rho`$ cover $`\pm 6\sigma`$ around
   the ridge, cut to the prior. A ridge that lies outside the prior can still
   have a flank inside it, and that flank counts.
5. Cells of the $`\ln\rho`$ axis holding more than 1/40 of the weight are split
   in four, until none is left. The axis is uneven, so each node weighs
   $`e^{-Q/2}\rho\;\Delta\ln\rho\;\Delta\dot\rho`$.

Step 3 is what makes the method reliable. The true peak can be so thin that it
falls between two distances of the coarse grid, and a false ridge elsewhere
then has the lower cost: ranking the rows by cost put benchmark object 27 at
0.35 au with $`Q = 733`$, while it is at 2.03 au. The check is simple and is
part of the coverage study: the best node must fit the data at least as well
as the true orbit does, to within 1 in $`Q`$.

| Choice | Value | Why |
|---|---|---|
| Coarse grid | 60 values of $`\ln\rho`$ (0.003–10 au) × 61 of $`\dot\rho`$ ($`\pm 100`$ km/s) | near-Earth flybys to the discovery limit; the prior in $`\dot\rho`$ |
| Peaks | full-orbit fits from 60 distances | finds peaks thinner than the grid step, and more than one |
| Rows kept | cost within 60 of the best | $`e^{-30}`$ of the peak density |
| Refinement | no cell above 1/40 of the weight | resolves thin peaks and wide posteriors alike |
| Normal matrix | scaled by its diagonal | angles, angular rates and $`\dot\rho`$ differ by up to nine orders of magnitude |

Two numerical details decide whether the fits are right. The normal matrix
looked singular, with entries from $`10^{11}`$ to $`10^{20}`$; it is not, and
dividing it by its diagonal, $`M_{ij} = (J^TJ)_{ij}/(d_i d_j)`$ with
$`d_i = \sqrt{(J^TJ)_{ii}}`$, solves it cleanly. Along the ridge $`M`$ is also
nearly singular, so the plain Gauss–Newton step is huge in one combination of
parameters; capping it component by component turned it off the descent
direction and the fit stalled. Levenberg–Marquardt solves
$`(M + \lambda I)\,\Delta = \mathbf g`$ instead, with $`\lambda`$ divided by 3
after a step that lowers $`Q`$ and multiplied by 10 otherwise.

### C3: MCMC

C3 samples the posterior itself, with no grid, to serve as the reference for
the other methods:

```math
\ln p(\boldsymbol\theta \mid \text{data}) = -\tfrac12 Q(\boldsymbol\theta) + \ln\rho + \text{const}, \qquad \boldsymbol\theta = (\ln\rho, \dot\rho, \alpha, \delta, \dot\alpha, \dot\delta),
```

with the same prior as ranging ($`\ln\rho`$ is the Jacobian of sampling in
$`\ln\rho`$). Two versions are built, independently so that each checks the
other: C3a, an adaptive random-walk Metropolis, the reference; and C3b, NUTS
on a differentiable propagator, its check.

#### C3a: adaptive Metropolis

A random walk in $`\boldsymbol\theta`$ does not work: the posterior is the
thin, curved ridge above, a step with one fixed covariance cannot follow it,
and on two nights the chains stayed where they started (split
$`\hat R = 4.8`$). The chains therefore move in coordinates that straighten
the ridge, taken from ranging:

```math
\dot\rho = \dot\rho^*(\ln\rho) + \sigma(\ln\rho)\,z, \qquad A = A^*(\ln\rho) + \mathbf s(\ln\rho)\,\sigma z + \delta A ,
```

where $`\dot\rho^*`$, $`A^*`$ are the mean and $`\sigma`$ the spread of the
ranging posterior at each distance, $`\mathbf s = dA/d\dot\rho`$ across it, all
interpolated linearly in $`\ln\rho`$. The map is triangular and its Jacobian is
$`\sigma(\ln\rho)`$, which multiplies the density. In these coordinates
$`(\ln\rho, z, \delta A)`$ the proposal is Gaussian with the covariance of the
chains themselves, adapted during warm-up [9] and then frozen.

Some arcs have two separate peaks in distance, which no random walk crosses.
Every second step is therefore a jump,
$`\mathbf x' = \mathbf x + \mathbf x_a - \mathbf x_b`$: four times out of five
$`a`$ and $`b`$ are two other chains (differential evolution [11]), once they
are two ranging nodes, which also frees a chain alone on its peak. Both are
symmetric, so the Metropolis rule is unchanged.

| Choice | Value | Why |
|---|---|---|
| Chains | 32, vectorised | enough for split $`\hat R`$ and for the jumps |
| Steps | 3000 warm-up, 10 000 kept per chain | brings split $`\hat R`$ below 1.01 also on most arcs with two peaks |
| Starts | half by ranging weight, half by weight$`^{0.1}`$ | over-dispersed starts make agreement a test of convergence [10] |
| Outliers | in the first half of warm-up, a chain 10 below the median log density restarts from another | a chain alone on a negligible peak would stay there (as in DREAM [12]) |
| Proposal | $`2.38/\sqrt{d}`$ times the adapted covariance, scale tuned to 25 % acceptance | the classic optimum for random-walk Metropolis |
| Convergence | split $`\hat R \lt 1.01`$, effective sample size [10] | per coordinate, the worst one reported |

C3 is not independent of C2: ranging sets its coordinates, its starts and some
of its jumps. The density is evaluated exactly at every step, but a peak that
ranging does not know is one the chains are unlikely to visit: with an earlier
version of C2, which picked false ridges, C3 converged on them with
$`\hat R = 1.007`$. Agreement between the two is therefore no proof that the
peak is right; the cost check of C2 against the truth is, and so is C3b.

#### C3b: NUTS, started without ranging

C3b shares only the density with C3a and C2: not the starts, not the
coordinates, not the moves. Hamiltonian Monte Carlo [13] gives the point
$`\mathbf x`$ a momentum $`\mathbf p`$ and follows
$`H = -\ln p(\mathbf x) + \tfrac12 \mathbf p^T M^{-1}\mathbf p`$ with leapfrog
steps, so one iteration can cross the posterior along its gradient; NUTS [13]
doubles each trajectory until its ends start to come back (the U-turn) and
draws the next point from it with probability $`e^{-H}`$ [14].

The gradient needs a differentiable propagator. Differentiating the solver's
iterations would follow its path, not the root; the implicit function theorem
gives the derivative of the root $`\chi^*`$ of $`F(\chi, \mathbf x) = 0`$
directly, and one Newton step from it with $`r`$ held fixed,

```math
\chi = \chi^* - \frac{F(\chi^*, \mathbf x)}{r(\chi^*)}, \qquad \frac{\partial\chi}{\partial\mathbf x} = -\frac{1}{r}\frac{\partial F}{\partial\mathbf x}, \qquad \frac{\partial F}{\partial\chi} = r,
```

leaves the value unchanged and gives PyTorch exactly that gradient; the rest
of the propagation is ordinary autograd. Its values equal the NumPy ones to
$`5\times10^{-12}`$ and its derivatives match finite differences to
$`10^{-5}`$, also across perihelion.

The chains move in $`\mathbf u = (\ln\rho,\ \dot\rho/\rho,\ \text{scaled } A)`$.
On two nights the spread of $`\dot\rho`$ grows in proportion to $`\rho`$
along the ridge (6 km/s at 2.8 au, 13 km/s at 6 au for object 0), a funnel
that forced NUTS into tiny steps; $`\dot\rho/\rho`$, a rate like
$`\dot\alpha`$ and $`\dot\delta`$, has about the same spread everywhere. The
change adds $`\ln\rho`$ to the log density, which becomes
$`-\tfrac12 Q + 2\ln\rho`$.

Sixteen starts are drawn uniformly in $`\ln\rho`$ over the whole box, with
random $`\dot\rho`$ and the attributable of a polynomial fit of the angles,
and each descends to its nearest peak by Levenberg–Marquardt with the exact
Jacobian. On three nights they often find a second, lower peak at another
distance, and no Hamiltonian trajectory crosses the empty gap between two
peaks: the chains would split by the size of each basin, not by the weight
of each peak. Each peak is therefore weighed by its Laplace mass,

```math
m \propto p(\mathbf u^*)\,\sqrt{\det\Sigma}, \qquad \Sigma = (J^TJ)^{-1},
```

peaks with less than 1/1000 of the total are dropped, the chains are shared
among the rest by mass (at least two each, for $`\hat R`$), and the samples
are drawn from the peaks in proportion to $`m`$.

| Choice | Value | Why |
|---|---|---|
| Chains | 16, in lockstep | one batched posterior call per leapfrog step |
| Iterations | 500 warm-up, 1000 kept | NUTS samples are far less correlated than random-walk ones |
| Warm-up | step size by dual averaging to 0.8 acceptance [13]; dense mass matrix per chain, in doubling windows | each chain adapts to its own peak |
| Metric shrinkage | towards the chain's own diagonal | variances span twelve orders of magnitude; Stan's fixed $`10^{-3}I`$ swamped the narrow directions and made trees 20 times deeper |
| Tree depth | at most 8 (256 steps) | longer trees did not converge on two nights either |
| Peaks | Laplace mass, dropped below 1/1000 | NUTS cannot weigh peaks it cannot move between |

### N1: neural posterior estimation

C2 and C3 take seconds to a minute per arc; Step 3 needs the posterior of
thousands of simulated futures. Neural posterior estimation [15] moves that
cost into training: a network $`q(\theta \mid x)`$ is fitted once on simulated
pairs (orbit, arc) by minimizing

```math
\mathcal L = -\,\mathbb E_{(\theta, x) \sim p(\theta)\,p(x \mid \theta)}
\big[\log q(\theta \mid x)\big],
```

whose minimum over all densities is the true posterior $`p(\theta \mid x)`$,
and a new arc then costs one pass of the network. The pairs come from the
simulator of the benchmark with another seed (`make_training.py`: a million
arcs from about 3.1 million prior draws), so the network is trained on the
prior and the noise model it is tested on, and never on benchmark objects.

**Inputs.** An arc is a set of 4 to 20 observations, and the network must not
depend on their order or number. A DeepSets encoder [16] applies the same
network $`\phi`$ to every observation, averages, and maps the average and the
per-arc inputs to a summary $`h`$:

```math
h = \rho_{\text{net}}\Big(\tfrac{1}{n}\textstyle\sum_i \phi(o_i),\ c\Big).
```

Each observation $`o_i`$ is measured from the middle one, so that the same
motion in another part of the sky gives the same numbers: its time, its
orthographic position about the middle line of sight (bounded, since ten
nights can sweep tens of degrees), its residual from a straight line fitted in
time (in arcsec, folded by $`\mathrm{asinh}`$: this is where the
curvature, and so the distance, shows), and the observer's displacement. The
per-arc inputs $`c`$ are the middle line of sight, the observer's position and
velocity, and the number of observations.

**Targets.** $`\theta`$ is the geometric state at the epoch of the middle
observation, seen from Rubin: $`\ln\rho`$, $`\mathrm{asinh}`$ of
$`\dot\rho/\rho`$ (as in C3b), the direction as an offset from the middle
observation, and the two angular rates. The heavy tails of $`\dot\rho/\rho`$
and of the rates are folded by $`\mathrm{asinh}`$, and $`\theta`$ is
standardized.

**Density.** $`q(\theta \mid h)`$ is a neural spline flow [17] (8
rational-quadratic coupling transforms, from the `zuko` library): flexible
enough for the curved, two-peaked posteriors of two nights.

| Choice | Value | Why |
|---|---|---|
| Arc length | 2 to 10 nights, drawn per arc at each step | one network for every arc length |
| Encoder | $`\phi`$: 3 layers of 128; $`\rho_{\text{net}}`$: 3 layers of 256 to a 128-d $`h`$ | permutation invariant, any number of observations |
| Flow | 8 spline transforms, hidden (256, 256) | 1.25 million weights in all |
| Training | 200 000 steps of 512 arcs, AdamW, one-cycle learning rate to $`10^{-3}`$ | about 100 passes, each with new cuts; 1.5 hours on the CPU (the Apple GPU was no faster: the batches are built in NumPy) |
| Validation | 2 % of the arcs, with a fixed cut each; the best checkpoint is kept | no early stopping: the loss was still falling at the end |

**N1b: the curvature, given.** On three nights or more the distance is fixed
by the curvature of the arc, a part in $`10^4`$ of its length. N1b also
receives a weighted least-squares parabola $`x(t) = a + b\,t + c\,t^2`$ fitted
to each sky coordinate, as $`c_x, c_y`$ and their standard errors under the
astrometric noise, so that it knows how far to trust them (on two nights the
curvature is barely constrained). Everything else is unchanged.

![N1b training](studies/2_inference/figures/n1b_training.png)

*N1b training and validation loss (top) and learning rate (bottom). The two
losses stay together: no overfitting. The loss can go below zero because
$`q`$ is a density.*

**N2: the observations attend to each other.** The mean of DeepSets processes
each observation alone, so the curvature, a relation between points, must
survive an average of per-point features. N2 keeps N1b's inputs and flow and
replaces the encoder with a transformer [18]: each observation becomes a
64-d token, and so does the per-arc context; three pre-norm layers of
self-attention with four heads let every token weigh all the others,

```math
a_{ij} = \mathrm{softmax}_j\!\left(\frac{q_i\cdot k_j}{\sqrt d}\right),\qquad
t_i \leftarrow t_i + \sum_j a_{ij}\,v_j ,
```

with padding masked out; a learned query then pools the tokens [19], and
the pooled vector with the context token is mapped to $`h`$. It stays
permutation invariant, has 1.33 million weights, and trains in 3.5 hours
with the same schedule.

![N2 training](studies/2_inference/figures/n2_training.png)

*N2 training and validation loss (top) and learning rate (bottom). The best
validation loss is −20.04, against −19.29 for N1b.*

**N2b: the network refines a closed-form distance.** The diagnostics below
showed that no encoder turns raw angles into the distance as precisely as a
fit. N2b gives N2 the classical closed form of Laplace's method [20] as an
extra input and lets the flow model only the correction to it. With
$`\mathbf r=\mathbf R+\rho\,\mathbf u`$, two time derivatives and
$`\ddot{\mathbf r}=-\mu\mathbf r/r^3`$ give

```math
\rho\,\ddot{\mathbf u}+2\dot\rho\,\dot{\mathbf u}+\ddot\rho\,\mathbf u
= -\ddot{\mathbf R}-\mu\frac{\mathbf R+\rho\mathbf u}{r^3} .
```

Dotting with $`\mathbf u\times\dot{\mathbf u}`$ removes the unknown
$`\dot\rho`$ and $`\ddot\rho`$:

```math
\rho_L=-\frac{(\mathbf u\times\dot{\mathbf u})\cdot
\left(\ddot{\mathbf R}+\mu\mathbf R/r^3\right)}
{(\mathbf u\times\dot{\mathbf u})\cdot\ddot{\mathbf u}} ,
```

solved for $`r=|\mathbf R+\rho_L\mathbf u|`$ by three fixed-point steps.
$`\mathbf u`$, $`\dot{\mathbf u}`$, $`\ddot{\mathbf u}`$ come from a
polynomial fit to the tangent-plane positions, whose degree grows with the
arc, $`\mathrm{clip}(n_\mathrm{nights}-3,2,5)`$: a quadratic cannot follow
ten nights (2.3 % median error), a quintic on three nights only fits noise.
The observer's $`\ddot{\mathbf R}`$ comes from the same polynomial in time,
so it is not a gravity term but whatever the observer does. On the training
set the formula alone gives $`\ln\rho`$ to 0.22 % (three nights) down to
0.05 % (ten nights), usable on 99.5 % of the arcs. The network receives
$`\mathrm{asinh}(|\mathbf R_0|/\rho_L)`$, a validity flag and the two
fitted rates, and the flow models

```math
\theta_0' = \mathrm{asinh}\!\left(\frac{\ln\rho-\ln\rho_L}{0.01}\right),
```

whose Jacobian is added to the log-density; where $`\rho_L`$ is unusable it
models $`\ln\rho`$ as N2. In a short run this change of target narrowed the
interval 30 times more than the input alone. The formula is classical, but
it only gives a reference: the correction, the uncertainty and the other
five coordinates are the network's.

![N2b training](studies/2_inference/figures/n2b_training.png)

*N2b training and validation loss (top) and learning rate (bottom). The best
validation loss is −22.17; part of the gain over N2 is the change of
variable, so the comparison that counts is the width below.*

## Baselines

C1 and C2 are the classical baselines and C3 (MCMC) the reference posterior.
All methods see the same benchmark arcs, cut to the same number of nights, with
the same noise model, and are judged by the same test: a
method is calibrated if the truth falls inside its 95 % region in 95 % of the
arcs. For C1 the region is the covariance ellipsoid,
$`d^2 = \mathbf e^TP^{-1}\mathbf e \lt 12.59`$ (the 95 % point of $`\chi^2_6`$,
with $`\mathbf e`$ the error of the fitted state); for C2 it is the set of
highest-weight nodes holding 95 % of the weight, and the truth is placed on
the grid by fitting its attributable like any node; for C3 it is the
highest-density region in all six coordinates, and the level of the truth is
the fraction of samples with a higher density. N1 is judged in the same way,
with $`q`$ in place of the posterior density, on all 500 benchmark objects.
Since calibration alone is passed by any density that is too wide (the prior
itself is calibrated), N1 is also compared arc by arc with C2: the width of
its 90 % interval of $`\rho`$, over that of C2.

## Results

Coverage of the classical methods on the first 100 benchmark objects, each arc
cut to its first 2, 3, 5 or 10 nights
(`studies/2_inference/coverage_c1_c2.py`):

| Method | Nights | Failed or missed | Truth inside 95 % region | Median level | Time per arc |
|---|---|---|---|---|---|
| C1 | 2 | 7 | 29 % | d² = 244.5 | 0.32 s |
| C1 | 3 | 1 | 90 % | d² = 5.9 | 0.24 s |
| C1 | 5 | 1 | 95 % | d² = 5.4 | 0.28 s |
| C1 | 10 | 1 | 94 % | d² = 4.8 | 0.29 s |
| C2 | 2 | 0 | 93 % | 0.49 | 4.5 s |
| C2 | 3 | 0 | 92 % | 0.51 | 4.0 s |
| C2 | 5 | 0 | 94 % | 0.49 | 6.7 s |

"Missed" counts the C2 grids whose best node fits worse than the truth by more
than 1 in $`Q`$.

A calibrated method puts the truth inside its 95 % region in 95 % of the
arcs; with 100 arcs the binomial standard error is 2 %, so anything from
about 91 % to 99 % is consistent with calibration. For C1 the median level is
the median $`d^2`$, which for a calibrated Gaussian is 5.35 (the median of
$`\chi^2_6`$); for C2 it is the median weight of the nodes that beat the
truth, 0.5 if calibrated. The C1 coverage is over the arcs whose
fit converged. The one failure from three nights on is object 31, whose whole
arc is two nights.

On two nights C1 breaks down: 7 fits fail, and where they converge the
covariance holds the truth in only 29 % of the arcs, with a median
$`d^2`$ of 244 instead of 5.35. Ranging, on the same arcs, is calibrated (93 %).
From three nights on the Gaussian approximation is adequate and C1 is
calibrated within the noise, at 1/17 to 1/24 of the cost of C2.

C3 on the same arcs (`studies/2_inference/coverage_c3.py`):

| Nights | Truth inside 95 % region | Median level | Shift from C2 (median, max) | Converged | Largest R-hat | Time per arc |
|---|---|---|---|---|---|---|
| 2 | 94 % | 0.56 | 0.004, 0.016 | 98 % | 1.031 | 41 s |
| 3 | 93 % | 0.55 | 0.002, 0.014 | 97 % | 1.115 | 40 s |
| 5 | 96 % | 0.50 | 0.002, 0.010 | 100 % | 1.008 | 45 s |

The shift is the difference between the C3 and C2 medians of $`\rho`$, in units
of the C3 90 % interval. Converged means split $`\hat R \lt 1.01`$.

C3b against C3a on 20 objects (the first 15, and 27, 50, 53, 73 and 79, where
C2 or C3a once had trouble; `studies/2_inference/compare_c3b.py`). Each cell is
the difference of a quantile of $`\rho`$, C3b minus C3a, in units of the C3a
90 % interval: median over the arcs, and the largest in size.

| Nights | 5 % | 50 % | 95 % | C3b converged | Largest R-hat | Divergences | Time per arc, C3b | C3a |
|---|---|---|---|---|---|---|---|---|
| 3 | 0.003, +0.013 | 0.003, −0.012 | 0.006, −0.034 | 100 % | 1.003 | 6 | 122 s | 90 s |
| 5 | 0.006, +0.017 | 0.002, −0.010 | 0.004, −0.040 | 100 % | 1.003 | 0 | 138 s | 110 s |

Times are on one core, with the other eight busy.

On two nights C3b is not a check, and is left out of the table. On objects
0, 10 and 79 it gave $`\hat R`$ of 1.12, 1.70 and 2.24. The posterior there is
not two peaks but one long ridge whose height changes slowly, and NUTS chains
crawl along it: on object 10 C2 puts 0.3 % of the weight beyond 2 au, C3a
about 0.2 %, C3b about 12 %; on object 79, 63 %, 65 % and 33 %. There C2, which
integrates on a grid and needs no chains, is the check of C3a, and the two
agree.

N1, N1b, N2 and N2b on all 500 benchmark objects
(`studies/2_inference/coverage_n1.py`; time per arc on one core, for 4000
samples):

| Model | Nights | Truth inside 95 % region | Median level | Width of the 90 % interval of $`\rho`$, over C2 (10, 50, 90 %) | Time per arc |
|---|---|---|---|---|---|
| N1 | 2 | 96.0 % | 0.42 | 0.42, 0.64, 1.95 | 0.13 s |
| N1 | 3 | 93.8 % | 0.48 | 2.4, 6.0, 47 | 0.13 s |
| N1 | 5 | 93.4 % | 0.49 | 9.4, 26, 183 | 0.13 s |
| N1 | 10 | 95.2 % | 0.51 | – | 0.13 s |
| N1b | 2 | 94.4 % | 0.50 | 0.40, 0.59, 1.53 | 0.13 s |
| N1b | 3 | 93.8 % | 0.48 | 1.9, 4.7, 53 | 0.13 s |
| N1b | 5 | 93.6 % | 0.53 | 7.9, 22, 172 | 0.13 s |
| N1b | 10 | 92.2 % | 0.51 | – | 0.13 s |
| N2 | 2 | 93.6 % | 0.50 | 0.36, 0.60, 1.46 | 0.13 s |
| N2 | 3 | 92.4 % | 0.56 | 1.5, 3.4, 28 | 0.13 s |
| N2 | 5 | 93.4 % | 0.52 | 6.9, 18, 103 | 0.13 s |
| N2 | 10 | 92.8 % | 0.55 | – | 0.18 s |
| N2b | 2 | 93.2 % | 0.51 | 0.37, 0.59, 1.28 | 0.13 s |
| N2b | 3 | 93.2 % | 0.49 | 0.85, 1.00, 2.1 | 0.13 s |
| N2b | 5 | 95.2 % | 0.52 | 0.97, 1.12, 10 | 0.13 s |
| N2b | 10 | 95.0 % | 0.51 | – | 0.13 s |

With 500 arcs the standard error of the coverage is 1 %. The width ratio is
over the first 100 objects, where C2 was run. The networks are calibrated
at every arc length and 300 times faster than C3, but from three nights on
they are much wider than the exact posterior: on five nights N1b knows the
distance to about 4 %, C2 to 0.16 %. Attention (N2) narrows the interval by
1.4 times on three nights and 1.25 on five, far from closing the gap. N2b
closes it: on the typical arc of three and five nights its interval is as
wide as C2's and centred on it (median move 0.04 and 0.10 C2 widths, C2's
median inside its 90 % interval on 95–97 % of the arcs). The worst tenth on
five nights is still 10 times wider. On two nights they are narrower than C2
on most arcs, where the posterior is a long ridge, and the C2 median falls
inside their 90 % interval on only 61–64 % of the arcs: they are calibrated on
average, but not arc by arc.

Where the information is lost was found with short diagnostic runs (15 000
steps on the training set, $`\ln\rho`$ on held-out arcs of five nights;
scratch experiments, not kept as scripts):

| Test | 90 % width of $`\ln\rho`$ | Calibrated | What it shows |
|---|---|---|---|
| Exact posterior (C2) | 0.0016 | yes | the information is in the arcs |
| DeepSets encoder (as N1) | 0.19 | yes | the reference for the rows below |
| Oracle: the true $`\ln\rho`$ with noise 0.002 as an extra input | 0.0071 | yes | the flow can represent narrow posteriors |
| Attention encoder (3 transformer layers) | 0.12 | yes | a stronger encoder helps little |
| Time-ordered observations into a plain MLP | 0.13 | yes | so does dropping the symmetry |
| A second flow inside N1b's own interval | as N1b | yes | no extra resolution to gain |

The loss is not in the density estimator but in the summary: no encoder
tried turns the observations into the distance as precisely as a fit does,
and none narrows from five to ten nights. A least-squares orbit (C1) gives
$`\ln\rho`$ to 0.0004 on five nights, with an honest error, and a network
given that estimate as input came out 15 times narrower than its control in
a short run (trained on only 12 000 arcs, so both overfitted and the run is
indicative only).

## Discussion and limitations

**Where each method wins.** C2 is calibrated at every arc length tested and
the only classical method usable on two nights, which is when a launch
decision is most urgent. C1 is 14 to 24 times faster and as good from three
nights on, so in practice it takes over once the arc reaches three nights.
Neither is fast enough to run inside a decision loop over thousands of
simulated futures, which is the motivation for the neural methods to come.

**What the networks do and do not learn.** N1 and N1b are calibrated and
300 times faster than MCMC, which is what Step 3 needs, but they use only
part of the information in arcs of three nights or more: their intervals of
$`\rho`$ are 5 to 22 times wider than the exact ones. The tests above place
the loss in the encoder, not in the flow. A transformer trained as long as
N1b (N2) recovered only a little of it, 1.25 to 1.4 times; a classical fit
recovers it all. The curvature that fixes the distance is a part in
$`10^4`$ of the arc's length, and neither a mean nor attention extracts so
small a signal from the raw inputs. Given Laplace's closed form as a
reference (N2b), the network matches C2 on the typical arc; it fails where
the formula is weak, on arcs with little curvature, so its tail is 10 times
wider. On two nights the formula cannot be used and N2b is N2. Calibration alone would have hidden all of this: the prior
itself is calibrated, so the networks were also compared arc by arc with C2.

**What mattered most.** Not the method but the numerics under it: two
convergence failures of the Kepler solver, a normal matrix with entries over
nine orders of magnitude, and a grid coarser than the posterior. The last one
came back in a quieter form: a version of C2 with 92 % coverage on three
nights, within the noise of a calibrated method, had settled on a false
ridge in about one arc in ten. Coverage did not show it and neither did
$`\hat R`$; comparing the best cost with that of the truth did.

**Where the result is not perfect.** C3 does not converge on 5 arcs of 300.
They have $`\hat R`$ between 1.01 and 1.12, and their median distance still
agrees with C2 to 1 % of the interval.
On two nights C2 was also compared with a dense brute-force grid on
five arcs: the medians of $`\rho`$ agree to 1 %, the 5 % and 95 % quantiles to
about 8 % of the interval width. C1 at three nights (90 %) is at the low edge
of the acceptable range; the full 500 objects would settle it.

**What the model leaves out.** Two-body motion around the Sun only, no planets
and no non-gravitational acceleration ('Oumuamua had one); Gaussian noise of
exactly known size, with no outliers, no timing errors and no star-catalogue
biases; a single observatory. Real short arcs are harder on all counts.

**Two samplers, one answer, with limits.** C3b, started without ranging,
reproduces C3a on every three- and five-night arc tested, including object 27,
where an earlier C2 had found a false peak. Two things limit that check. The
weights of separate peaks come from the Laplace approximation, not from the
chains, so where two peaks both matter C3b checks where they are, not how much
each weighs. And on two nights NUTS does not mix along the long ridge at all
(above), so there the only check of C3a is C2. Each C3b arc takes about two
minutes on one core, except object 53 (16 to 21 minutes), whose chains run into
the largest tree at every iteration.

**What is not novel.** Gauss's method, least-squares orbit determination and
systematic ranging are standard [1, 2, 8]. The changes here are a prior that
admits hyperbolic orbits up to $`v_\infty = 200`$ km/s, and a grid that follows
the ridge and its peaks. Adaptive Metropolis, differential-evolution jumps and
NUTS are standard too [9, 11, 13]. The new part of the
project is the comparison with neural inference and its use in a launch
decision, still to come.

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

Run from the repository root:

| script | what it does |
|---|---|
| `studies/2_inference/make_benchmark.py` | simulates the 500 discoveries, writes `data/benchmark.npz` (a few minutes) |
| `studies/2_inference/coverage_c1_c2.py` | coverage of C1 and C2 against arc length, writes `studies/2_inference/results/coverage_c1_c2.md` (about 10 minutes on 9 cores) |
| `studies/2_inference/coverage_c3.py` | coverage and convergence of C3 and its agreement with C2, writes `studies/2_inference/results/coverage_c3.md` (about 70 minutes on 9 cores) |
| `studies/2_inference/make_training.py` | simulates training arcs for the neural methods with another seed, writes `data/training.npz` (a million arcs: about 20 minutes on 9 cores, 0.7 GB; `--n` for fewer) |
| `studies/2_inference/train_n1.py` | trains N1 on `data/training.npz`, keeps the best weights in `data/models/n1.pt` and a log (`--curvature` for N1b, in `n1b.pt`; `--curvature --encoder transformer` for N2, in `n2.pt`, about 3.5 hours; `--curvature --encoder transformer --laplace` for N2b, in `n2b.pt`, the same time; `--steps 2000` for a quick check); about 1.5 hours |
| `studies/2_inference/plot_n1_training.py` | training and validation loss against step, with the learning rate, writes `studies/2_inference/figures/n1_training.png` (`--log`, `--out` for N1b) |
| `studies/2_inference/coverage_n1.py` | calibration of N1 on the 500 benchmark objects and its width against C2, writes `studies/2_inference/results/coverage_n1.md` (`--model data/models/n1b.pt` for N1b, `n2.pt` for N2, `n2b.pt` for N2b); 15 minutes the first time, then a few (the C2 quantiles are kept in `data/`) |
| `studies/2_inference/compare_c3b.py` | C3b (NUTS) against C3a on 20 arcs of three and five nights, writes `studies/2_inference/results/compare_c3b.md` (about 20 minutes on 9 cores) |

```bash
python studies/2_inference/make_benchmark.py
python studies/2_inference/coverage_c1_c2.py
python studies/2_inference/coverage_c3.py
python studies/2_inference/compare_c3b.py
python studies/2_inference/make_training.py
python studies/2_inference/train_n1.py
python studies/2_inference/train_n1.py --curvature
python studies/2_inference/plot_n1_training.py
python studies/2_inference/coverage_n1.py --model data/models/n1b.pt
```

As a library, a two-night arc of 1I/'Oumuamua and its ranging posterior:

```python
import numpy as np
from isointercept.inference.classical.ranging import ranging
from isointercept.simulate.astrometry import observe
from isointercept.simulate.cadence import simulate_arc

mu = 1.32712440018e11                                   # km^3/s^2
r0 = np.array([1.858154937534548e8, 7.489462109555319e7, 3.574798909833158e7])
v0 = np.array([41.42575209997117, 2.291692741411083, 16.72624069521949])
mjd, ra, dec = simulate_arc(np.random.default_rng(0), r0, v0, 58051.0,
                            22.08, 58049, 2, mu)

t0, rho, rho_dot, w, X, Q, ridge = ranging(mjd, ra, dec, mu)
print(f"distance: {np.sum(w * rho) / 1.495978707e8:.2f} au (weighted mean)")
```

## Repository layout

```
Interstellar_Intercept/
├── src/isointercept/
│   ├── dynamics/
│   │   ├── kepler.py    # universal-variable propagation (Laguerre–Conway)
│   │   └── kepler_torch.py # the same in PyTorch, with implicit gradients
│   ├── observers/
│   │   └── ground.py    # Rubin site relative to the Sun, zenith
│   ├── population/
│   │   └── prior.py     # v_inf from G-star kinematics, perihelion state
│   ├── simulate/
│   │   ├── astrometry.py # light-time corrected ra, dec
│   │   ├── cadence.py   # magnitude, visibility, LSST-like cadence, noise
│   │   ├── discovery.py # objects from the prior, discovery, arc cuts
│   │   └── batch.py     # the same discoveries, batched, for training sets
│   ├── inference/
│   │   ├── classical/
│   │   │   ├── gauss.py         # Gauss initial orbit, degree-8 polynomial
│   │   │   ├── least_squares.py # differential correction and covariance (C1)
│   │   │   ├── ranging.py       # systematic ranging on (rho, rho_dot) (C2)
│   │   │   ├── mcmc.py          # adaptive Metropolis in ridge coordinates (C3a)
│   │   │   ├── posterior_torch.py # the C3 posterior in PyTorch, with gradient
│   │   │   ├── nuts.py          # No-U-Turn Sampler on many chains at once
│   │   │   └── mcmc_nuts.py     # NUTS from random starts, peaks by Laplace (C3b)
│   │   └── neural/
│   │       ├── features.py  # arcs to network inputs, orbits to targets
│   │       └── npe.py       # DeepSets encoder + neural spline flow (N1)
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
  their limits, and agreement with 40-digit `mpmath` near $`z = 0`$; a quarter turn on a
  circle; 40 000 random hyperbolas and ellipses solved to a residual below
  $`10^{-10}`$, including the nearly parabolic cases where Newton failed;
  conservation of energy and angular momentum (a wrong sign in $`f, g, \dot{f},
  \dot{g}`$ breaks one of them); forward-then-back round trips; and the three
  cases that once failed (a 30-minute step, a wrong-sign starting guess, a
  step through perihelion), each failing on the old code.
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
- **Gauss** (`test_gauss.py`): on 'Oumuamua one candidate lies close to the
  truth, and every candidate is in front of the observer
  ($`\rho_2 \gt 0`$); on light-time-free angles the error shrinks as
  $`\tau^2`$ with the arc (a missing term of the polynomial breaks the
  scaling); on real angles it stops at the light-time floor of about
  $`6\times10^4`$ km.
- **Least squares** (`test_least_squares.py`): a noiseless arc fitted to the
  true state within 10 km from Gauss's guess; over 100 noisy arcs the mean
  $`d^2`$ is 6 and 95 % fall below 12.59 (residuals not divided by $`\sigma`$,
  or without $`\cos\delta`$, would move the mean far from 6).
- **Discovery** (`test_discovery.py`): arcs cut to pairs on 10 nights; nights
  more than 15 days apart are not linked; a faint object is never discovered;
  `first_nights` keeps whole nights.
- **Ranging** (`test_ranging.py`): batched prediction against `observe`; the
  attributable-to-state map rebuilds the true state (a missing $`\cos\delta`$
  in $`\partial_\alpha\hat{\mathbf u}`$ moves the velocity by km/s);
  residuals of a 1 $`\sigma`$ offset equal $`-1`$; the fit at the true
  $`(\rho, \dot\rho)`$ finds the true attributable; the $`v_\infty`$ cut
  gives zero weight; a two-night arc of 'Oumuamua inside its 95 % region and
  spread over a range of distances; on a three-night arc where the grid once
  chose a false ridge, the best node fits at least as well as the truth.
- **MCMC** (`test_mcmc.py`): $`\hat R`$ and effective size on chains with known
  answers; a correlated Gaussian with scales over many orders of magnitude
  recovered to 5 %; two peaks 30 $`\sigma`$ apart sampled with their true
  weights (a random walk alone would return 0.5 each); the log posterior equal
  to that of the ranging nodes; three nights of 'Oumuamua converged, around the
  truth and in agreement with ranging.
- **Batched simulation** (`test_batch.py`): the same objects are discovered as
  by `discover`, at the same times, with the same noiseless angles, and the
  noise has the size $`\sigma`$ on the sky; so the neural methods train on
  exactly the simulator of the benchmark.
- **N1** (`test_npe.py`): the night cuts equal those of the classical methods;
  orbit to targets and back is exact to a metre; inputs stay bounded on arcs
  that sweep tens of degrees; the encoder ignores the order of the
  observations and the padding; on a toy problem with a known Gaussian answer
  the loss reaches its entropy within 0.1, so $`\log q`$ is a normalized
  density in the units of $`\theta`$; the curvature fit of N1b returns the
  coefficient of an exact parabola, and its error matches the spread over
  4000 noisy copies to 5 %, so N1b is told neither a wrong curvature nor a
  wrong confidence in it. The Laplace distance of N2b is within 0.5 % of
  the truth on the median arc of three, five and ten nights; the relative
  target maps back to $`\theta`$ to $`10^{-10}`$ and its log-Jacobian
  matches finite differences, so the density stays normalized.
- **Differentiable propagation** (`test_kepler_torch.py`): values equal the
  NumPy propagator on 20 000 orbits; the Jacobian of $`(\mathbf r, \mathbf v)`$
  matches finite differences on long arcs, one-hour arcs (Taylor branch of the
  Stumpff functions) and through perihelion (a missing term of
  $`\partial\chi/\partial\mathbf x`$ would give an error of order one).
- **NUTS** (`test_nuts.py`): the torch posterior equals that of C3a plus the
  Jacobian $`\ln\rho`$ of $`\dot\rho \to \dot\rho/\rho`$; its gradient
  matches finite differences; NUTS recovers a correlated Gaussian with
  variances over ten orders of magnitude to 0.05 $`\sigma`$ in the mean and
  10 % in the variance, with no divergences.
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
8. D. Farnocchia, S. R. Chesley, M. Micheli, *Systematic ranging and late warning asteroid impacts*, Icarus (2015), doi:10.1016/j.icarus.2015.05.032.
9. H. Haario, E. Saksman, J. Tamminen, *An adaptive Metropolis algorithm*, Bernoulli 7, 223 (2001).
10. A. Gelman et al., *Bayesian Data Analysis*, 3rd ed., CRC Press (2013), ch. 11.
11. C. J. F. ter Braak, *A Markov Chain Monte Carlo version of the genetic algorithm Differential Evolution*, Statistics and Computing 16, 239 (2006).
12. J. A. Vrugt et al., *Accelerating Markov chain Monte Carlo simulation by differential evolution with self-adaptive randomized subspace sampling*, International Journal of Nonlinear Sciences and Numerical Simulation 10, 273 (2009).
13. M. D. Hoffman, A. Gelman, *The No-U-Turn Sampler: adaptively setting path lengths in Hamiltonian Monte Carlo*, Journal of Machine Learning Research 15, 1593 (2014).
14. M. Betancourt, *A conceptual introduction to Hamiltonian Monte Carlo*, arXiv:1701.02434 (2017).
15. G. Papamakarios, I. Murray, *Fast ε-free inference of simulation models with Bayesian conditional density estimation*, Advances in Neural Information Processing Systems 29 (2016).
16. M. Zaheer et al., *Deep Sets*, Advances in Neural Information Processing Systems 30 (2017).
17. C. Durkan, A. Bekasov, I. Murray, G. Papamakarios, *Neural spline flows*, Advances in Neural Information Processing Systems 32 (2019).
18. A. Vaswani et al., *Attention is all you need*, Advances in Neural Information Processing Systems 30 (2017).
19. J. Lee, Y. Lee, J. Kim, A. Kosiorek, S. Choi, Y. W. Teh, *Set Transformer: a framework for attention-based permutation-invariant neural networks*, Proceedings of the 36th International Conference on Machine Learning, PMLR 97 (2019).
20. A. Milani, G. F. Gronchi, *Theory of Orbit Determination*, Cambridge University Press (2010), ch. 9.

The full literature review of Step 0, with the works that define the novelty of
this project, is in [studies/0_literature](studies/0_literature/README.md).

## License

MIT, © 2026 Lorenzo Monti. See [LICENSE](LICENSE).
