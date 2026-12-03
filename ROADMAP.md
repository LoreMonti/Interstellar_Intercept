# Roadmap

The theory lives in the [README](README.md); this file records what was done, step by step, and what each step taught.

## Step 0 — Literature review and novelty

- [x] Operational short-arc practice: JPL Scout, systematic ranging, admissible regions
- [x] Simulation-based inference applied to orbit determination
- [x] Rapid-response and interceptor missions (Comet Interceptor, sail and L2 concepts)
- [x] Interstellar-object population models and Rubin detection rates
- [x] Novelty table: who did what, and the claim this project can defend ([studies/0_literature](studies/0_literature/README.md))

*Lesson: the abstracts hid the two facts that matter most. Scout sets the prior to zero for hyperbolic orbits, so the operational baseline cannot see an interstellar object as it stands; and the closest neural work samples around training examples, so it gives warm starts, not a posterior. Only the full texts showed either.*

## Step 1 — Simulator

- [x] Hyperbolic two-body propagation with universal variables
- [x] Interstellar-object prior population
- [x] Ground observer (Rubin) with light-time correction, cadence and astrometric noise
- [x] Known-answer tests: noiseless observations recover the orbit; energy is conserved
- [x] Validation against JPL Horizons: Rubin's position to 39 m, 1I/'Oumuamua astrometry to 0.03 arcsec, magnitude to 0.001 mag

*Lesson: the bugs that mattered were silent. Newton's method failed on one orbit in 20 000, and only a test on 40 000 random orbits found it (fixed with the Laguerre–Conway step). The observer was first placed at the solar-system barycentre instead of the Sun, an error of up to a degree that no unit test of the code alone would catch; comparing with Horizons did. A batch solver stopped converging because round-off kept one far hyperbola just above tolerance, so converged objects are now frozen. And NumPy's `@` raises false warnings on Apple processors, so rotations use `einsum` to keep warnings fatal in the tests.*

## Step 2 — Orbit inference: classical against neural

- [ ] C1: Gauss initial orbit + differential correction (linearized covariance)
- [ ] C2: systematic ranging on the $`(\rho, \dot\rho)`$ plane (operational baseline)
- [ ] C3: MCMC (NUTS), the reference posterior
- [ ] N1: neural posterior estimation with a normalizing flow
- [ ] N2: flow-matching posterior estimation
- [ ] N3: NPE + importance sampling with the exact likelihood
- [ ] Set encoders for a variable number of observations: DeepSets and a small transformer
- [ ] Calibration (SBC, TARP), distance to the MCMC posterior (C2ST), runtime, all against arc length
- [ ] Live training window: 4–6 fixed validation objects in the $`(\rho, \dot\rho)`$ plane, true value as a cross and the network's current samples as a cloud, next to the loss curve and a periodic SBC plot; frames saved to disk for a README GIF

## Step 3 — Reachability

- [ ] Scenario A: launch from Earth, constraint on $`C_3`$
- [ ] Scenario B: spacecraft waiting at Sun–Earth L2, constraint on on-board $`\Delta v`$
- [ ] Lambert solver and porkchop grid (exact reference)
- [ ] Learned surrogate for the minimum cost

## Step 4 — Launch-or-wait decision

- [ ] Probability of a feasible intercept under the posterior
- [ ] Policies compared: point estimate, probability threshold, value of information

## Step 5 — Replay of the real discoveries

- [ ] 1I/'Oumuamua, 2I/Borisov, 3I/ATLAS with their real astrometry, day by day after discovery

## Step 6 — Extension to debris (optional)

- [ ] Same pipeline with an observer in low Earth orbit and geocentric dynamics

## Possible extensions

- [ ] **SNPE (sequential NPE)** — refines the posterior on a single object, giving up amortization; add it if N1–N3 are not accurate enough on the shortest arcs.
- [ ] **NRE (neural ratio estimation)** — learns the likelihood ratio instead of the posterior; add it if the posterior is too complex for a flow.
