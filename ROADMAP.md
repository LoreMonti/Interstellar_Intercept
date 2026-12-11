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

- [x] Benchmark: 500 simulated discoveries (prior, one year of LSST-like cadence, first 10 nights), the same for every method
- [x] C1: Gauss initial orbit + differential correction (linearized covariance)

*Lesson: Gauss's method is only a starting point. It ignores light time, which sets a floor of about $`6\times10^4`$ km on its error however short the arc; the least-squares fit removes it. The fit then stalled on 30-minute steps, and the cause was two levels down: the Stumpff closed forms lose digits as $`\varepsilon/z`$, a relative error of $`4\times10^{-9}`$ at $`z = 5\times10^{-8}`$, enough to make the step jitter above tolerance (fixed with Taylor series below $`|z| = 10^{-2}`$). On two nights C1 fails as expected: the covariance ellipsoid holds the truth in only 29 % of the arcs.*

- [x] C2: systematic ranging on the $`(\rho, \dot\rho)`$ plane (operational baseline)

*Lesson: ranging found two bugs in the Kepler solver that 400 000 random orbits had not, because it tries the orbits a random sample rarely contains: fast hyperbolas over a few days, and steps through perihelion. Vallado's logarithmic guess is asymptotic and on short times had the wrong sign; Laguerre's step overshot where $`F' = r`$ is small. Both are fixed (smaller of two guesses; a bracket with bisection). Two more traps were numerical, not physical: the normal matrix looked singular only because angles and angular rates differ by nine orders of magnitude (scaling by its diagonal fixed it), and on three nights the posterior was narrower than one grid cell, so one node took all the weight and coverage looked like 45 % until the grid was refined around the peak. That was not the end: a later grid reached 92 % on three nights and still sat on a false ridge in about one arc in ten, because the true peak can fall between two coarse distances. Coverage alone did not reveal it; checking that the best node fits at least as well as the truth did. Full-orbit fits from every distance now find the peaks, none is missed in 300 arcs, and coverage is 93, 92 and 94 % on two, three and five nights.*

- [x] C3a: adaptive Metropolis in ridge coordinates, with jumps between peaks

*Lesson: in plain coordinates the chains did not move (split $`\hat R = 4.8`$); coordinates that straighten the ridge fixed it. A good $`\hat R`$ then proved nothing about the place: started from the false ridges of C2, the chains converged on them with $`\hat R = 1.007`$, and agreement with C2 is weak evidence when C2 provides the starts. Arcs with two real peaks needed jumps between chains, and a single chain left on a negligible peak was enough for $`\hat R = 182`$ with a correct median. It now converges on 295 arcs of 300.*

- [x] Benchmark: nights more than 15 days apart are not linked

*Lesson: the worst arc of C3 ($`\hat R = 1.36`$) was a fault of the benchmark, not of the sampler. Object 81 had its first two nights 264 days apart, because it passed near the Sun in the sky in between; no survey would link them. The limit changed 15 arcs of 500, and the largest $`\hat R`$ on two nights fell to 1.03.*

- [x] C3b: NUTS on a PyTorch propagator, started without ranging: the independent check of C3a

*Lesson: the check worked where it mattered and failed where NUTS is weak. On three and five nights it reproduced C3a on all 20 objects tested, object 27 included. But it needed three fixes first: Stan's metric shrinkage towards $`10^{-3}I`$ swamped directions with variance $`10^{-6}`$ (trees 20 times deeper); on two nights the spread of $`\dot\rho`$ grows with $`\rho`$, a funnel cured by sampling $`\dot\rho/\rho`$; and on three nights half the starts fell into a second peak $`10^{-4}`$ to $`10^{-12}`$ as dense, where NUTS cannot leave, so the chains split by basin and $`\hat R`$ reached 618 until the peaks were weighed by their Laplace mass. On two nights it still does not mix along the long, slowly varying ridge (12 % of the weight on a plateau where C2 and C3a put 0.3 %): I first blamed two peaks, and the profile along $`\rho`$ showed one ridge. There C2 remains the check.*
- [x] N1: neural posterior estimation with a normalizing flow (DeepSets encoder, neural spline flow, a million simulated arcs)
- [x] N1b: the same, also given the least-squares curvature of the arc and its error

*Lesson: calibration passed and hid the real result. N1 holds the truth inside its 95 % region in 93–96 % of 500 benchmark arcs, but on five nights its distance interval is 26 times wider than the exact one (C2), and it does not narrow from five to ten nights: the prior itself would be calibrated. Giving it the curvature (N1b) gained little (22 times). I then blamed the flow's resolution, and a quick test seemed to agree; it did not, because I had compared the geometric direction with the fit of the observed one, which light time moves by hundreds of standard errors. Separate tests settled it: given the true distance as an input the flow reaches 0.7 %, a second flow inside N1b's window gains nothing, and an attention encoder only 1.6 times; a least-squares fit gives the distance to 0.04 %. The summary, not the density, is where the information is lost.*
- [x] N2: the same posterior estimator with a transformer encoder (self-attention between observations, pooling by a learned query)

*Lesson: attention helped, but less than the short test promised. Trained as long as N1b, N2 reached a lower validation loss (−20.04 against −19.29) and narrowed the distance interval by 1.4 times on three nights and 1.25 on five; in a 15 000-step test the gain had been 1.6. It stays 18 times wider than C2 on five nights. A hybrid that kept only the network's distance and did the rest with an exact fit matched C2, but it was mostly the classical method, so it was dropped: the network itself must learn the summary.*
- [x] N2b: N2 given Laplace's closed-form distance as an input, with the flow modelling only the correction to it

*Lesson: the bottleneck was a precise regression, not the encoder or the scale of the inputs. Short runs showed it step by step: the context alone, without the angular rates, was a flawed test (0.71); with them it matched the full encoder (0.20); Laplace's distance as an input brought it to 0.105, a better formula (adaptive polynomial degree, the observer's fitted acceleration, the $`r^3`$ term) to 0.036, and modelling the correction instead of $`\ln\rho`$ to 0.0034. Trained in full, N2b is as wide as C2 on the typical arc of three and five nights; the worst tenth stays 10 times wider, where the arc has little curvature. A first benchmark run overflowed in the sinh of tail samples: the correction is now clipped at ten times the reference.*
- [ ] N3: NPE + importance sampling with the exact likelihood
- [ ] Flow-matching posterior estimation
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
