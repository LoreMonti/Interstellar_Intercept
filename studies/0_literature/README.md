# Step 0 — Literature review and novelty

Closed on 2026-12-03. The four papers closest to the project [1, 8, 12, 16]
were read in full; the others were read from their abstracts and are cited only
for context.

## The four papers read in full

### [1] Farnocchia, Chesley, Micheli 2015 — systematic ranging (JPL Scout)

- A short arc fixes the *attributable* $`\mathcal{A} = (\alpha, \delta, \dot\alpha, \dot\delta)`$;
  the topocentric range and range rate $`(\rho, \dot\rho)`$ are almost free.
  Systematic ranging scans a grid in $`(\rho, \dot\rho)`$ (log-spaced in $`\rho`$),
  fits the best attributable at each node by minimising $`Q = \nu^T W \nu`$,
  and weights each node by the posterior
  $`f_{\text{post}}(\rho, \dot\rho) \propto \exp(-Q/2)\, f_{\text{prior}}(\rho, \dot\rho)`$.
  Monte Carlo samples are then drawn by rejection on the grid.
- Weights are station-specific, $`0.15''`$ to $`1''`$.
- **The prior changes the answer by an order of magnitude**: for 2008 TC3 with
  four observations the impact probability is 0.63 with Jeffreys' prior and
  0.044 with a uniform one. The authors reject Jeffreys' prior because it
  favours small distances, and use a uniform prior operationally.
- **Scout sets the prior to zero for hyperbolic orbits.** The operational
  short-arc system excludes interstellar objects by construction.

*Consequences for this project.* C2 must be re-implemented with a prior that
admits $`e > 1`$, and the comparison must state which prior each method uses.
Prior sensitivity becomes a result to report, not a detail: the neural methods
amortize over the simulator's population prior, so they inherit it.

### [8] Litteri, Vasile 2026 — conditional normalizing flows for cislunar IOD (AAS 26-875)

- Real-NVP flow (16 affine couplings) conditioned by a transformer encoder
  (8 layers, 16 heads) on azimuth/elevation from one ground station;
  noise $`5\times10^{-5}`$ rad; arcs of 10 observations over 50–150 min.
- Training data: **10 NRHO orbits**, 4119 arcs after visibility cuts.
- Loss: flow likelihood plus a physics term that propagates the sampled state
  (RK4) and penalises the observation residuals.
- At inference, samples are drawn **around the latent codes of training
  examples**, $`w = w_{\text{train}} + 0.1\,\varepsilon`$, not from the base
  distribution: the output is a set of warm starts, not a posterior.
- Evaluation: least-squares convergence from the flow's guess, compared with a
  guess at the Moon's position and with the exact state. **No calibration test,
  no comparison with ranging or MCMC.**

*Consequences.* The closest work, but it differs on every axis that matters
here: one narrow orbit family against an open population; warm start against a
calibrated posterior; a weak baseline against the operational one. The claim
"first normalizing flow for short-arc orbit determination" is not available,
and is not needed.

### [12] Sánchez et al. 2021 — Comet Interceptor trajectory design (Acta Astronautica 188)

- Comet Interceptor waits in a Sun–Earth L2 quasi-halo orbit for up to 3 years;
  baseline chemical propulsion with **$`\Delta v \approx 750`$ m/s**
  (1–1.5 km/s counting free departure energy from the Earth–Moon system).
- Analysis is **planar, two-body, intercept at the comet's ecliptic node**
  (95 % of synthetic long-period comets have their optimal intercept there);
  encounter at 0.9–1.2 au, Sun–Earth–comet phase within $`\pm150°`$.
  Method: minimum-$`\Delta v`$ Lambert arc as initial guess, then collocation
  with IPOPT. Departure from L2 counts as about 300 m/s of $`v_\infty`$; a lunar
  swing-by adds about 200 m/s.
- For long-period comets LSST gives years of warning; the Monte Carlo gives a
  95–99 % chance of a target in 6 years. **The target orbit is treated as
  known.**

*Consequences.* Scenario B takes its numbers from here: departure from L2,
$`\Delta v`$ budgets of 0.75, 1 and 1.5 km/s, encounter constraints. The
planar nodal-intercept simplification is a sound first model. Interstellar
objects differ in one decisive way: warning times are weeks to months, not
years, so the orbit is still uncertain when the decision is due.

### [16] Vigren, Eriksson, Edberg, Snodgrass 2023 — target selection for Comet Interceptor

- An **optimal-stopping** rule for Comet Interceptor: accept the current target
  of grade $`c`$, or wait for a better one discovered later, given a discovery
  rate $`\nu`$ and the distribution of grades. For a uniform grade
  distribution the threshold is $`c \ge \nu t/(\nu t + 2)`$.
- The grade of a candidate is **deterministic**: its orbit is assumed known.

*Consequences.* The closest work to Step 4, and it must be cited there. The two
questions are complementary: [16] waits for **another object**; this project
waits for **more observations of the same object**, with the orbit uncertain.
A combined rule (wait for data on this target, or for a different target) is a
natural extension.

## Other works, from abstracts

| Work | Role here |
| --- | --- |
| Milani et al. 2004, admissible region; Spoto et al. 2018 [2] | Physics of the short-arc degeneracy; alternative classical baseline |
| ESA Aegis [3], ESA Meerkat [4] | Systematic ranging is the operational standard in Europe too |
| CMDA 2026, collision probability on too-short arcs [5] | Most recent classical short-arc work |
| Neural classifier of Earth impactors, 2020 [6]; IODA [7] | ML on orbits without posteriors |
| Dorsey et al. 2025, Ōtautahi-Oxford ISO model [9]; Hoover et al. 2022 [10] | Population and LSST yield of interstellar objects |
| Fast-response sail mission, 2021 [11] | Treats orbit uncertainty as negligible |
| Jones et al. 2024, Comet Interceptor mission [13]; Snodgrass et al. 2025 [14] | Mission context; Comet Interceptor as the template for an ISO mission |
| Build-and-wait optimum location, 2022 [15] | Where a waiting spacecraft should sit |

## Novelty — conclusion of Step 0

Nothing found does the following for interstellar objects:

1. infer the orbit posterior from the discovery arc with amortized neural
   inference, **calibrated**, against systematic ranging and MCMC with a prior
   that admits hyperbolic orbits;
2. turn that posterior into a **probability of a feasible intercept**, from
   Earth and from L2;
3. decide **launch now or observe longer** with a value of information,
   complementing the optimal stopping of [16].

The defensible claim rests on the combination and on the honest comparison of
point 1, not on the use of a flow.

## Decisions taken for Step 1

- **Population prior**: no public code was confirmed for [9]. Step 1 starts
  with a simple, documented prior (isotropic arrival directions, $`v_\infty`$
  from local stellar kinematics, in the spirit of [10]); [9] is adopted later
  if its code becomes available.
- **Measurement noise**: $`0.1''`$–$`1''`$ per observation, in the range of
  the station weights of [1].
- **Scenario B**: departure from L2 with the budgets and encounter limits of [12].
- **Scout's code** is not public; its outputs are. Direct comparison is done
  against our own implementation of [1].

## References

1. D. Farnocchia, S. R. Chesley, M. Micheli, *Systematic ranging and late warning asteroid impacts*, Icarus (2015). [arXiv:1504.00025](https://www.arxiv.org/pdf/1504.00025)
2. A. Spoto et al., *Short arc orbit determination and imminent impactors in the Gaia era*, A&A (2018). [arXiv:1801.04004](https://arxiv.org/pdf/1801.04004)
3. *The Aegis Orbit Determination and Impact Monitoring System*. [arXiv:2411.03763](https://arxiv.org/pdf/2411.03763)
4. *The ESA Meerkat Asteroid Guard*. [arXiv:2601.13323](https://arxiv.org/pdf/2601.13323)
5. *Analyzing collision probability for asteroids detected on too short arcs*, CMDA (2026). [link](https://link.springer.com/article/10.1007/s10569-026-10280-8)
6. *Identifying Earth-impacting asteroids using an artificial neural network* (2020). [arXiv:2001.04177](https://arxiv.org/abs/2001.04177)
7. *Exploring the potential of neural networks in early detection…* [d-nb.info](https://d-nb.info/1375186248/34)
8. W. Litteri, M. Vasile, *Physics-Informed Conditional Normalizing Flows for Angles-Only Cislunar Orbit Determination*, AAS 26-875 (2026). [arXiv:2606.30936](https://arxiv.org/html/2606.30936)
9. R. Dorsey et al., *The visibility of the Ōtautahi-Oxford interstellar object population model in LSST*, PSJ (2025). [arXiv:2502.16741](https://arxiv.org/abs/2502.16741v2)
10. D. J. Hoover, D. Z. Seligman, M. J. Payne, *The Population of Interstellar Objects Detectable with the LSST and Accessible for In Situ Rendezvous with Various Mission Designs*, PSJ 3, 71 (2022). [arXiv:2109.10406](https://arxiv.org/html/2109.10406)
11. *A Fast Response Mission to Rendezvous with an Interstellar Object*, Exp. Astron. (2022). [arXiv:2106.14319](https://arxiv.org/pdf/2106.14319)
12. J. P. Sánchez, D. Morante, P. Hermosin, D. Ranuschio, A. Estalella, D. Viera, S. Centuori, G. Jones, C. Snodgrass, C. Tubiana, *ESA F-Class Comet Interceptor: Trajectory design to intercept a yet-to-be-discovered comet*, Acta Astronautica 188, 265 (2021). [arXiv:2107.12999](https://arxiv.org/pdf/2107.12999v1)
13. G. H. Jones et al., *The Comet Interceptor Mission*, Space Sci. Rev. (2024). [PMC10808369](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10808369/)
14. C. Snodgrass, M. Galand, A. Beth, C. Goetz, A. Donaldson, C. Opitom, *Intercepting Interstellar Objects* (2025). [arXiv:2512.00492](https://arxiv.org/abs/2512.00492v1)
15. *Optimum Location to Intercept Interstellar Objects with Build-and-wait Missions* (2022). [arXiv:2209.01392](https://arxiv.org/pdf/2209.01392)
16. E. Vigren, A. I. Eriksson, N. J. T. Edberg, C. Snodgrass, *A Potential Aid in the Target Selection for the Comet Interceptor Mission* (2023). [arXiv:2308.13098](https://pdf.arxiv.org/pdf/2308.13098)
