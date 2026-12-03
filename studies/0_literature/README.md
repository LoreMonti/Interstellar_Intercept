# Step 0 — Literature review and novelty

First pass, 2026-12-03, from abstracts and search summaries. Every entry marked
*to read* must be checked against the full text before it is cited in the
README or a paper.

## What exists

### Short-arc orbit determination (the classical baseline)

| Work | What it does | Relevance |
| --- | --- | --- |
| Chesley 2005; Farnocchia, Chesley, Micheli 2015, *Icarus* [1] | **Systematic ranging**: a raster scan in topocentric range and range rate $`(\rho, \dot\rho)`$, with the plane-of-sky position and motion fixed by the astrometry | Method C2; the core of JPL **Scout**, which gives orbits and hazard within minutes of discovery |
| Milani et al. 2004, admissible region; Spoto et al. 2018, *A&A* [2] | Admissible region and the propagation of the probability density from residuals to the set of possible orbits on very short arcs | Physics of the degeneracy; alternative classical baseline |
| ESA Aegis / NEOCC [3]; ESA Meerkat [4] | Operational impact monitoring; Meerkat uses systematic ranging after Chesley and Farnocchia | Confirms C2 as the operational standard in Europe too |
| CMDA 2026, collision probability for too-short arcs [5] | Admissible region + virtual asteroids for impact probability | Most recent classical work: *to read* |

### Machine learning for orbit determination

| Work | What it does | Gap left |
| --- | --- | --- |
| Hefele et al. 2020 [6] | Neural classifier flagging Earth impactors from orbital elements | Classification, no posterior over the orbit |
| IODA (thesis-level, ~2025) [7] | Neural network for initial orbit determination on very short spans | *to read*; point estimate? |
| Physics-informed conditional normalizing flows, cislunar, 2026 [8] | Conditional flow for angles-only short-arc OD, seeding least squares | **Closest method**: same tool, but cislunar and geocentric, no interstellar objects, no decision |

### Interstellar objects: population and missions

| Work | What it does | Gap left |
| --- | --- | --- |
| Dorsey et al. 2025, *PSJ*, Ōtautahi-Oxford model [9] | ISO population model and its LSST yield (6–51 asteroidal ISOs) | Candidate **prior** for the simulator; code availability unconfirmed |
| Hoover et al. 2022 [10] | ISOs detectable by LSST and accessible to rendezvous missions | Accessibility with the orbit known |
| Fast-response sail mission, 2021 [11] | Holding orbit, launch once the orbit is confirmed | **Treats orbit uncertainty as negligible** |
| Sánchez et al. 2021, Comet Interceptor trajectories [12]; Jones et al. 2024 [13] | Reachable region from L2 set by the $`\Delta v`$ budget | Scenario B reference; comets, orbit known |
| Snodgrass et al. 2025, *Intercepting Interstellar Objects* [14] | White paper: Comet Interceptor as the template for an ISO mission | Motivation; no method |
| Build-and-wait optimum location [15]; grading of targets within the $`\Delta v`$ budget [16] | Where to wait; whether a target is reachable | No inference from the discovery arc |

## Novelty, as of this pass

Nothing found that does any of the following for interstellar objects:

1. infer the orbit **posterior** from the discovery arc with amortized neural inference, benchmarked against systematic ranging and MCMC;
2. propagate that posterior into a **probability of a feasible intercept**, for launch from Earth and from L2;
3. treat **launch now or wait** as a decision with a value of information.

The closest work [8] uses the same tool (conditional flows on angles-only short arcs) in another regime. The claim must therefore rest on 2 and 3 and on the comparison in 1, not on "first normalizing flow for orbit determination".

## Still to check

- [ ] Full text of [1], [8], [12], [16]: methods, numbers, code.
- [ ] Whether Scout's code or its outputs are public, to compare against it directly.
- [ ] Code of a usable ISO population model ([9] or the older Engelhardt/Hoover models).
- [ ] A last targeted search on "interstellar object" + "posterior" / "Bayesian" / "launch decision" just before writing the paper.

## References

1. D. Farnocchia, S. R. Chesley, M. Micheli, *Systematic ranging and late warning asteroid impacts*, Icarus (2015). [arXiv:1504.00025](https://www.arxiv.org/pdf/1504.00025)
2. A. Spoto et al., *Short arc orbit determination and imminent impactors in the Gaia era*, A&A (2018). [arXiv:1801.04004](https://arxiv.org/pdf/1801.04004)
3. *The Aegis Orbit Determination and Impact Monitoring System*. [arXiv:2411.03763](https://arxiv.org/pdf/2411.03763)
4. *The ESA Meerkat Asteroid Guard*. [arXiv:2601.13323](https://arxiv.org/pdf/2601.13323)
5. *Analyzing collision probability for asteroids detected on too short arcs*, CMDA (2026). [link](https://link.springer.com/article/10.1007/s10569-026-10280-8)
6. *Identifying Earth-impacting asteroids using an artificial neural network* (2020). [arXiv:2001.04177](https://arxiv.org/abs/2001.04177)
7. *Exploring the potential of neural networks in early detection…* [d-nb.info](https://d-nb.info/1375186248/34)
8. *Physics-Informed Conditional Normalizing Flows for Angles-Only Cislunar Orbit Determination* (2026). [arXiv:2606.30936](https://arxiv.org/html/2606.30936)
9. R. Dorsey et al., *The visibility of the Ōtautahi-Oxford interstellar object population model in LSST*, PSJ (2025). [arXiv:2502.16741](https://arxiv.org/abs/2502.16741v2)
10. D. Hoover et al., *The Population of Interstellar Objects Detectable with the LSST and Accessible for In Situ Rendezvous* (2022). [arXiv:2109.10406](https://arxiv.org/html/2109.10406)
11. *A Fast Response Mission to Rendezvous with an Interstellar Object*, Exp. Astron. (2022). [arXiv:2106.14319](https://arxiv.org/pdf/2106.14319)
12. J. P. Sánchez et al., *ESA F-Class Comet Interceptor: Trajectory Design to Intercept a Yet-to-be-Discovered Comet* (2021). [arXiv:2107.12999](https://arxiv.org/pdf/2107.12999v1)
13. G. H. Jones et al., *The Comet Interceptor Mission*, Space Sci. Rev. (2024). [PMC10808369](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10808369/)
14. C. Snodgrass et al., *Intercepting Interstellar Objects* (2025). [arXiv:2512.00492](https://arxiv.org/abs/2512.00492v1)
15. *Optimum Location to Intercept Interstellar Objects with Build-and-wait Missions* (2022). [arXiv:2209.01392](https://arxiv.org/pdf/2209.01392)
16. *Probability of intercepting a target within the $`\Delta v`$ budget* (2023). [arXiv:2308.13098](https://pdf.arxiv.org/pdf/2308.13098)

Author lists marked "et al." and titles of [7], [15], [16] are from search summaries and must be completed from the papers.
