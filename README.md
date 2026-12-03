# Interstellar Intercept

When an interstellar object is discovered, only a few nights of observations
exist, its orbit is uncertain, and the launch window is closing. This project
asks how likely an intercept is, given those first observations, and whether it
is better to launch now or to wait for more data. Classical short-arc orbit
determination is compared with simulation-based neural inference on simulated
discoveries never seen in training, and the whole pipeline is replayed on the
real discoveries of 1I/'Oumuamua, 2I/Borisov and 3I/ATLAS.

> Work in progress: the project is at Step 0 (literature review). Results,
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

*To be written with Step 1: hyperbolic two-body motion, the angles-only
observation model, the short-arc degeneracy in range and range rate, and the
Lambert problem for the intercept.*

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

### Usage

*Pending.*

## Repository layout

```
Interstellar_Intercept/
├── src/isointercept/
│   ├── dynamics/        # hyperbolic two-body propagation (universal variables)
│   ├── observers/       # ground telescope (Rubin), orbiting sensor (Step 6)
│   ├── population/      # prior population of interstellar objects
│   ├── simulate/        # cadence, light time, astrometric noise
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

*Pending.*

## Roadmap

Progress, step by step with the lessons learned, is tracked in
[ROADMAP.md](ROADMAP.md).

## References

*Pending: filled in with Step 0.*

## License

MIT, © 2026 Lorenzo Monti. See [LICENSE](LICENSE).
