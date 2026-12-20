# ML Surrogate for Aircraft Aerodynamics (ONERA CRM)

> 🚧 **Work in progress**: challenge closes on **1 February 2027**.

A machine-learning model that replaces an expensive flow simulation of an airliner. Built for the **ONERA CRM challenge** of the École Polytechnique *Data Camp 2026* (MSc Data Science).

- 🏁 Challenge: [Codabench, ONERA CRM](https://www.codabench.org/competitions/18483/)
- 📦 Starting kit: [x-datascience-datacamp/codabench_onera_crm](https://github.com/x-datascience-datacamp/codabench_onera_crm)

## Problem

ONERA ran **468 RANS simulations** of the NASA/Boeing **Common Research Model**, a reference airliner geometry, over a grid of flight conditions: **13 Mach numbers × 12 angles of attack × 3 stagnation pressures**. Every run uses the same surface mesh of **260,774 points**.

**Task:** given the flight conditions (Mach, angle of attack, stagnation pressure) of an unseen run, predict the **air density at every surface point**. That is one 260,774-value field per run.

**Available data (288 training runs):**

| Input | Shape | Content |
|---|---|---|
| `conditions` | (n_runs, 3) | flight conditions |
| `fields` | (n_runs, 260774) | wall density |
| `geometry` | (260774, 6) | point coordinates and surface normals |
| `components` | (260774,) | surface component of each point (wing, pylon, fuselage, nacelle, ...) |

## Why it is hard

- **Extrapolation:** runs are split by Mach line, so whole Mach numbers are unseen. The final test includes Mach numbers **outside the training range**, where the flow regime changes (transonic shocks).
- **Metric:** a component-weighted relative mean absolute error. The wing and pylon weigh 0.3 each, the fuselage and nacelle 0.2 each, whatever their number of points.
- **Compute budget:** training and evaluation must fit in **1 hour** on a single NVIDIA T4 GPU (16 GB), with 8 vCPUs and 32 GB of RAM.

## Validation protocol

Model selection relies on three held-out training Mach lines that mimic the test split:

- **Mach 0.50:** interpolation between two subsonic lines
- **Mach 0.88:** interpolation between two transonic lines
- **Mach 0.93:** extrapolation above the remaining range

The public leaderboard is only used as a sanity check, to avoid overfitting it.

## Approach

**Baseline:** proper orthogonal decomposition (POD) of the fields + Gaussian-process regression on flight conditions. It scores 6.2% relative error on validation and 5.8% on the public test lines.

**Planned improvements:**

1. Normalise the density fields by stagnation pressure.
2. Tune the number of POD modes and the Gaussian-process kernel.
3. Model the transonic regime separately.
4. Use the geometry with pointwise or graph neural-network models.

## Results

| Model | Val. rel. MAE | Val. worst run | Public rel. MAE |
|---|---|---|---|
| POD + GP (baseline) | 6.2% | – | 5.8% |
| *to be completed* | | | |

## Repository structure (planned)

```
├── submission.py   # Solver(CRMSolver): single-file submission
├── notebooks/      # exploration and experiments
└── figures/        # error maps, model comparisons
```

## Author

Adrien Créténier, MSc Data Science, École Polytechnique
