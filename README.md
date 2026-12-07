# Real Term Premia in Life-Cycle Portfolio Choice

[![CI](https://github.com/42597hury/lifecycle_portfoliochoice/actions/workflows/ci.yml/badge.svg?branch=thesis)](https://github.com/42597hury/lifecycle_portfoliochoice/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![JAX](https://img.shields.io/badge/solver-JAX-orange)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Hugo Ryberg** · MSc thesis in Economics, Stockholm School of Economics (Spring 2026)
Supervisor: Zoltan Racz

📄 **[Read the thesis (PDF)](paper/Ryberg_2026_Real_Term_Premia_in_Life-Cycle_Portfolio_Choice.pdf)**

---

## Summary

How much should a household's life-cycle portfolio depend on what we assume about the
*real term premium*? I construct 10-year real yields that scale the term premium from a
zero-premium expectations-hypothesis lower bound (λ = 0) to a Fisher-adjusted upper
bound (λ = 1), estimate an annual VAR(1) for equity and long real bond returns on a
1920–2011 U.S. sample for each case, and embed these return dynamics in a life-cycle
model with risky labor income, Social Security, mortality risk and a bequest motive.

**Main findings**

- Moving from the expectations-hypothesis baseline to the Fisher-adjusted yield raises
  optimal long-bond demand at age 45 from **8% to 75%**.
- The extra bond demand is financed by **shorting real bills**, not by selling equities.
- Most of the increase (about 42 of 66 percentage points) comes from **intertemporal
  hedging** against shifts in future bond risk premia, not from the higher average bond
  premium.
- Life-cycle forces shape the level of this exposure: mid-life and late-retirement
  households hold **more long real bonds than an infinite-horizon investor**.

![Life-cycle portfolio shares for three term-premium intensities](figures/out/lab_lc_gamma5.png)

*Optimal portfolio shares by age (γ = 5) for λ ∈ {0, 0.5, 1}: stocks (blue), 10-year
real bonds (red) and short real bills (green). Faint lines are λ = 0, vivid lines λ = 1.*

## Method

- **Returns:** restricted VAR(1) in the spirit of Campbell, Chan & Viceira (2003), with
  the CAPE-based earnings yield, real term spread and one-year real yield as state
  variables; inference by a paired stationary block bootstrap (B = 1000).
- **Household:** CRRA preferences, mixture-normal labor income, progressive taxes,
  Social Security, earnings-dependent mortality and an annuity-equivalent bequest motive,
  following Catherine et al. (2024). Ages 22–99, retirement at 67.
- **Solution:** endogenous grid method with a 2D Newton step for the portfolio choice,
  written in **JAX** (`vmap` + `jit`) and sharded across four NVIDIA H100 GPUs. Grid
  convergence diagnostics are in the thesis appendix.

## Engineering notes

- **Solver.** Backward induction over 78 ages on a grid of 12×12×12 financial states ×
  20 persistent-income nodes × 100 wealth points (~270 million Newton cells per solve).
  Each cell's two portfolio first-order conditions are solved by a Newton iteration with
  backtracking line search inside `jax.lax.while_loop`; cells are independent, so the
  age step is `vmap`-ed over the state grid and `pmap`-ed across devices, with chunking
  to bound GPU memory.
- **Numerics.** Gauss–Hermite quadrature on Cholesky-orthogonalised VAR innovations,
  mixture-normal quadrature for the income shocks, fp32 gathers with fp64 arithmetic in
  the first-order conditions, and a grid-convergence study (appendix) showing the policy
  has entered its asymptotic regime.
- **Robustness.** Per-age checkpointing with a configuration hash, interrupt-safe partial
  bundles, atomic writes, and a regression suite (`tests/`) that pins the zero-mean income
  constraints, the solver and simulator return formulas, checkpoint resume on interrupt
  and Newton failure accounting. `verify/` adds Euler-equation residuals, a no-arbitrage
  check on the discretised return system and solver/simulator parity.
- **Reproducibility.** Every figure and table in the thesis maps to a script
  ([REPRODUCING.md](REPRODUCING.md)); figure scripts read saved policy bundles and never
  re-solve, so they run on a laptop in minutes.

## Repository layout

```
lifecycle/             core package: model, VAR, discretisation, JAX solver, simulator
configs/               canonical calibration
runs/                  GPU scripts that produce the solver bundles behind the figures
figures/               figure and table scripts; figures/out/ holds the thesis figures
analysis/              scripts behind numbers reported in the text and appendix
verify/                Euler-equation, no-arbitrage and bundle verification tools
data/                  raw inputs, VAR dataset builders, bootstrap output
tests/                 pytest suite
docs/                  design documents (model, income, utility, returns, state space)
paper/                 the thesis PDF
```

[REPRODUCING.md](REPRODUCING.md) maps every thesis figure and table to the script that
produces it and explains what runs on a laptop versus a GPU.

## Getting started

```bash
pip install -r requirements.txt        # CPU
pip install -r requirements-gpu.txt    # CUDA
pytest                                 # tests solve tiny grids; 15-30 min on a laptop
```

Full solves at the thesis grid resolution take hours on multiple GPUs (see `runs/`);
the resulting bundles (~95 GB) are not included.

## License

MIT — see [LICENSE](LICENSE).

## Citation

```bibtex
@mastersthesis{ryberg2026termpremia,
  author = {Ryberg, Hugo},
  title  = {Real Term Premia in Life-Cycle Portfolio Choice},
  school = {Stockholm School of Economics},
  year   = {2026},
  type   = {MSc thesis in Economics}
}
```
