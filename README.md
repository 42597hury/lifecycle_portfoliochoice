# Real Term Premia in Life-Cycle Portfolio Choice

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

## Repository layout

```
lifecycle/             core solver, simulation and model definitions (JAX)
configs/               canonical parameters and run configurations
data/                  raw inputs, VAR dataset builders, bootstrap output
figures/               figure scripts; figures/out/ holds the thesis figures and tables
scripts/, verify/      analysis, calibration and verification scripts
tests/                 pytest suite
paper/                 the thesis PDF
docs/                  design documents and the detailed code guide
```

- [SUBMISSION_README.md](SUBMISSION_README.md) maps every thesis figure and table to the
  script that produces it.
- [docs/CODE_GUIDE.md](docs/CODE_GUIDE.md) is the detailed technical guide to the solver.

## Getting started

```bash
pip install -r requirements.txt        # CPU
pip install -r requirements-gpu.txt    # CUDA / TPU
pytest                                 # quick smoke test (~2 min)
```

Full solves at the thesis grid resolution need GPUs; solver output bundles (~95 GB) are
not included but can be regenerated from `configs/`.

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
