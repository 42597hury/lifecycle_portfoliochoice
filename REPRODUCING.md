# Reproducing the thesis results

This page maps every figure and table in the thesis to the code that produces it,
and explains what can be regenerated on a laptop versus what needs a GPU.

## Layout

```
lifecycle/        core package: model, VAR estimation, discretisation, JAX solver,
                  infinite-horizon solver, simulator, bootstrap inference
configs/          canonical calibration (_canonical.py)
data/             raw inputs (Thesisdata/), VAR dataset builders, built CSVs, bootstrap output
runs/             GPU scripts that produce the solver bundles behind the thesis figures
figures/          figure scripts (figures/scripts/), table scripts (figures/tables/),
                  shared style; figures/out/ holds the PDFs and .tex that appear in the thesis
analysis/         scripts that compute numbers reported in the text and appendix
verify/           verification tools: Euler-equation residuals, no-arbitrage checks,
                  bundle analysis, small smoke solves
tests/            pytest suite
docs/             design documents (model, income process, utility, returns, state space)
paper/            the thesis PDF
```

## Set-up

```bash
pip install -r requirements.txt        # CPU
pip install -r requirements-gpu.txt    # CUDA (installs jax[cuda12] instead of plain jax)
pytest                                 # ~15-30 min on a laptop: the tests solve tiny grids
```

Figures use LaTeX-rendered text (`text.usetex`), so a TeX installation must be on
the `PATH`. Set `LIFECYCLE_TEX_BIN=/path/to/tex/bin` if it is installed elsewhere.

## Three stages

1. **Data → VAR datasets** (seconds, laptop).
   `data/build_var_dataset_real_eh_lambda.py` builds the λ-specific VAR inputs in
   `data/real_eh_lambda_scaling/` from the Shiller and Chapter-26 Excel files in
   `data/Thesisdata/`. `lifecycle/bootstrap/run_bootstrap.py` produces the block-
   bootstrap draws in `data/bootstrap*/`. Both outputs are committed.

2. **VAR datasets → policy bundles** (hours, GPU).
   The scripts in `runs/` solve the life-cycle model on the production grid
   (state grid 12×12×12, 20 persistent-income nodes, 100 wealth points) and write
   a bundle to `saved_runs/<name>/`. Bundles are not committed (~95 GB in total).

   | Bundle(s) | Script |
   |---|---|
   | `lifecycle_real_eh_lambda_{0p0,0p5,1p0}` (γ=5) and `_gamma3`, `_gamma10` | `runs/lifecycle_full.py --lam L [--gamma G]` |
   | `lifecycle_iid_real_eh_lambda_*` (no-predictability counterfactual) | `runs/iid_counterfactual.py` (runs on a laptop CPU in a few hours) |
   | `lifecycle_system{1,2}_real_eh_lambda_*` (restricted predictors) | `runs/ablation_sweep.py --system {1,2}` |
   | `convergence_lifecycle_real_eh_lambda_0p0_gamma3_g{7..11}_*` | `runs/convergence_sweep.py` |
   | `inf_horizon/ih_real_eh_lambda_*` | `runs/ih_sweep.py` |

   The thesis figures read the production bundles from the paths listed at the
   top of each figure script (`saved_runs/thesis_bundles/...`).

3. **Policy bundles → figures and tables** (minutes, laptop).
   Run from the repository root. `make_pyramid.py` must run first: it writes the
   10,000-household simulation cache that the other life-cycle figures reuse.

## Figures

| Thesis | Output in `figures/out/` | Script |
|---|---|---|
| Figure 1 (wealth, income, portfolio shares; γ=5, λ=0) | `lab_lc_pyramid.pdf` | `figures/scripts/make_pyramid.py` |
| Figure 2 (portfolio shares by γ) | `lab_lc_gamma_compare.pdf` | `figures/scripts/make_gamma_compare.py` |
| Figure 3 (portfolio shares by λ) | `lab_lc_gamma5.pdf` | `figures/scripts/make_lifecycle.py` |
| Figure 4 (state dependence) | `fig_state_dep.pdf` | `figures/scripts/make_state_dep.py` |
| Figure 5 (nested predictability systems) | `lab_ablation_systems.pdf` | `figures/scripts/make_ablation.py` |
| Appendix Figures 1–2 (grid convergence) | `fig_convergence_policy.pdf`, `fig_convergence_step.pdf` | `figures/scripts/make_convergence.py` |

## Tables

| Thesis | Output in `figures/out/` | Script |
|---|---|---|
| Table 1 (sample statistics) | `tab_sample_moments.tex` | `figures/tables/sample_moments.py` (input: `analysis/sample_moments_by_lambda.py`; checked by `analysis/check_moments_math.py`) |
| Table 2 (VAR estimates, full system) | `tab_var_estimates.tex` | `figures/tables/var_estimates.py` (input: `analysis/var_coefficients_with_intervals.py`) |
| Table 3 (IID vs hedging demand) | `tab_iid_hedging.tex` | `figures/tables/iid_hedging_decomposition.py` |
| Table 4 (sources of the λ-driven bond increase) | computed by hand | differences of the age-45 bond shares from the IID rows of Table 3, the cape-only bundles (`lifecycle_cape_only_real_eh_lambda_*`) and the full bundles; no dedicated script |
| Table 5 (life-cycle vs infinite horizon) | `tab_lc_vs_ih.tex` | `figures/tables/lc_vs_ih.py` (independent check: `analysis/check_lc_vs_ih.py`) |
| Tables B.4–B.5 (restricted-predictor VAR estimates) | `tab_var_estimates_system{1,2}.tex` | `analysis/ablation_var_tables.py` (input: `analysis/bootstrap_ablation_systems.py`) |
| Appendix Tables 1–2 (convergence diagnostics) | printed to stdout; typeset in `docs/appendix_convergence.tex` | `analysis/convergence_tables.py` |
| Table A.1 (calibration) | `tab_calibration.tex` | hand-curated from `configs/_canonical.py` |

## Verification tools

`verify/` contains the checks used while developing the solver: Euler-equation
residuals along simulated paths (`ee_residuals.py`, `ee_simpath.py`), a
no-arbitrage check on the discretised return system (`arbitrage.py`), solver/
simulator parity under the CCV return approximation (`ccv_solver_sim_parity.py`),
an iid Merton sanity check (`iid_merton_sanity.py`), a bundle report generator
(`analyze_lifecycle_bundle.py`), and small CPU smoke solves (`smoke.py`,
`smoke_small.py`, `canonical_small.py`).
