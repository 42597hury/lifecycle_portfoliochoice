# Design documents

These documents specify the model as implemented in `lifecycle/` and record how each
component was validated. They were written alongside the code and are more detailed
than the thesis text; read the thesis first for the economics.

| Document | Covers |
|---|---|
| [DESIGN.md](DESIGN.md) | The household problem end to end: preferences, income, assets, the state–return separation of the VAR, the Bellman equation and the solution method. Start here. |
| [RETURNS.md](RETURNS.md) | Data construction (Shiller 1920–2011), real-yield construction, the λ-scaling of the term premium, the restricted VAR(1) estimator and the bond-return approximation. |
| [LABOUR.md](LABOUR.md) | Labour income process (age profile, mixture-normal persistent and transitory shocks), payroll and income taxes, Social Security benefits, and their validation. |
| [UTILITY.md](UTILITY.md) | CRRA utility, the annuity-equivalent bequest motive, the earnings-dependent mortality calibration (SSA life table, Chetty et al. 2016), and their validation. |
| [STATE_SPACE.md](STATE_SPACE.md) | Array shapes and indexing conventions of the discretised problem: ages, income nodes, financial-state grid, wealth grid, quadrature dimensions. |
| [CONVENTIONS.md](CONVENTIONS.md) | Timing, indexing, units and sign conventions that cut across modules. |
| [BOOTSTRAP_VAR_INFERENCE_RESULTS.md](BOOTSTRAP_VAR_INFERENCE_RESULTS.md) | The stationary block bootstrap of the VAR estimates (Table 2 intervals): design, results and known finite-sample artifacts. |
| [appendix_convergence.tex](appendix_convergence.tex) | Source of the grid-convergence appendix in the thesis. |
