# Data

Raw inputs, the scripts that turn them into VAR datasets, and the built outputs that
the solver and the tables read. Everything here is reproducible from `Thesisdata/`.

| Path | Contents |
|---|---|
| `Thesisdata/` | Raw inputs: Shiller's annual *Market Volatility* data (`chapt26.xlsx`) and monthly CAPE/CPI file (`ie_data.xls`). |
| `build_var_dataset_ar1_10y.py` | Builds the annual 1920–2011 panel: nominal yields, AR(1) inflation expectations, real short rate, Fisher-adjusted and expectations-hypothesis 10-year yields. |
| `build_var_dataset_real_eh_lambda.py` | Applies the term-premium scaling λ and writes one VAR dataset per λ. |
| `real_eh_lambda_scaling/var_dataset_lambda_*.csv` | VAR inputs (cape, spr, y_1, xr, xb) for λ ∈ {0, 0.25, 0.5, 0.75, 1}. The thesis uses 0, 0.5 and 1. |
| `var_dataset.csv` | The λ = 1 dataset (canonical). `var_dataset_ar1_10y.csv` is the full panel before λ-scaling. |
| `sample_moments_by_lambda.csv` | Sample statistics behind Table 1 (`analysis/sample_moments_by_lambda.py`). |
| `bootstrap_conditional/` | Headline block bootstrap (B = 1000, mean block length 8, conditional AR(1) inflation): draws, coefficient intervals, stability diagnostics. Source of the Table 2 intervals. |
| `bootstrap/` | Same design with the inflation AR(1) re-estimated in every draw (robustness). |
| `bootstrap_ell4/`, `bootstrap_ell16/` | Block-length robustness (mean block length 4 and 16, B = 500). |
| `bootstrap_conditional_system{1,2}/` | Bootstrap for the restricted-predictor systems behind the appendix Tables B.4–B.5. |
| `scf_net_worth_by_age*.{csv,md}` | Survey of Consumer Finances net worth by age (2022), used for the wealth-grid design. |
| `var_specification.md` | Notes on the VAR specification. |
