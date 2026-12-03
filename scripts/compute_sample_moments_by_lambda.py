"""Sample moments of the final lifecycle VAR variables, by lambda.

Reads the per-lambda CSVs at data/real_eh_lambda_scaling/ and computes, for
each variable and each lambda:

  - sample mean
  - sample standard deviation (unbiased, ddof=1)
  - first-order autocorrelation rho_1 = Corr(x_t, x_{t-1})
  - Jensen-adjusted Sharpe ratio (xr and xb only): (mean + 0.5 * var) / sd

All series are already in log units by construction (cape = -log(CAPE);
y_1, spr, xr, xb are log yields / log excess returns), so no additional
log transformation is applied.

Outputs:
  - stdout: human-readable table
  - data/sample_moments_by_lambda.csv: long-format table for downstream
    table design (one row per (lambda, variable, moment) cell).

Run:
  python scripts/compute_sample_moments_by_lambda.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
LAMBDA_DIR = REPO / "data" / "real_eh_lambda_scaling"
OUT_CSV = REPO / "data" / "sample_moments_by_lambda.csv"

LAMBDAS = [
    (0.00, "0p00"),
    (0.25, "0p25"),
    (0.50, "0p50"),
    (0.75, "0p75"),
    (1.00, "1p00"),
]
STATE_VARS = ("cape", "spr", "y_1")
RETURN_VARS = ("xr", "xb")
ALL_VARS = STATE_VARS + RETURN_VARS


def first_order_autocorr(series: pd.Series) -> float:
    """Corr(x_t, x_{t-1}) over the overlapping sample."""
    x = series.dropna().to_numpy(dtype=float)
    if len(x) < 3:
        return float("nan")
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def jensen_sharpe(series: pd.Series) -> float:
    """Sharpe of an excess log return with Jensen-Ito mean adjustment."""
    x = series.dropna().to_numpy(dtype=float)
    if len(x) < 2:
        return float("nan")
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    if sd <= 0:
        return float("nan")
    return (mean + 0.5 * sd * sd) / sd


def moments_for_dataset(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Compute mean, sd, rho1, (and Sharpe for returns) for each variable."""
    out: dict[str, dict[str, float]] = {}
    for var in ALL_VARS:
        s = df[var].dropna()
        row = {
            "mean": float(s.mean()),
            "sd": float(s.std(ddof=1)),
            "rho1": first_order_autocorr(s),
            "T": int(len(s)),
        }
        if var in RETURN_VARS:
            row["sharpe_jensen"] = jensen_sharpe(s)
        out[var] = row
    return out


def main() -> None:
    long_rows: list[dict] = []
    for lam, tag in LAMBDAS:
        path = LAMBDA_DIR / f"var_dataset_lambda_{tag}.csv"
        df = pd.read_csv(path).set_index("year")
        m = moments_for_dataset(df)
        for var, row in m.items():
            for stat, val in row.items():
                long_rows.append({
                    "lambda": lam,
                    "variable": var,
                    "kind": "state" if var in STATE_VARS else "return",
                    "statistic": stat,
                    "value": val,
                })

    out_df = pd.DataFrame(long_rows)
    LAMBDA_DIR.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_CSV, index=False)

    print("=" * 78)
    print(f"Sample moments of the final lifecycle VAR, 1920-2011, T = {int(out_df.loc[out_df.statistic == 'T', 'value'].iloc[0])}")
    print("All series are in log units by construction.")
    print("=" * 78)

    for lam, _ in LAMBDAS:
        sub = out_df[out_df["lambda"] == lam]
        print(f"\nlambda = {lam:.2f}")
        print(f"  {'variable':6s}  {'mean':>10s}  {'sd':>10s}  {'rho_1':>8s}  {'Sharpe':>8s}")
        for var in ALL_VARS:
            mean = float(sub[(sub.variable == var) & (sub.statistic == "mean")].value.iloc[0])
            sd = float(sub[(sub.variable == var) & (sub.statistic == "sd")].value.iloc[0])
            rho = float(sub[(sub.variable == var) & (sub.statistic == "rho1")].value.iloc[0])
            sharpe_row = sub[(sub.variable == var) & (sub.statistic == "sharpe_jensen")]
            sharpe_str = f"{float(sharpe_row.value.iloc[0]):+8.4f}" if len(sharpe_row) else "      --"
            print(f"  {var:6s}  {mean:+10.5f}  {sd:10.5f}  {rho:+8.4f}  {sharpe_str}")

    print(f"\nLong-format CSV written to: {OUT_CSV}")


if __name__ == "__main__":
    main()
