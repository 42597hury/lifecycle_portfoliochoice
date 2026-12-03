"""
Fit modern-sample wedge regressions and project to the long sample.

Models:
  M1: wedge_n,t = a + b * pi_t
  M2: wedge_n,t = a + b * MA_3(pi_{t-1..t-3})
  M3: wedge_n,t = a + b * MA_7(pi_{t-1..t-7})       [Eichengreen window]
  M4: wedge_n,t = a + b1 * pi_t + b2 * MA_3 + b3 * pi_{t-7yr-MA}

Diagnostic: which model best explains modern-sample wedge variation,
and what does the projected wedge look like over 1920-2011?
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
THESIS = DATA / "Thesisdata"


def load_jan_first(fn, label, skiprows=0, value_col=None):
    if skiprows:
        df = pd.read_csv(fn, skiprows=skiprows)
        df = df.rename(columns={df.columns[0]: "date"})
        if value_col is None:
            value_col = "SVENY10"
    else:
        df = pd.read_csv(fn)
        df.columns = ["date", "value"]
        value_col = "value"
    df["date"] = pd.to_datetime(df["date"])
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=[value_col])
    jan = df[df["date"].dt.month == 1].copy()
    jan["year"] = jan["date"].dt.year
    return jan.groupby("year")[value_col].first().rename(label)


def cpiann_jan():
    cpi = pd.read_csv(THESIS / "CPIAUCNS.csv")
    cpi.columns = ["date", "cpi"]
    cpi["date"] = pd.to_datetime(cpi["date"])
    cpi["cpi"] = pd.to_numeric(cpi["cpi"], errors="coerce")
    cpi = cpi[cpi["date"].dt.month == 1].copy()
    cpi["year"] = cpi["date"].dt.year
    cpi_jan = cpi.groupby("year")["cpi"].first()
    pi = (np.log(cpi_jan) - np.log(cpi_jan.shift(1))) * 100
    return pi.rename("pi_pp")


def fit_ols(y, X, label):
    """OLS y = X*b. X already includes constant column. Returns (b, R2)."""
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ b
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    R2 = 1 - ss_res / ss_tot
    return b, R2


def build_predictors(pi_long, target_index):
    """Construct predictor matrices on a year-indexed panel.
    pi_long: full pi_pp series (long sample includes pre-1982).
    target_index: years where we want predictors.
    """
    pi_long = pi_long.sort_index()
    p = pd.DataFrame(index=pi_long.index)
    p["pi"] = pi_long
    # 3yr backward MA of lagged pi (t-1..t-3)
    p["MA3"] = pi_long.shift(1).rolling(3).mean()
    # 7yr backward MA of lagged pi (t-1..t-7)
    p["MA7"] = pi_long.shift(1).rolling(7).mean()
    return p.loc[target_index].dropna()


def main():
    # --- Load all needed series ---
    pi = cpiann_jan()                      # 1913-2026
    nom_1y = load_jan_first(THESIS / "DGS1.csv", "nom_1y")
    real_1y = load_jan_first(DATA / "REAINTRATREARAT1YE.csv", "real_1y")
    real_10y = load_jan_first(DATA / "REAINTRATREARAT10Y.csv", "real_10y")
    feds = pd.read_csv(THESIS / "feds200628 (1).csv", skiprows=9)
    feds["Date"] = pd.to_datetime(feds["Date"])
    feds["SVENY10"] = pd.to_numeric(feds["SVENY10"], errors="coerce")
    feds = feds.dropna(subset=["SVENY10"])
    jan_feds = feds[feds["Date"].dt.month == 1].copy()
    jan_feds["year"] = jan_feds["Date"].dt.year
    nom_10y = jan_feds.groupby("year")["SVENY10"].first().rename("nom_10y")

    df = pd.concat([nom_1y, real_1y, nom_10y, real_10y, pi], axis=1).dropna()
    df["wedge_1y"] = df["nom_1y"] - df["real_1y"]
    df["wedge_10y"] = df["nom_10y"] - df["real_10y"]
    print(f"Modern-sample regression panel: {df.index.min()}-{df.index.max()}, T={len(df)}")
    print()

    # Need MA predictors over the long pi sample (which starts 1913)
    pi_full = pi.dropna()
    preds_modern = build_predictors(pi_full, df.index)

    # --- Fit each model ---
    print("=" * 88)
    print("MODERN-SAMPLE FITS:  wedge_n,t = ... ")
    print("=" * 88)
    print(f"  {'model':<32s}  {'R^2 (1y)':>10s}  {'R^2 (10y)':>10s}  "
          f"{'a (10y, pp)':>13s}  {'beta (10y)':>11s}")
    models = {}
    for label, cols in [
        ("M1: a + b*pi_t",                ["pi"]),
        ("M2: a + b*MA3(pi_lag1..lag3)",  ["MA3"]),
        ("M3: a + b*MA7(pi_lag1..lag7)",  ["MA7"]),
        ("M4: a + b1*pi + b2*MA3 + b3*MA7", ["pi", "MA3", "MA7"]),
    ]:
        joined = pd.concat([df[["wedge_1y", "wedge_10y"]], preds_modern[cols]],
                            axis=1).dropna()
        if len(joined) < 5: continue
        Xcols = ["const"] + cols
        joined["const"] = 1.0
        X = joined[Xcols].to_numpy()
        b1, R2_1 = fit_ols(joined["wedge_1y"].to_numpy(), X, label + " 1y")
        b10, R2_10 = fit_ols(joined["wedge_10y"].to_numpy(), X, label + " 10y")
        models[label] = (cols, b1, R2_1, b10, R2_10)
        beta_str = " + ".join(f"{coef:+.3f}" for coef in b10[1:])
        print(f"  {label:<32s}  {R2_1:>10.4f}  {R2_10:>10.4f}  "
              f"{b10[0]:>+12.3f}   {beta_str:>11s}")
    print()

    # --- Apply best model to long sample ---
    print("=" * 88)
    print("PROJECT TO LONG SAMPLE 1920-2011")
    print("=" * 88)

    # Compare M3 (MA7 — Eichengreen-style) and M4 (kitchen sink)
    pi_long = pi_full.copy()
    preds_long = build_predictors(pi_long, range(1920, 2012))

    # Headline yields for comparison
    chap = pd.read_excel(THESIS / "chapt26 (2).xlsx",
                         sheet_name="Data", header=None, skiprows=8)
    chap.columns = ["year", "P", "D", "E", "R", "RLONG", "CPI"] + [
        f"col{i}" for i in range(7, chap.shape[1])
    ]
    chap = chap[["year", "R", "RLONG"]].dropna(subset=["year"])
    chap["year"] = chap["year"].astype(int)
    chap = chap.set_index("year").apply(pd.to_numeric, errors="coerce")
    aaa = pd.read_csv(THESIS / "AAA.csv")
    aaa["observation_date"] = pd.to_datetime(aaa["observation_date"])
    aaa["AAA"] = pd.to_numeric(aaa["AAA"], errors="coerce")
    aaa = aaa[aaa["observation_date"].dt.month == 1].copy()
    aaa["year"] = aaa["observation_date"].dt.year
    aaa_jan = aaa.groupby("year")["AAA"].first().rename("AAA")

    long_df = pd.concat([chap[["R", "RLONG"]], aaa_jan, preds_long], axis=1).loc[1920:2011].copy()

    for label in ["M1: a + b*pi_t", "M3: a + b*MA7(pi_lag1..lag7)",
                  "M4: a + b1*pi + b2*MA3 + b3*MA7"]:
        if label not in models: continue
        cols, b1, R2_1, b10, R2_10 = models[label]
        # Project wedges
        wedge_1y_proj = b1[0] + sum(b1[1+i] * long_df[c] for i, c in enumerate(cols))
        wedge_10y_proj = b10[0] + sum(b10[1+i] * long_df[c] for i, c in enumerate(cols))
        long_df[f"y1_real_{label[:2]}"] = long_df["R"] - wedge_1y_proj
        long_df[f"yn_real_{label[:2]}_AAA"] = long_df["AAA"] - wedge_10y_proj
        print(f"\n{label}:")
        print(f"  R^2 in modern: 1y={R2_1:.4f}, 10y={R2_10:.4f}")
        print(f"  Coeffs (1y):   a={b1[0]:+.3f},  betas={list(np.round(b1[1:], 3))}")
        print(f"  Coeffs (10y):  a={b10[0]:+.3f}, betas={list(np.round(b10[1:], 3))}")
        proj_1y_mean = wedge_1y_proj.mean()
        proj_10y_mean = wedge_10y_proj.mean()
        proj_1y_std = wedge_1y_proj.std()
        proj_10y_std = wedge_10y_proj.std()
        print(f"  Projected 1920-2011 wedge_1y:   mean={proj_1y_mean:+.3f}pp,  std={proj_1y_std:.3f}pp")
        print(f"  Projected 1920-2011 wedge_10y:  mean={proj_10y_mean:+.3f}pp,  std={proj_10y_std:.3f}pp")
        print(f"  E[y1_real]                    = {long_df[f'y1_real_{label[:2]}'].mean():+.3f}pp  "
              f"(headline +1.26pp)")
        print(f"  E[yn_real (AAA)]              = {long_df[f'yn_real_{label[:2]}_AAA'].mean():+.3f}pp  "
              f"(headline +3.61pp)")

    print()
    print("=" * 88)
    print("SUB-PERIOD WEDGE (M3, MA7 — Eichengreen-window):")
    print("=" * 88)
    if "M3: a + b*MA7(pi_lag1..lag7)" in models:
        _, b1, _, b10, _ = models["M3: a + b*MA7(pi_lag1..lag7)"]
        for lo, hi, label in [(1920, 1950, "1920-1950 (deflation era)"),
                              (1950, 1980, "1950-1980 (post-WWII)"),
                              (1980, 2011, "1980-2011 (modern overlap)")]:
            sub = long_df.loc[lo:hi]
            wedge_10y_sub = b10[0] + b10[1] * sub["MA7"]
            print(f"  {label:<32s}  E[MA7(pi)]={sub['MA7'].mean():+5.2f}pp,  "
                  f"E[wedge_10y_proj]={wedge_10y_sub.mean():+5.2f}pp,  "
                  f"std={wedge_10y_sub.std():.2f}pp")
    print()


if __name__ == "__main__":
    main()
