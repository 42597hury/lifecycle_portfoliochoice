"""
Diagnostic: how tightly correlated are nominal and real yields, and is
the (nominal - real) wedge approximately constant?

If yes, we can deflate the long-sample (1920-2011) nominal yields by
subtracting the modern-sample mean wedge — a "constant breakeven
inflation expectation + constant inflation risk premium" approach.

Sources (January annual):
  Nominal 1y    DGS1            (FRED, 1962-)
  Nominal 10y   SVENY10         (FRB GSW feds200628, 1971-)
  Real 1y       REAINTRATREARAT1YE   (Cleveland Fed, 1982-)
  Real 10y      REAINTRATREARAT10Y   (Cleveland Fed, 1982-)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
THESIS = DATA / "Thesisdata"


def load_jan(fn: Path, label: str, has_skiprows: int = 0,
             date_col: str = "observation_date",
             value_col: str | None = None) -> pd.Series:
    """Load monthly/daily data, take FIRST January obs each year."""
    if has_skiprows:
        df = pd.read_csv(fn, skiprows=has_skiprows)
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


def main():
    # --- Load all four series ---
    nom_1y = load_jan(THESIS / "DGS1.csv",
                      "nom_1y_pp", has_skiprows=0)
    real_1y = load_jan(DATA / "REAINTRATREARAT1YE.csv",
                       "real_1y_pp", has_skiprows=0)
    real_10y = load_jan(DATA / "REAINTRATREARAT10Y.csv",
                        "real_10y_pp", has_skiprows=0)

    # SVENY10 from feds200628 (skip 9 metadata lines)
    feds = pd.read_csv(THESIS / "feds200628 (1).csv", skiprows=9)
    feds["Date"] = pd.to_datetime(feds["Date"])
    feds["SVENY10"] = pd.to_numeric(feds["SVENY10"], errors="coerce")
    feds = feds.dropna(subset=["SVENY10"])
    jan_feds = feds[feds["Date"].dt.month == 1].copy()
    jan_feds["year"] = jan_feds["Date"].dt.year
    nom_10y = jan_feds.groupby("year")["SVENY10"].first().rename("nom_10y_pp")

    # --- 1-year wedge ---
    df1 = pd.concat([nom_1y, real_1y], axis=1).dropna()
    df1["wedge_1y"] = df1["nom_1y_pp"] - df1["real_1y_pp"]
    print("=" * 78)
    print("1-YEAR NOMINAL vs REAL")
    print("=" * 78)
    print(f"Sample: {df1.index.min()}-{df1.index.max()}, T={len(df1)}")
    print(f"  E[nominal]   = {df1['nom_1y_pp'].mean():+.3f}pp     "
          f"std = {df1['nom_1y_pp'].std():.3f}pp")
    print(f"  E[real]      = {df1['real_1y_pp'].mean():+.3f}pp     "
          f"std = {df1['real_1y_pp'].std():.3f}pp")
    print(f"  E[wedge]     = {df1['wedge_1y'].mean():+.3f}pp     "
          f"std = {df1['wedge_1y'].std():.3f}pp")
    print(f"  min/max wedge = {df1['wedge_1y'].min():+.2f}pp / "
          f"{df1['wedge_1y'].max():+.2f}pp   "
          f"(range = {df1['wedge_1y'].max() - df1['wedge_1y'].min():.2f}pp)")
    print(f"  corr(nominal, real) = {df1['nom_1y_pp'].corr(df1['real_1y_pp']):+.4f}")
    print(f"  CV(wedge) = std/mean = {df1['wedge_1y'].std()/df1['wedge_1y'].mean():.3f}")

    rho1_w = float(df1["wedge_1y"].autocorr(lag=1))
    print(f"  AR(1) coef of wedge = {rho1_w:+.3f}  "
          f"(persistence of breakeven inflation)")
    print()

    # --- 10-year wedge ---
    df10 = pd.concat([nom_10y, real_10y], axis=1).dropna()
    df10["wedge_10y"] = df10["nom_10y_pp"] - df10["real_10y_pp"]
    print("=" * 78)
    print("10-YEAR NOMINAL vs REAL")
    print("=" * 78)
    print(f"Sample: {df10.index.min()}-{df10.index.max()}, T={len(df10)}")
    print(f"  E[nominal]   = {df10['nom_10y_pp'].mean():+.3f}pp    "
          f"std = {df10['nom_10y_pp'].std():.3f}pp")
    print(f"  E[real]      = {df10['real_10y_pp'].mean():+.3f}pp    "
          f"std = {df10['real_10y_pp'].std():.3f}pp")
    print(f"  E[wedge]     = {df10['wedge_10y'].mean():+.3f}pp    "
          f"std = {df10['wedge_10y'].std():.3f}pp")
    print(f"  min/max wedge = {df10['wedge_10y'].min():+.2f}pp / "
          f"{df10['wedge_10y'].max():+.2f}pp   "
          f"(range = {df10['wedge_10y'].max() - df10['wedge_10y'].min():.2f}pp)")
    print(f"  corr(nominal, real) = {df10['nom_10y_pp'].corr(df10['real_10y_pp']):+.4f}")
    print(f"  CV(wedge) = std/mean = {df10['wedge_10y'].std()/df10['wedge_10y'].mean():.3f}")
    rho10_w = float(df10["wedge_10y"].autocorr(lag=1))
    print(f"  AR(1) coef of wedge = {rho10_w:+.3f}  "
          f"(persistence of breakeven inflation)")
    print()

    # --- Cross-check: wedge dynamics vs realized inflation ---
    # Load CPI to compare wedge with realized inflation
    cpi = pd.read_csv(THESIS / "CPIAUCNS.csv")
    cpi.columns = ["date", "cpi"]
    cpi["date"] = pd.to_datetime(cpi["date"])
    cpi["cpi"] = pd.to_numeric(cpi["cpi"], errors="coerce")
    cpi = cpi[cpi["date"].dt.month == 1].copy()
    cpi["year"] = cpi["date"].dt.year
    cpi_jan = cpi.groupby("year")["cpi"].first()
    pi = (np.log(cpi_jan) - np.log(cpi_jan.shift(1))) * 100

    df_wedge_cmp = pd.concat([df1["wedge_1y"], df10["wedge_10y"], pi.rename("pi_pp")], axis=1).dropna()
    print("=" * 78)
    print("WEDGE vs REALIZED INFLATION (concurrent)")
    print("=" * 78)
    print(f"Sample: {df_wedge_cmp.index.min()}-{df_wedge_cmp.index.max()}, "
          f"T={len(df_wedge_cmp)}")
    print(f"  E[pi]                = {df_wedge_cmp['pi_pp'].mean():+.3f}pp     "
          f"std = {df_wedge_cmp['pi_pp'].std():.3f}pp")
    print(f"  corr(wedge_1y,  pi)  = {df_wedge_cmp['wedge_1y'].corr(df_wedge_cmp['pi_pp']):+.4f}")
    print(f"  corr(wedge_10y, pi)  = {df_wedge_cmp['wedge_10y'].corr(df_wedge_cmp['pi_pp']):+.4f}")
    print(f"  corr(wedge_1y, wedge_10y) = "
          f"{df_wedge_cmp['wedge_1y'].corr(df_wedge_cmp['wedge_10y']):+.4f}")
    print()

    # --- What it implies for "subtract a constant" approach ---
    print("=" * 78)
    print("CAN WE TREAT THE WEDGE AS CONSTANT?")
    print("=" * 78)
    sigma_n_1y = df1['nom_1y_pp'].std()
    sigma_w_1y = df1['wedge_1y'].std()
    sigma_n_10y = df10['nom_10y_pp'].std()
    sigma_w_10y = df10['wedge_10y'].std()
    print(f"  1-year:")
    print(f"    sd(nominal)  = {sigma_n_1y:.3f}pp")
    print(f"    sd(wedge)    = {sigma_w_1y:.3f}pp  "
          f"({sigma_w_1y/sigma_n_1y*100:.1f}% of nominal sd)")
    print(f"  10-year:")
    print(f"    sd(nominal)  = {sigma_n_10y:.3f}pp")
    print(f"    sd(wedge)    = {sigma_w_10y:.3f}pp  "
          f"({sigma_w_10y/sigma_n_10y*100:.1f}% of nominal sd)")
    print()
    print("  If the wedge sd is small relative to the nominal sd, treating it")
    print("  as constant is approximately correct: most variation in the nominal")
    print("  yield is variation in the real yield (not in expected inflation).")
    print()

    # Time series sample for inspection
    print("Sample of wedge over time (every ~5 years):")
    print(f"  {'year':>6s}  {'nom_1y':>7s}  {'real_1y':>8s}  {'wedge_1y':>9s}     "
          f"{'nom_10y':>8s}  {'real_10y':>9s}  {'wedge_10y':>10s}")
    full = pd.concat([df1[["nom_1y_pp", "real_1y_pp", "wedge_1y"]],
                      df10[["nom_10y_pp", "real_10y_pp", "wedge_10y"]]], axis=1)
    show_idx = full.index[::max(1, len(full)//10)]
    for yr in show_idx:
        row = full.loc[yr]
        print(f"  {yr:>6d}  "
              f"{row['nom_1y_pp']:>+7.3f}  "
              f"{row['real_1y_pp']:>+8.3f}  "
              f"{row['wedge_1y']:>+9.3f}  pp  "
              f"{row['nom_10y_pp']:>+7.3f}  "
              f"{row['real_10y_pp']:>+9.3f}  "
              f"{row['wedge_10y']:>+10.3f}  pp")
    print()

    # ---- Apply the constant-wedge approach to long-sample nominals -----
    # If we subtract the modern wedge mean from 1920-2011 nominal yields,
    # what do we get?
    print("=" * 78)
    print("WHAT IF WE APPLIED CONSTANT-WEDGE DEFLATION TO 1920-2011?")
    print("=" * 78)
    chap = pd.read_excel(THESIS / "chapt26 (2).xlsx",
                          sheet_name="Data", header=None, skiprows=8)
    chap.columns = ["year", "P", "D", "E", "R", "RLONG", "CPI"] + [
        f"col{i}" for i in range(7, chap.shape[1])
    ]
    chap = chap[["year", "R", "RLONG", "CPI"]].dropna(subset=["year"])
    chap["year"] = chap["year"].astype(int)
    chap = chap.set_index("year").apply(pd.to_numeric, errors="coerce")
    chap = chap.loc[1920:2011]
    chap["pi_pp"] = (np.log(chap["CPI"]) - np.log(chap["CPI"].shift(1))) * 100

    wedge_mean_1y = df1["wedge_1y"].mean()
    wedge_mean_10y = df10["wedge_10y"].mean()
    chap["y1_real_constw"] = chap["R"] - wedge_mean_1y
    chap["yn_real_constw"] = chap["RLONG"] - wedge_mean_10y

    print(f"Modern-sample mean wedges:")
    print(f"  1-year wedge mean  = {wedge_mean_1y:+.3f}pp")
    print(f"  10-year wedge mean = {wedge_mean_10y:+.3f}pp")
    print()
    print(f"Long-sample 1920-2011 deflated yields under constant-wedge:")
    print(f"  E[y1_real_constw]  = {chap['y1_real_constw'].mean():+.3f}pp  "
          f"(headline E[y_1_real] = +1.26pp)")
    print(f"  E[yn_real_constw]  = {chap['yn_real_constw'].mean():+.3f}pp  "
          f"(headline E[y_n_real] = +3.61pp)")
    print()
    print("  Sub-period sanity (compare to the actual realized inflation):")
    print(f"  {'period':<14s}  {'E[pi]':>10s}  {'wedge_1y':>10s}  "
          f"{'wedge_10y':>11s}")
    for lo, hi, label in [(1920, 1950, "1920-1950"),
                          (1950, 1980, "1950-1980"),
                          (1980, 2011, "1980-2011")]:
        sub = chap.loc[lo:hi]
        e_pi = sub["pi_pp"].mean()
        # Implied wedge under constant assumption: should be similar to E[pi]
        print(f"  {label:<14s}  {e_pi:>+9.3f}pp  {wedge_mean_1y:>+9.3f}pp  "
              f"{wedge_mean_10y:>+10.3f}pp")
    print()
    print("  ^ if E[pi] in a sub-period differs MATERIALLY from the modern-")
    print("    wedge mean (~2pp), the constant-wedge deflation will be biased")
    print("    in that period.")


if __name__ == "__main__":
    main()
