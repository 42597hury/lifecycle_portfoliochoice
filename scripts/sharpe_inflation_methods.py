"""
Sharpe(stock) and Sharpe(bond) under every inflation-expectation method,
including method-consistent (maturity-matched) variants and the papers'
literal-uniform variants.

Stock Sharpe is invariant to inflation-method choice (xr is constructed
nominal-over-nominal so inflation cancels by CCV §2.1.5). Bond Sharpe is
the only thing that moves.

We pair each method with:
  matched_bond   bond uses a smooth cumulative-n forecast (default: AR(1)
                 cumulative-static, except hamilton which uses rolling-AR(1)
                 cumulative for method-consistency)
  literal_bond   bond uses the SAME 1-period expectation as the bill (papers'
                 literal usage: gives sigma(xb) > 30pp because CLM duration
                 amplifies the inflation-forecast residual into bond returns).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "data"))

from inflation_expectations import (
    homer_sylla, hamilton, eichengreen,
    cumulative_ar1_static, cumulative_ar1_rolling,
)

DATA = REPO / "data"
N_BOND = 20
SAMPLE_START = 1919
SAMPLE_END = 2011


def load_raw():
    chap = pd.read_excel(DATA / "Thesisdata" / "chapt26 (2).xlsx",
                         sheet_name="Data", header=None, skiprows=8)
    chap.columns = ["year", "P", "D", "E", "R", "RLONG", "CPI"] + [
        f"col{i}" for i in range(7, chap.shape[1])
    ]
    df = chap[["year", "P", "D", "R", "CPI"]].dropna(subset=["year"])
    df["year"] = df["year"].astype(int)
    for c in ("P", "D", "R", "CPI"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.set_index("year")

    aaa = pd.read_csv(DATA / "Thesisdata" / "AAA.csv")
    aaa["observation_date"] = pd.to_datetime(aaa["observation_date"])
    aaa["AAA"] = pd.to_numeric(aaa["AAA"], errors="coerce")
    aaa["year"] = aaa["observation_date"].dt.year
    aaa["month"] = aaa["observation_date"].dt.month
    aaa_jan = aaa[aaa["month"] == 1].set_index("year")["AAA"]

    df["AAA"] = aaa_jan.reindex(df.index)
    df["pi"] = np.log(df["CPI"] / df["CPI"].shift(1))
    df["y_1_nom"] = np.log1p(df["R"] / 100.0)
    df["y_n_nom"] = np.log1p(df["AAA"] / 100.0)
    return df


def clm_bond_return_real(y_n_real_pct: pd.Series, n: int = N_BOND):
    g = 1.0 + y_n_real_pct / 100.0
    D_n = (1.0 - g**(-n)) / (1.0 - g**(-1))
    y_n = np.log1p(y_n_real_pct / 100.0)
    r_n_next = D_n * y_n - (D_n - 1.0) * y_n.shift(-1)
    return r_n_next.shift(1)


def construct_xb(df, E_pi_1, E_pi_n):
    """xb under given bill expectation E_pi_1 and bond expectation E_pi_n."""
    df = df.copy()
    df["E_pi_1"] = E_pi_1.reindex(df.index)
    df["E_pi_n"] = E_pi_n.reindex(df.index)
    df["y_1_real"] = df["y_1_nom"] - df["E_pi_1"]
    df["y_n_real"] = df["y_n_nom"] - df["E_pi_n"]
    Y_n_real_pct = (np.exp(df["y_n_real"]) - 1.0) * 100.0
    r_n_real = clm_bond_return_real(Y_n_real_pct, n=N_BOND)
    return r_n_real - df["y_1_real"].shift(1)


def stats(s):
    s = s.dropna()
    mean = s.mean(); var = s.var(ddof=1); std = s.std(ddof=1)
    jensen = mean + 0.5 * var
    sharpe = jensen / std
    return mean, std, jensen, sharpe


def main():
    df = load_raw()
    pi = df["pi"].dropna()

    # Build xr once (invariant to inflation method)
    R_stk = (df["P"] + df["D"]) / df["P"].shift(1)
    df["xr"] = np.log(R_stk) - df["y_1_nom"].shift(1)

    # Pre-compute the inflation-expectation series we'll need
    E_hs = homer_sylla(pi)
    E_hh = hamilton(pi, window=30)
    E_eich = eichengreen(pi)
    E_ar1_1 = cumulative_ar1_static(pi, n=1)              # AR(1) static one-step
    E_ar1_n_static = cumulative_ar1_static(pi, n=N_BOND)  # AR(1) static cum-20
    E_ar1_n_rolling = cumulative_ar1_rolling(pi, n=N_BOND, window=30)

    # Variants. (label, E_pi_1 series, E_pi_n series)
    variants = [
        # --- Maturity-matched (bond uses smooth cumulative) ---
        ("Nominal (no Fisher)",        None,    None),                       # baseline
        ("AR(1) static MM",            E_ar1_1, E_ar1_n_static),             # fisher_ar1
        ("Homer-Sylla MM",             E_hs,    E_ar1_n_static),             # = HEADLINE
        ("Hamilton rolling MM",        E_hh,    E_ar1_n_rolling),            # method-consistent rolling
        ("Eichengreen MM",             E_eich,  E_ar1_n_static),             #
        # --- Literal: same E[pi] applied to both maturities (papers' usage) ---
        ("AR(1) static LITERAL",       E_ar1_1, E_ar1_1),                    # AR(1) one-step uniformly
        ("Homer-Sylla LITERAL",        E_hs,    E_hs),                       # papers' literal
        ("Hamilton rolling LITERAL",   E_hh,    E_hh),
        ("Eichengreen LITERAL",        E_eich,  E_eich),
    ]

    # Compute Sharpes
    print()
    print("=" * 92)
    print(f"  STOCK and BOND Sharpe ratios under different inflation-expectation methods")
    print(f"  Sample: {SAMPLE_START+1}-{SAMPLE_END} (T={SAMPLE_END-SAMPLE_START}). Stock Sharpe is invariant by §2.1.5.")
    print("=" * 92)
    print()
    print(f"  {'method':<32s}  {'E[xr]+J':>9}  {'sd(xr)':>7}  {'Sh(xr)':>7}  "
          f"{'E[xb]+J':>9}  {'sd(xb)':>9}  {'Sh(xb)':>8}")
    print("  " + "-" * 90)

    # Stock Sharpe — same across all variants
    xr = df.loc[SAMPLE_START+1:SAMPLE_END, "xr"]
    m_xr, s_xr, j_xr, sh_xr = stats(xr)

    for label, E_pi_1, E_pi_n in variants:
        if label == "Nominal (no Fisher)":
            # Use the old nominal CSV's xb directly (no real-yield construction)
            try:
                old = pd.read_csv(DATA / "var_dataset_nominal.csv").set_index("year")
                xb = old.loc[SAMPLE_START+1:SAMPLE_END, "xb"]
            except Exception:
                continue
        else:
            xb = construct_xb(df, E_pi_1, E_pi_n).loc[SAMPLE_START+1:SAMPLE_END]

        m_xb, s_xb, j_xb, sh_xb = stats(xb)
        print(f"  {label:<32s}  {j_xr*100:>+8.3f}%  {s_xr*100:>6.2f}pp  {sh_xr:>+7.3f}  "
              f"{j_xb*100:>+8.3f}%  {s_xb*100:>8.2f}pp  {sh_xb:>+8.3f}")

    print()
    print("=" * 92)
    print("INTERPRETATION")
    print("=" * 92)
    print("  Stock Sharpe (Sh(xr)) = 0.367 in every row by mathematical identity.")
    print()
    print("  Maturity-matched (MM) variants give sensible sd(xb) ~ 8-10pp because the")
    print("  bond uses a smooth cumulative-n inflation expectation. Bond Sharpe rises")
    print("  vs nominal because the real spread is wider than the nominal spread (the")
    print("  bill is deflated by short-horizon E[pi] which differs from long-horizon E[pi]).")
    print()
    print("  LITERAL variants apply the same 1-period E[pi] uniformly to both maturities.")
    print("  sd(xb) explodes because CLM duration amplifies inflation-forecast residuals.")
    print("  The papers don't expose this because they study one maturity at a time.")
    print("  Don't use LITERAL variants for portfolio modelling.")


if __name__ == "__main__":
    main()
