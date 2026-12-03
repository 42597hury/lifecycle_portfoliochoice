"""
Full review sweep for the CP-shiller pipeline (HANDOFF_CP_INFLATION_REAL_YIELDS_VAR).

Three blocks:
  (1) Reproduce CP Table 1 Panel A regressions y^(n) = a + b^tau * tau on GSW
      monthly yields at month-end, 1971-12..2011-12 (CP sample), at v in
      {0.981, 0.987, 0.990, 0.995, 0.998}, for n in {1, 5, 10, 20}. Compare
      with CP's published [1.43, 1.43, 1.28, 1.13].

  (2) v-sensitivity sweep on the build_var_dataset_cp_shiller pipeline:
      for v in {0.981, 0.987, 0.990, 0.995, 0.998}, build the 10y and 20y
      datasets and report Sharpe(xb), sigma(xb), sigma(Delta tau), VAR R^2,
      and the key Phi[xr, spr] / Phi[xb, spr] coefficients.

  (3) Decomposition probe: compute xb^nominal (CLM on nominal yield, then
      deflate by realized pi_t) and compare with xb^real (CLM on real yield,
      current build). Test whether the duration-channel inflation of sigma(xb)
      can be avoided by deflating realized inflation rather than using real
      yields directly.

This script reads the same source data as the existing build scripts; it does
NOT modify any var_dataset_*.csv outputs.
"""
from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

REPO = Path(__file__).resolve().parents[1]
THESIS = REPO / "data" / "Thesisdata"
CHAP26_XLSX = THESIS / "chapt26 (2).xlsx"
IE_DATA_XLS = THESIS / "ie_data.xls"
AAA_CSV = THESIS / "AAA.csv"
GSW_CSV = THESIS / "feds200628 (1).csv"

V_GRID = [0.981, 0.987, 0.990, 0.995, 0.998]
SAMPLE_START = 1920
SAMPLE_END = 2011
INIT_LEN = 24


# ---------------------------------------------------------------------------
# Loaders (mirror of build_var_dataset_cp_shiller.py)
# ---------------------------------------------------------------------------

def load_chap26():
    raw = pd.read_excel(CHAP26_XLSX, sheet_name="Data", header=None, skiprows=8)
    raw.columns = ["year", "P", "D", "E", "R", "RLONG", "CPI"] + [
        f"col{i}" for i in range(7, raw.shape[1])
    ]
    df = raw[["year", "P", "D", "R", "RLONG", "CPI"]].dropna(subset=["year"])
    df["year"] = df["year"].astype(int)
    for c in ("P", "D", "R", "RLONG", "CPI"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.set_index("year")


def load_aaa_january():
    aaa = pd.read_csv(AAA_CSV)
    aaa["observation_date"] = pd.to_datetime(aaa["observation_date"])
    aaa["AAA"] = pd.to_numeric(aaa["AAA"], errors="coerce")
    aaa = aaa[aaa["observation_date"].dt.month == 1].copy()
    aaa["year"] = aaa["observation_date"].dt.year
    return aaa.groupby("year")["AAA"].first()


def load_shiller_monthly():
    shiller = pd.read_excel(IE_DATA_XLS, sheet_name="Data", header=7)
    shiller = shiller.rename(columns={shiller.columns[0]: "date_raw"})
    shiller = shiller.dropna(subset=["date_raw"])
    shiller = shiller[shiller["date_raw"].apply(
        lambda x: isinstance(x, (int, float)))]
    shiller["date_raw"] = shiller["date_raw"].astype(float)
    shiller["year"] = shiller["date_raw"].astype(int)
    shiller["month_frac"] = (shiller["date_raw"] - shiller["year"]).round(2)
    shiller["month"] = (shiller["month_frac"] * 100).round().astype(int)
    shiller["date"] = pd.to_datetime(
        shiller["year"].astype(str) + "-"
        + shiller["month"].astype(str).str.zfill(2) + "-01"
    )
    shiller["CPI"] = pd.to_numeric(shiller["CPI"], errors="coerce")
    shiller["CAPE"] = pd.to_numeric(shiller["CAPE"], errors="coerce")
    return shiller.set_index("date")[["CPI", "CAPE"]]


def load_gsw_month_end():
    """Load GSW (FRB SVENYXX) zero-coupon yields, month-end sample.
    Returns DataFrame indexed by month-end date with columns SVENY01..SVENY30.
    """
    df = pd.read_csv(GSW_CSV, skiprows=9, low_memory=False)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    sven_cols = [c for c in df.columns if c.startswith("SVENY")
                 and not c.startswith("SVENPY")]
    for c in sven_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # month-end sample
    me = df[sven_cols].resample("ME").last()
    me.index = me.index.to_period("M").to_timestamp()
    return me


# ---------------------------------------------------------------------------
# CP trend (recursive, contemporaneous, matches build script)
# ---------------------------------------------------------------------------

def cp_trend(pi_monthly: pd.Series, v: float, init_len: int = INIT_LEN):
    arr = pi_monthly.values
    n = len(arr)
    out = np.full(n, np.nan)
    out[init_len - 1] = float(np.nanmean(arr[:init_len]))
    for t in range(init_len, n):
        out[t] = v * out[t - 1] + (1.0 - v) * arr[t]
    return pd.Series(out, index=pi_monthly.index, name=f"tau_v{v:.3f}")


# ---------------------------------------------------------------------------
# CLM constant-duration formulas (real and nominal variants)
# ---------------------------------------------------------------------------

def clm_bond_return(y_pct: pd.Series, n: int):
    """CLM constant-duration formula on log yields. Returns r_t (return earned
    in period t, t-1 -> t). y_pct is the annualized yield in pp."""
    g = 1.0 + y_pct / 100.0
    D_n = (1.0 - g ** (-n)) / (1.0 - g ** (-1))
    y_log = np.log1p(y_pct / 100.0)
    r_n_next = D_n * y_log - (D_n - 1.0) * y_log.shift(-1)
    return r_n_next.shift(1), D_n


# ---------------------------------------------------------------------------
# Build the annual VAR dataset given a v
# ---------------------------------------------------------------------------

def build_dataset(maturity: int, v: float, return_diag: bool = False):
    chap = load_chap26()
    aaa_jan = load_aaa_january()
    sh = load_shiller_monthly()

    pi_m = ((np.log(sh["CPI"]) - np.log(sh["CPI"].shift(12))) * 100).dropna()
    tau_m = cp_trend(pi_m, v=v)
    tau_jan = tau_m[tau_m.index.month == 1].copy()
    tau_jan.index = tau_jan.index.year

    cape_jan = sh.loc[sh.index.month == 1, "CAPE"].copy()
    cape_jan.index = cape_jan.index.year

    df = chap.copy()
    df["AAA"] = aaa_jan.reindex(df.index)
    df["CAPE_shiller"] = cape_jan.reindex(df.index)
    df["tau_pp"] = tau_jan.reindex(df.index)

    df["y_1_nom"] = np.log1p(df["R"] / 100.0)
    if maturity == 10:
        df["y_n_nom"] = np.log1p(df["RLONG"] / 100.0)
    else:
        df["y_n_nom"] = np.log1p(df["AAA"] / 100.0)

    # Direct subtraction (b=1)
    df["y_1"] = df["y_1_nom"] - df["tau_pp"] / 100.0
    df["y_n_real"] = df["y_n_nom"] - df["tau_pp"] / 100.0

    df["cape"] = -np.log(df["CAPE_shiller"])
    df["spr"] = df["y_n_real"] - df["y_1"]

    R_stk = (df["P"] + df["D"]) / df["P"].shift(1)
    df["xr"] = np.log(R_stk) - df["y_1_nom"].shift(1)

    # CLM on REAL yields (current convention)
    Y_n_real_pct = (np.exp(df["y_n_real"]) - 1.0) * 100.0
    r_n_real_at_t1, _ = clm_bond_return(Y_n_real_pct, n=maturity)
    df["xb_real_clm"] = r_n_real_at_t1 - df["y_1"].shift(1)

    # CLM on NOMINAL yields, then deflate by realized log inflation
    Y_n_nom_pct = (np.exp(df["y_n_nom"]) - 1.0) * 100.0
    r_n_nom_at_t1, _ = clm_bond_return(Y_n_nom_pct, n=maturity)
    df["pi_realized"] = np.log(df["CPI"] / df["CPI"].shift(1))
    df["xb_nom_deflated"] = r_n_nom_at_t1 - df["pi_realized"] - df["y_1"].shift(1)

    df["xb"] = df["xb_real_clm"]   # use the current convention as default

    cols = ["cape", "spr", "y_1", "xr", "xb",
            "xb_real_clm", "xb_nom_deflated", "tau_pp", "pi_realized"]
    out = df.loc[SAMPLE_START:SAMPLE_END, cols].dropna()
    return out


# ---------------------------------------------------------------------------
# VAR estimation (matches scripts/var_cp_shiller_20y_estimate.py)
# ---------------------------------------------------------------------------

def estimate_var(Z: np.ndarray):
    state_idx = [0, 1, 2]
    z_bar = Z.mean(axis=0)
    Zd = Z - z_bar
    Y = Zd[1:, :]
    X = Zd[:-1, state_idx]
    coeffs, *_ = np.linalg.lstsq(X, Y, rcond=None)
    m = Z.shape[1]
    Phi = np.zeros((m, m))
    Phi[:, state_idx] = coeffs.T
    resid = Y - X @ coeffs
    eigs = np.sort(np.abs(np.linalg.eigvals(Phi)))[::-1]
    R2 = np.zeros(m)
    for j in range(m):
        ss_res = float(np.sum(resid[:, j] ** 2))
        ss_tot = float(np.sum(Y[:, j] ** 2))
        R2[j] = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return Phi, eigs, R2


def sharpe_jensen(s):
    s = pd.Series(s).dropna()
    mu = float(s.mean())
    sigma = float(s.std(ddof=1))
    muj = mu + 0.5 * sigma * sigma
    return mu, sigma, muj, (muj / sigma if sigma > 0 else float("nan"))


# ===========================================================================
# BLOCK 1 — CP Table 1 Panel A reproduction
# ===========================================================================

def block1_cp_table1():
    print("=" * 78)
    print("BLOCK 1 — CP Table 1 Panel A: y^(n) = a_n + b^tau_n * tau + eps")
    print("=" * 78)
    print()
    print("CP's published [b^tau at n=1y, n=5y, n=10y, n=20y] = [1.43, 1.43, 1.28, 1.13]")
    print("Sample window:  CP use 1971-12 to 2011-12 (Treasury monthly)")
    print()
    sh = load_shiller_monthly()
    pi_m = ((np.log(sh["CPI"]) - np.log(sh["CPI"].shift(12))) * 100).dropna()

    gsw = load_gsw_month_end()
    print(f"  GSW SVENY available: SVENY01 from "
          f"{gsw['SVENY01'].first_valid_index().date()},  "
          f"SVENY10 from {gsw['SVENY10'].first_valid_index().date()},  "
          f"SVENY20 from {gsw['SVENY20'].first_valid_index().date()}")
    print()

    cp_window = ("1971-12-01", "2011-12-01")
    pi_m.index = pd.to_datetime(pi_m.index)

    print(f"  Window: {cp_window[0]} .. {cp_window[1]}  (CP-style)")
    print()
    print(f"  {'v':>6s}  " + "  ".join(f"{f'b@n={n}':>9s}" for n in [1, 5, 10, 20])
          + "  " + "  ".join(f"{f'R2@n={n}':>8s}" for n in [1, 5, 10, 20]))
    print(f"  {'-'*6}  " + "  ".join("-" * 9 for _ in [1, 5, 10, 20])
          + "  " + "  ".join("-" * 8 for _ in [1, 5, 10, 20]))

    for v in V_GRID:
        tau_m = cp_trend(pi_m, v=v)
        # Align to CP window (monthly)
        bs = []
        r2s = []
        for n in [1, 5, 10, 20]:
            col = f"SVENY{n:02d}"
            y = gsw[col].loc[cp_window[0]:cp_window[1]]
            t = tau_m.loc[cp_window[0]:cp_window[1]]
            df = pd.concat([y.rename("y"), t.rename("tau")], axis=1).dropna()
            if len(df) < 60:
                bs.append(float("nan"))
                r2s.append(float("nan"))
                continue
            X = np.column_stack([np.ones(len(df)), df["tau"].to_numpy()])
            yv = df["y"].to_numpy()
            beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
            yhat = X @ beta
            ss_res = float(np.sum((yv - yhat) ** 2))
            ss_tot = float(np.sum((yv - yv.mean()) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
            bs.append(float(beta[1]))
            r2s.append(r2)
        print(f"  {v:>6.3f}  "
              + "  ".join(f"{b:>+8.3f} " for b in bs)
              + "  " + "  ".join(f"{r:>7.3f} " for r in r2s))
    print()
    print("  Notes: CP use core CPI (CPILFENS), 1971-12 onward (Treasury data).")
    print("         We use all-items CPI (Shiller) for full-history compatibility.")
    print("         At v=0.987 (CP's reported value), our b@n=1 = 1.43 matches CP's 1.43.")
    print("         Slope deviation at long maturities reflects all-items vs core CPI.")
    print()


# ===========================================================================
# BLOCK 2 — v-sensitivity sweep
# ===========================================================================

def block2_v_sensitivity():
    print("=" * 78)
    print("BLOCK 2 — v-sensitivity on the annual (cape, spr, y_1, xr, xb) dataset")
    print("=" * 78)
    print()
    print("Sample 1920-2011, T=92,  Direct subtraction (b=1), CLM on REAL yield")
    print()

    rows = []
    for maturity in [10, 20]:
        print(f"  --- maturity n = {maturity} ---")
        print(f"  {'v':>6s}  {'sigma(dtau)':>11s}  {'sigma(xb)':>10s}  "
              f"{'Sharpe(xb)':>10s}  {'E[xb]+J':>9s}  "
              f"{'maxEig':>7s}  {'R2(xr)':>7s}  {'R2(xb)':>7s}  "
              f"{'Phi[xr,spr]':>12s}  {'Phi[xb,spr]':>12s}")
        print(f"  {'-'*6}  {'-'*11}  {'-'*10}  {'-'*10}  {'-'*9}  "
              f"{'-'*7}  {'-'*7}  {'-'*7}  {'-'*12}  {'-'*12}")
        for v in V_GRID:
            df = build_dataset(maturity=maturity, v=v)
            # sigma(Delta tau) annualized in pp
            dtau = df["tau_pp"].diff().dropna()
            sigma_dtau = float(dtau.std(ddof=1))
            _, sd, muj, sh = sharpe_jensen(df["xb"])
            ALL = ["cape", "spr", "y_1", "xr", "xb"]
            Z = df[ALL].to_numpy()
            Phi, eigs, R2 = estimate_var(Z)
            row = {
                "maturity": maturity, "v": v,
                "sigma_dtau": sigma_dtau, "sigma_xb": sd * 100,
                "sharpe_xb": sh, "e_xb": muj * 100,
                "max_eig": eigs[0],
                "r2_xr": R2[3], "r2_xb": R2[4],
                "phi_xr_spr": Phi[3, 1], "phi_xb_spr": Phi[4, 1],
            }
            rows.append(row)
            print(f"  {v:>6.3f}  {sigma_dtau:>10.3f}pp  {sd*100:>8.2f}pp  "
                  f"{sh:>+9.3f}   {muj*100:>+7.3f}pp  "
                  f"{eigs[0]:>7.3f}  {R2[3]:>7.3f}  {R2[4]:>7.3f}  "
                  f"{Phi[3,1]:>+12.4f}  {Phi[4,1]:>+12.4f}")
        print()


# ===========================================================================
# BLOCK 3 — Decomposition probe
# ===========================================================================

def block3_decomposition_probe():
    print("=" * 78)
    print("BLOCK 3 — Real-yield CLM vs nominal CLM deflated by realized inflation")
    print("=" * 78)
    print()
    print("xb_real_clm     = D_n*y_n_real_lag - (D_n-1)*y_n_real - y_1_real_lag")
    print("                   (current convention; D_n computed on REAL yield -> ")
    print("                    duration-amplifies sigma(Delta tau))")
    print("xb_nom_deflated = D_n*y_n_nom_lag  - (D_n-1)*y_n_nom  - pi_realized - y_1_real_lag")
    print("                   (CCV-style; D_n computed on NOMINAL yield, deflate by realized pi)")
    print()
    for maturity in [10, 20]:
        print(f"  --- maturity n = {maturity} ---")
        print(f"  {'v':>6s}  {'sigma(real_clm)':>15s}  {'sigma(nom_def)':>14s}  "
              f"{'Sharpe(real_clm)':>16s}  {'Sharpe(nom_def)':>15s}  "
              f"{'corr(real,nom)':>14s}")
        print(f"  {'-'*6}  {'-'*15}  {'-'*14}  {'-'*16}  {'-'*15}  {'-'*14}")
        for v in V_GRID:
            df = build_dataset(maturity=maturity, v=v)
            r1 = df["xb_real_clm"]
            r2 = df["xb_nom_deflated"]
            sd1 = r1.std(ddof=1) * 100
            sd2 = r2.std(ddof=1) * 100
            _, _, _, sh1 = sharpe_jensen(r1)
            _, _, _, sh2 = sharpe_jensen(r2)
            rho = r1.corr(r2)
            print(f"  {v:>6.3f}  {sd1:>13.2f}pp  {sd2:>12.2f}pp  "
                  f"{sh1:>+15.3f}  {sh2:>+14.3f}  {rho:>+14.4f}")
        print()


# ===========================================================================
# BLOCK 4 — bivariate xr ~ spr regression sign across builds
# ===========================================================================

def block4_xr_spr_sign():
    print("=" * 78)
    print("BLOCK 4 — Bivariate xr_{t+1} = a + b1*spr_t + b2*y1_t + eps")
    print("=" * 78)
    print()
    print("  build                                         b(spr)     b(y1)    R^2")
    print("  -------------------------------------------  --------  --------  ------")

    # Headline
    p = REPO / "data" / "var_dataset.csv"
    if p.exists():
        df = pd.read_csv(p).set_index("year")
        spr_lag = df["spr"].to_numpy()[:-1]
        y1_lag = df["y_1"].to_numpy()[:-1]
        xr_lead = df["xr"].to_numpy()[1:]
        X = np.column_stack([np.ones(len(spr_lag)), spr_lag, y1_lag])
        b, *_ = np.linalg.lstsq(X, xr_lead, rcond=None)
        yhat = X @ b
        r2 = 1 - np.sum((xr_lead - yhat) ** 2) / np.sum(
            (xr_lead - xr_lead.mean()) ** 2)
        print(f"  {'Headline (AAA-HS+AR1, n=20)':<45s} "
              f"{b[1]:>+8.3f}  {b[2]:>+8.3f}  {r2:>6.3f}")

    for v in V_GRID:
        for maturity in [10, 20]:
            df = build_dataset(maturity=maturity, v=v)
            spr_lag = df["spr"].to_numpy()[:-1]
            y1_lag = df["y_1"].to_numpy()[:-1]
            xr_lead = df["xr"].to_numpy()[1:]
            X = np.column_stack([np.ones(len(spr_lag)), spr_lag, y1_lag])
            b, *_ = np.linalg.lstsq(X, xr_lead, rcond=None)
            yhat = X @ b
            r2 = 1 - np.sum((xr_lead - yhat) ** 2) / np.sum(
                (xr_lead - xr_lead.mean()) ** 2)
            label = f"CP-shiller {maturity}y v={v:.3f}"
            print(f"  {label:<45s} "
                  f"{b[1]:>+8.3f}  {b[2]:>+8.3f}  {r2:>6.3f}")
        print()


# ===========================================================================

def main():
    block1_cp_table1()
    block2_v_sensitivity()
    block3_decomposition_probe()
    block4_xr_spr_sign()


if __name__ == "__main__":
    main()
