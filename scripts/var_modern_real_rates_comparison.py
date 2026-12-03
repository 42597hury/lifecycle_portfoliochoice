"""
VAR comparison: 1920-2011 long sample (constructed real yields)
vs. 1983-2025 short sample (Cleveland Fed REAINTRATREARAT real yields).

Cleveland Fed real-rate data:
  REAINTRATREARAT1YE  — 1-year real rate, monthly, 1982-01..2026-04
  REAINTRATREARAT10Y  — 10-year real rate, monthly, 1982-01..2026-04
  Source: Haubrich, Pennacchi, Ritchken (2012) RFS,
  "Inflation Expectations, Real Rates, and Risk Premia."

State vector (matches headline): z = (cape, spr, y_1_real)
  cape   = -log(Shiller CAPE)
  spr    = y_10_real - y_1_real
  y_1    = real 1-year yield (log)
  xr     = log stock excess return over nominal 1-year bill (inflation-invariant)
  xb     = log REAL 10-year bond excess return over real 1-year bill
            (CLM constant-duration on real 10y with n=10)

Goal: side-by-side comparison of estimated Phi_1 coefficients with the
headline 1920-2011 VAR. If predictability coefficients are similar, the
1920-2011 long-sample VAR is validated; if widely different, the long
sample's results are calibration-period-specific.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
THESIS = DATA / "Thesisdata"

REAL_1Y_CSV = DATA / "REAINTRATREARAT1YE.csv"
REAL_10Y_CSV = DATA / "REAINTRATREARAT10Y.csv"
DGS1_CSV = THESIS / "DGS1.csv"
IE_DATA_XLS = THESIS / "ie_data.xls"

N_BOND = 10  # 10-year bond


# ---------------------------------------------------------------------------
# 1. Loaders
# ---------------------------------------------------------------------------
def load_realrate(fn: Path, label: str) -> pd.Series:
    df = pd.read_csv(fn)
    df.columns = ["date", "rate_pp"]
    df["date"] = pd.to_datetime(df["date"])
    df["rate_pp"] = pd.to_numeric(df["rate_pp"], errors="coerce")
    df = df[df["date"].dt.month == 1].copy()
    df["year"] = df["date"].dt.year
    return df.set_index("year")["rate_pp"].rename(label)


def load_dgs1_january() -> pd.Series:
    df = pd.read_csv(DGS1_CSV)
    df.columns = ["date", "rate_pp"]
    df["date"] = pd.to_datetime(df["date"])
    df["rate_pp"] = pd.to_numeric(df["rate_pp"], errors="coerce")
    df = df.dropna(subset=["rate_pp"])
    df = df[df["date"].dt.month == 1].copy()
    df["year"] = df["date"].dt.year
    # Take the FIRST observation in January each year
    return df.groupby("year")["rate_pp"].first().rename("DGS1")


def load_shiller_january() -> pd.DataFrame:
    """Shiller monthly data; extract January-of-year P, D, CPI, CAPE."""
    raw = pd.read_excel(IE_DATA_XLS, sheet_name="Data", header=7)
    raw = raw.rename(columns={raw.columns[0]: "date_raw"})
    raw = raw.dropna(subset=["date_raw"])
    raw = raw[raw["date_raw"].apply(lambda x: isinstance(x, (int, float)))]
    raw["date_raw"] = raw["date_raw"].astype(float)
    raw["year"] = raw["date_raw"].astype(int)
    raw["month_frac"] = (raw["date_raw"] - raw["year"]).round(2)
    jan = raw[np.isclose(raw["month_frac"], 0.01)].copy()
    out = pd.DataFrame({
        "P":    pd.to_numeric(jan["P"], errors="coerce").values,
        "D":    pd.to_numeric(jan["D"], errors="coerce").values,
        "CPI":  pd.to_numeric(jan["CPI"], errors="coerce").values,
        "CAPE": pd.to_numeric(jan["CAPE"], errors="coerce").values,
    }, index=jan["year"].values)
    out.index.name = "year"
    return out


# ---------------------------------------------------------------------------
# 2. CLM constant-duration bond return on REAL yields
# ---------------------------------------------------------------------------
def clm_bond_return_real(y_n_real_pct: pd.Series, n: int):
    g = 1.0 + y_n_real_pct / 100.0
    D_n = (1.0 - g ** (-n)) / (1.0 - g ** (-1))
    y_n = np.log1p(y_n_real_pct / 100.0)
    r_n_next = D_n * y_n - (D_n - 1.0) * y_n.shift(-1)
    return r_n_next.shift(1), D_n


# ---------------------------------------------------------------------------
# 3. Build modern-sample dataset
# ---------------------------------------------------------------------------
def build_modern_dataset() -> pd.DataFrame:
    real_1y_pp = load_realrate(REAL_1Y_CSV, "real_1y_pp")     # percentage points
    real_10y_pp = load_realrate(REAL_10Y_CSV, "real_10y_pp")
    dgs1_pp = load_dgs1_january()                              # nominal 1y, pp
    shiller = load_shiller_january()

    df = pd.concat([real_1y_pp, real_10y_pp, dgs1_pp, shiller], axis=1)

    # Convert real yields to log scale
    df["y_1"] = np.log1p(df["real_1y_pp"] / 100.0)
    df["y_n"] = np.log1p(df["real_10y_pp"] / 100.0)
    df["y_1_nom"] = np.log1p(df["DGS1"] / 100.0)

    df["spr"] = df["y_n"] - df["y_1"]
    df["cape"] = -np.log(df["CAPE"])

    # Excess stock return: log((P+D)/P_lag) - y_1_nom_lag
    R_stk = (df["P"] + df["D"]) / df["P"].shift(1)
    df["xr"] = np.log(R_stk) - df["y_1_nom"].shift(1)

    # Real 10-year bond excess return via CLM constant-duration on real 10y
    r_n_real_at_t1, D_n = clm_bond_return_real(df["real_10y_pp"], n=N_BOND)
    df["xb"] = r_n_real_at_t1 - df["y_1"].shift(1)
    df["D_n_avg"] = D_n.mean() if hasattr(D_n, "mean") else float(D_n)

    keep = ["cape", "spr", "y_1", "xr", "xb"]
    out = df[keep].dropna()
    return out


# ---------------------------------------------------------------------------
# 4. Estimate VAR(1) — sample-mean-pinned Phi_0
# ---------------------------------------------------------------------------
def estimate_var(Z: np.ndarray):
    z_bar = Z.mean(axis=0)
    Zd = Z - z_bar
    Y = Zd[1:, :]
    X = Zd[:-1, :]
    coeffs, *_ = np.linalg.lstsq(X, Y, rcond=None)
    Phi = coeffs.T
    Phi_0 = (np.eye(Z.shape[1]) - Phi) @ z_bar
    resid = Y - X @ coeffs
    dof = Y.shape[0] - X.shape[1]
    Sigma = (resid.T @ resid) / dof
    return Phi, Phi_0, z_bar, Sigma


def estimate_full_var(Z: np.ndarray, state_idx: list[int], ret_idx: list[int]):
    """Full VAR with §2.2.r restriction (Phi[:, ret] = 0)."""
    z_bar = Z.mean(axis=0)
    Zd = Z - z_bar
    Y = Zd[1:, :]
    X = Zd[:-1, state_idx]      # only state cols enter as regressors
    coeffs, *_ = np.linalg.lstsq(X, Y, rcond=None)   # (n_state, m)
    m = Z.shape[1]
    Phi = np.zeros((m, m))
    Phi[:, state_idx] = coeffs.T
    Phi_0 = (np.eye(m) - Phi) @ z_bar
    resid = Y - X @ coeffs
    dof = Y.shape[0] - X.shape[1]
    Sigma = (resid.T @ resid) / dof
    return Phi, Phi_0, z_bar, Sigma


# ---------------------------------------------------------------------------
# 5. Reference: load headline 1920-2011 VAR
# ---------------------------------------------------------------------------
def estimate_headline_var() -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    df = pd.read_csv(DATA / "var_dataset.csv").set_index("year")
    cols = ["cape", "spr", "y_1", "xr", "xb"]
    Z = df[cols].dropna().to_numpy()
    state_idx = [0, 1, 2]; ret_idx = [3, 4]
    Phi, Phi_0, z_bar, Sigma = estimate_full_var(Z, state_idx, ret_idx)
    return Phi, Phi_0, z_bar, cols


# ---------------------------------------------------------------------------
# 6. Print comparison
# ---------------------------------------------------------------------------
def print_phi(label, Phi, cols):
    print(f"  {label}")
    print(f"  {'eqn':<7s} | " + "  ".join(f"{c:>11s}" for c in cols))
    print(f"  {'-'*7}-+-" + "-".join("-"*11 for _ in cols))
    for i, nm in enumerate(cols):
        row = "  ".join(f"{Phi[i,j]:>+11.4f}" for j in range(len(cols)))
        print(f"  {nm:<7s} | {row}")


def main():
    # --- Build modern dataset ---
    out_modern = build_modern_dataset()
    print("=" * 84)
    print("MODERN SAMPLE — Cleveland Fed real yields")
    print("=" * 84)
    print(f"Sample: {out_modern.index.min()}-{out_modern.index.max()},  T={len(out_modern)}")
    print()
    print("Sample stats:")
    for c in out_modern.columns:
        s = out_modern[c]
        print(f"  {c:5s} mean={s.mean()*100:+8.3f}pp   std={s.std()*100:7.3f}pp   "
              f"min={s.min()*100:+7.2f}pp   max={s.max()*100:+7.2f}pp")
    print()

    # --- Estimate full modern VAR with §2.2.r restriction ---
    cols_full = ["cape", "spr", "y_1", "xr", "xb"]
    Z_modern = out_modern[cols_full].to_numpy()
    state_idx = [0, 1, 2]; ret_idx = [3, 4]
    Phi_m, Phi_0_m, z_bar_m, Sigma_m = estimate_full_var(Z_modern, state_idx, ret_idx)
    eigs_m = np.sort(np.abs(np.linalg.eigvals(Phi_m)))[::-1]

    # --- Headline VAR ---
    Phi_h, Phi_0_h, z_bar_h, cols_h = estimate_headline_var()
    eigs_h = np.sort(np.abs(np.linalg.eigvals(Phi_h)))[::-1]

    print("=" * 84)
    print("VAR(1) Phi_1 COEFFICIENTS")
    print("§2.2.r restriction: Phi_1[:, return_cols] = 0 (xr, xb don't predict next period)")
    print("=" * 84)
    print()
    print("HEADLINE  (1920-2011, T=92, real yields via Fisher decomposition):")
    print(f"  max |eig(Phi)| = {eigs_h[0]:.4f}")
    print_phi("[lag of column predicts row]", Phi_h, cols_h)
    print()
    print(f"MODERN  ({out_modern.index.min()}-{out_modern.index.max()}, T={len(out_modern)}, "
          "real yields direct from Cleveland Fed):")
    print(f"  max |eig(Phi)| = {eigs_m[0]:.4f}")
    print_phi("[lag of column predicts row]", Phi_m, cols_full)
    print()

    # --- Side-by-side comparison ---
    print("=" * 84)
    print("SIDE-BY-SIDE: predictability coefficients (state-block, focus on returns)")
    print("=" * 84)
    print()
    print(f"  {'coefficient':<22s}  {'Headline':>10s}  {'Modern':>10s}  {'diff':>10s}")
    print(f"  {'-'*22}  {'-'*10}  {'-'*10}  {'-'*10}")
    pairs = [
        ("Phi[xr, cape]    (eq pred)",  Phi_h[3,0], Phi_m[3,0]),
        ("Phi[xr, spr]     (eq pred)",  Phi_h[3,1], Phi_m[3,1]),
        ("Phi[xr, y_1]     (eq pred)",  Phi_h[3,2], Phi_m[3,2]),
        ("",                              None, None),
        ("Phi[xb, cape]   (bond pred)", Phi_h[4,0], Phi_m[4,0]),
        ("Phi[xb, spr]    (bond pred)", Phi_h[4,1], Phi_m[4,1]),
        ("Phi[xb, y_1]    (bond pred)", Phi_h[4,2], Phi_m[4,2]),
        ("",                              None, None),
        ("Phi[cape, cape]   (own AR)",   Phi_h[0,0], Phi_m[0,0]),
        ("Phi[spr, spr]     (own AR)",   Phi_h[1,1], Phi_m[1,1]),
        ("Phi[y_1, y_1]     (own AR)",   Phi_h[2,2], Phi_m[2,2]),
        ("",                              None, None),
        ("Phi[cape, spr]   (cross)",    Phi_h[0,1], Phi_m[0,1]),
        ("Phi[cape, y_1]   (cross)",    Phi_h[0,2], Phi_m[0,2]),
        ("Phi[spr, cape]   (cross)",    Phi_h[1,0], Phi_m[1,0]),
        ("Phi[spr, y_1]    (cross)",    Phi_h[1,2], Phi_m[1,2]),
        ("Phi[y_1, cape]   (cross)",    Phi_h[2,0], Phi_m[2,0]),
        ("Phi[y_1, spr]    (cross)",    Phi_h[2,1], Phi_m[2,1]),
    ]
    for name, h, m in pairs:
        if name == "":
            print()
            continue
        diff = m - h
        flag = ""
        if abs(diff) > 0.5:
            flag = "  *** SIGN/MAGNITUDE FLIP"
        elif abs(diff) > 0.2:
            flag = "  ** material"
        elif abs(diff) > 0.1:
            flag = "  * notable"
        print(f"  {name:<22s}  {h:>+10.4f}  {m:>+10.4f}  {diff:>+10.4f}{flag}")
    print()

    # --- R^2 for return equations ---
    def r2_return(Z, state_idx, ret_idx):
        z_bar = Z.mean(axis=0)
        Zd = Z - z_bar
        Y = Zd[1:, ret_idx]; X = Zd[:-1, state_idx]
        beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
        yhat = X @ beta
        ss_res = np.sum((Y - yhat) ** 2, axis=0)
        ss_tot = np.sum(Y ** 2, axis=0)
        return 1 - ss_res / ss_tot

    Z_h = pd.read_csv(DATA / "var_dataset.csv").set_index("year")[cols_full].to_numpy()
    r2_h = r2_return(Z_h, [0, 1, 2], [3, 4])
    r2_m = r2_return(Z_modern, [0, 1, 2], [3, 4])
    print(f"R^2 of return equations  (one-step ahead, in-sample):")
    print(f"  {'series':<8s}  {'Headline':>10s}  {'Modern':>10s}")
    for i, nm in enumerate(["xr", "xb"]):
        print(f"  {nm:<8s}  {r2_h[i]:>10.4f}  {r2_m[i]:>10.4f}")
    print()

    # --- Save modern dataset ---
    out_modern.index.name = "year"
    out_path = DATA / "var_dataset_modern_real.csv"
    out_modern.to_csv(out_path)
    print(f"Modern dataset saved to {out_path}")


if __name__ == "__main__":
    main()
