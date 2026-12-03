"""
Compare real-yield construction methods side by side:

  Nominal       — System IV current (4-state, includes rtb)
  Fisher-AR1    — CV 2002 Ch.3 with AR(1) on inflation
  Fisher-VAR    — affine-lite via VAR(1) on (pi, y_1_nom, y_n_nom)

For each, estimate the restricted VAR (with rtb dropped for the real-yield
methods, replaced by y_1_real as the new state), compute the Markowitz
allocation at the central cell, and report headline VAR diagnostics.
"""
from __future__ import annotations

from pathlib import Path
import sys
import subprocess

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

DATA = REPO / "data"
NOMINAL_CSV = DATA / "var_dataset.csv"
REAL_AR1_CSV = DATA / "var_dataset_real.csv"
REAL_VAR_CSV = DATA / "var_dataset_real_var.csv"


def restricted_var(df, columns, state_cols, ret_cols):
    """Estimate the §2.2.r + §2.2.μ restricted VAR(1)."""
    Z = df[columns].to_numpy(dtype=float)
    z_bar = Z.mean(0)
    Zd = Z - z_bar
    Y = Zd[1:]
    state_idx = [columns.index(c) for c in state_cols]
    ret_idx = [columns.index(c) for c in ret_cols]
    X = Zd[:-1, state_idx]
    coeffs, *_ = np.linalg.lstsq(X, Y, rcond=None)
    Y_hat = X @ coeffs
    resid = Y - Y_hat
    n = len(columns)
    Phi = np.zeros((n, n))
    for k, j in enumerate(state_idx):
        Phi[:, j] = coeffs[k]
    Omega = (resid.T @ resid) / (Y.shape[0] - X.shape[1])
    sst = (Y ** 2).sum(0)
    sse = (resid ** 2).sum(0)
    R2 = 1.0 - sse / np.maximum(sst, 1e-14)
    return {
        "z_bar": z_bar, "Phi": Phi, "Omega": Omega, "R2": R2,
        "T_eff": Y.shape[0], "state_idx": state_idx, "ret_idx": ret_idx,
        "columns": columns,
    }


def markowitz_central(est, gamma=5.0):
    """Markowitz alpha at the central state cell (state = z_bar)."""
    ret_idx = est["ret_idx"]
    Sigma_xx = est["Omega"][np.ix_(ret_idx, ret_idx)]
    sigma_x2 = np.diag(Sigma_xx)
    z_bar_ret = est["z_bar"][ret_idx]
    alpha = (1.0 / gamma) * np.linalg.solve(Sigma_xx, z_bar_ret + 0.5 * sigma_x2)
    bill = 1.0 - alpha[0] - alpha[1]
    return alpha[0], alpha[1], bill, Sigma_xx, sigma_x2


def report(label, est, gamma=5.0):
    cols = est["columns"]
    print(f"\n--- {label} ---")
    print(f"  columns: {cols}, T_eff = {est['T_eff']}")
    print(f"  state cols: {[cols[i] for i in est['state_idx']]}")
    print(f"  ret   cols: {[cols[i] for i in est['ret_idx']]}")
    eigs = np.sort(np.abs(np.linalg.eigvals(est["Phi"])))[::-1]
    print(f"  max |eig(Phi)| = {eigs[0]:.4f}  ({'STATIONARY' if eigs[0] < 1.0 else 'NON-STATIONARY'})")

    print()
    print(f"  Unconditional means (z_bar):")
    for c, v in zip(cols, est["z_bar"]):
        print(f"    E[{c:<7s}] = {v:+.5f} ({v*100:+.3f}%)")

    print(f"  Equation R^2:")
    for c, r in zip(cols, est["R2"]):
        print(f"    R2({c:<7s}) = {r:.4f}")

    a_s, a_b, bill, Sigma_xx, sigma_x2 = markowitz_central(est, gamma=gamma)
    print(f"  Markowitz at central cell, gamma={gamma}:")
    print(f"    alpha_s    = {a_s:+.4f}")
    print(f"    alpha_b    = {a_b:+.4f}")
    print(f"    alpha_bill = {bill:+.4f}")
    xr_idx, xb_idx = est["ret_idx"]
    print(f"  Sigma_xx (=Sigma_rr) — eq.(10) constants:")
    print(f"    sigma2_xr  = {Sigma_xx[0,0]:.6e}")
    print(f"    sigma2_xb  = {Sigma_xx[1,1]:.6e}")
    print(f"    sigma_xrxb = {Sigma_xx[0,1]:.6e}")
    z_bar_ret = est["z_bar"][[xr_idx, xb_idx]]
    print(f"  Sharpe (Jensen-adj):")
    print(f"    stock = {(z_bar_ret[0] + 0.5*sigma_x2[0]) / np.sqrt(sigma_x2[0]):+.3f}")
    print(f"    bond  = {(z_bar_ret[1] + 0.5*sigma_x2[1]) / np.sqrt(sigma_x2[1]):+.3f}")


def main():
    # Make sure both real-yield datasets exist
    if not REAL_AR1_CSV.exists():
        print("Building Fisher-AR1 real-yield dataset...")
        subprocess.run([sys.executable, str(DATA / "build_var_dataset_real.py"),
                        "--method", "fisher_ar1", "--out", str(REAL_AR1_CSV)], check=True)
    if not REAL_VAR_CSV.exists():
        print("Building Fisher-VAR real-yield dataset...")
        subprocess.run([sys.executable, str(DATA / "build_var_dataset_real.py"),
                        "--method", "fisher_var", "--out", str(REAL_VAR_CSV)], check=True)

    print("=" * 78)
    print("REAL-YIELD METHOD COMPARISON")
    print("=" * 78)

    # ─── Nominal baseline (System IV) ─────────────────────────────────────
    df_nom = pd.read_csv(NOMINAL_CSV).set_index("year")
    cols_nom = ["y_1", "spr", "dp", "rtb", "xr", "xb"]
    est_nom = restricted_var(
        df_nom, cols_nom,
        state_cols=["dp", "spr", "rtb", "y_1"],   # 4-state
        ret_cols=["xr", "xb"],
    )
    report("System IV  (nominal, 4-state, current production)", est_nom)

    # ─── Fisher AR(1) ─────────────────────────────────────────────────────
    df_ar1 = pd.read_csv(REAL_AR1_CSV).set_index("year")
    cols_real = ["y_1", "spr", "dp", "xr", "xb"]
    est_ar1 = restricted_var(
        df_ar1, cols_real,
        state_cols=["dp", "spr", "y_1"],   # 3-state, no rtb
        ret_cols=["xr", "xb"],
    )
    report("Fisher-AR1  (CV 2002 Ch.3, 3-state, real yields)", est_ar1)

    # ─── Fisher VAR ───────────────────────────────────────────────────────
    df_var = pd.read_csv(REAL_VAR_CSV).set_index("year")
    est_var = restricted_var(
        df_var, cols_real,
        state_cols=["dp", "spr", "y_1"],
        ret_cols=["xr", "xb"],
    )
    report("Fisher-VAR  (CSV 2017 lite, 3-state, real yields)", est_var)

    # ─── Side-by-side summary table ───────────────────────────────────────
    print()
    print("=" * 78)
    print("SUMMARY")
    print("=" * 78)
    rows = [
        ("E[y_1]      ",        est_nom["z_bar"][0], est_ar1["z_bar"][0], est_var["z_bar"][0]),
        ("E[spr]      ",        est_nom["z_bar"][1], est_ar1["z_bar"][1], est_var["z_bar"][1]),
        ("E[dp]       ",        est_nom["z_bar"][2], est_ar1["z_bar"][2], est_var["z_bar"][2]),
        ("E[xr]       ",        est_nom["z_bar"][4], est_ar1["z_bar"][3], est_var["z_bar"][3]),
        ("E[xb]       ",        est_nom["z_bar"][5], est_ar1["z_bar"][4], est_var["z_bar"][4]),
        ("std(xr)     ",        np.sqrt(est_nom["Omega"][4,4]), np.sqrt(est_ar1["Omega"][3,3]), np.sqrt(est_var["Omega"][3,3])),
        ("std(xb)     ",        np.sqrt(est_nom["Omega"][5,5]), np.sqrt(est_ar1["Omega"][4,4]), np.sqrt(est_var["Omega"][4,4])),
        ("R2(xr)      ",        est_nom["R2"][4], est_ar1["R2"][3], est_var["R2"][3]),
        ("R2(xb)      ",        est_nom["R2"][5], est_ar1["R2"][4], est_var["R2"][4]),
    ]
    print(f"{'metric':<14s}  {'Nominal SysIV':>14s}  {'Fisher-AR1':>12s}  {'Fisher-VAR':>12s}")
    print('-' * 60)
    for name, n, a, v in rows:
        print(f"{name:<14s}  {n:>+14.5f}  {a:>+12.5f}  {v:>+12.5f}")

    # Markowitz comparison
    a_s_n, a_b_n, bill_n, *_ = markowitz_central(est_nom)
    a_s_a, a_b_a, bill_a, *_ = markowitz_central(est_ar1)
    a_s_v, a_b_v, bill_v, *_ = markowitz_central(est_var)
    print()
    print("Markowitz alpha at central cell, gamma=5:")
    print(f"{'alpha_s':<14s}  {a_s_n:>+14.4f}  {a_s_a:>+12.4f}  {a_s_v:>+12.4f}")
    print(f"{'alpha_b':<14s}  {a_b_n:>+14.4f}  {a_b_a:>+12.4f}  {a_b_v:>+12.4f}")
    print(f"{'alpha_bill':<14s}  {bill_n:>+14.4f}  {bill_a:>+12.4f}  {bill_v:>+12.4f}")

    print()
    print("READING:")
    print("  - Nominal SysIV is the current production baseline.")
    print("  - Fisher-AR1 drops rtb, replaces y_1, spr with REAL versions via")
    print("    AR(1) inflation forecast. State dim 4 -> 3, 18x compute reduction.")
    print("  - Fisher-VAR uses the joint VAR(pi, y_1_nom, y_n_nom) for the")
    print("    cumulative-inflation forecast, in lieu of TIPS for affine-lite")
    print("    no-arbitrage discipline.")
    print()


if __name__ == "__main__":
    main()
