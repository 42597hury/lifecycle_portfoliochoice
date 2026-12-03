"""
Estimate the VAR(1) on the CP-shiller-20y (v=0.998) dataset and compare
with the existing AAA-HS+AR1 headline.

Reports:
  - Phi_0, Phi_1 (with the §2.2.r restriction Phi_1[:, returns] = 0)
  - max |eig(Phi_1)|  (stationarity check)
  - R^2 of equity-return and bond-return equations
  - spread predictability of bond excess returns
  - sample first/second moments

Does NOT modify var_dataset.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"

HEADLINE_CSV = DATA / "var_dataset.csv"
NEW_CSV = DATA / "var_dataset_cp_shiller_20y_v998.csv"

STATE_COLS = ["cape", "spr", "y_1"]
RET_COLS   = ["xr", "xb"]
ALL_COLS   = STATE_COLS + RET_COLS


def estimate_var(Z: np.ndarray, state_idx: list[int], ret_idx: list[int]):
    """VAR(1) with §2.2.r restriction: Phi_1[:, ret_cols] = 0.
    Sample-mean-pinned Phi_0 = (I - Phi_1) z_bar.
    """
    z_bar = Z.mean(axis=0)
    Zd = Z - z_bar
    Y = Zd[1:, :]
    X = Zd[:-1, state_idx]
    coeffs, *_ = np.linalg.lstsq(X, Y, rcond=None)
    m = Z.shape[1]
    Phi = np.zeros((m, m))
    Phi[:, state_idx] = coeffs.T
    Phi_0 = (np.eye(m) - Phi) @ z_bar
    resid = Y - X @ coeffs
    dof = Y.shape[0] - X.shape[1]
    Sigma = (resid.T @ resid) / dof
    eigs = np.sort(np.abs(np.linalg.eigvals(Phi)))[::-1]
    # R^2 per equation
    R2 = np.zeros(m)
    for j in range(m):
        ss_res = float(np.sum(resid[:, j] ** 2))
        ss_tot = float(np.sum(Y[:, j] ** 2))
        R2[j] = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return Phi, Phi_0, z_bar, Sigma, eigs, R2


def print_phi(label, Phi, cols):
    print(f"  {label}")
    print(f"  {'eqn':<6s} | " + "  ".join(f"{c:>10s}" for c in cols))
    print(f"  {'-'*6}-+-" + "-".join("-"*10 for _ in cols))
    for i, nm in enumerate(cols):
        row = "  ".join(f"{Phi[i,j]:>+10.4f}" for j in range(len(cols)))
        print(f"  {nm:<6s} | {row}")


def main():
    headline = pd.read_csv(HEADLINE_CSV).set_index("year")[ALL_COLS].dropna()
    new = pd.read_csv(NEW_CSV).set_index("year")[ALL_COLS].dropna()

    state_idx = [0, 1, 2]; ret_idx = [3, 4]

    Z_h = headline[ALL_COLS].to_numpy()
    Z_n = new[ALL_COLS].to_numpy()

    Phi_h, Phi_0_h, z_bar_h, Sigma_h, eigs_h, R2_h = estimate_var(
        Z_h, state_idx, ret_idx)
    Phi_n, Phi_0_n, z_bar_n, Sigma_n, eigs_n, R2_n = estimate_var(
        Z_n, state_idx, ret_idx)

    print("=" * 80)
    print("VAR(1) ESTIMATION  (sample-mean-pinned Phi_0, §2.2.r restriction)")
    print("=" * 80)
    print()
    print(f"Sample: 1920-2011, T={len(headline)}")
    print()

    print("HEADLINE  (AAA-HS+AR1, n=20):")
    print(f"  max |eig(Phi)| = {eigs_h[0]:.4f}  (stationary={eigs_h[0]<1.0})")
    print(f"  R^2(xr) = {R2_h[3]:.4f},  R^2(xb) = {R2_h[4]:.4f}")
    print_phi("Phi_1 (lag of column predicts row)", Phi_h, ALL_COLS)
    print(f"  Phi_0: " + ", ".join(f"{c}={v:+.5f}" for c,v in zip(ALL_COLS, Phi_0_h)))
    print()

    print("NEW  (CP-shiller-20y, v=0.998):")
    print(f"  max |eig(Phi)| = {eigs_n[0]:.4f}  (stationary={eigs_n[0]<1.0})")
    print(f"  R^2(xr) = {R2_n[3]:.4f},  R^2(xb) = {R2_n[4]:.4f}")
    print_phi("Phi_1 (lag of column predicts row)", Phi_n, ALL_COLS)
    print(f"  Phi_0: " + ", ".join(f"{c}={v:+.5f}" for c,v in zip(ALL_COLS, Phi_0_n)))
    print()

    print("=" * 80)
    print("SIDE-BY-SIDE: predictability coefficients (state-block columns)")
    print("=" * 80)
    print(f"  {'coefficient':<24s}  {'Headline':>10s}  {'New':>10s}  "
          f"{'diff':>9s}")
    print(f"  {'-'*24}  {'-'*10}  {'-'*10}  {'-'*9}")
    pairs = [
        ("Phi[xr, cape]   eq pred",    Phi_h[3,0], Phi_n[3,0]),
        ("Phi[xr, spr]    eq pred",    Phi_h[3,1], Phi_n[3,1]),
        ("Phi[xr, y_1]    eq pred",    Phi_h[3,2], Phi_n[3,2]),
        ("",                              None, None),
        ("Phi[xb, cape]   bond pred",  Phi_h[4,0], Phi_n[4,0]),
        ("Phi[xb, spr]    bond pred",  Phi_h[4,1], Phi_n[4,1]),
        ("Phi[xb, y_1]    bond pred",  Phi_h[4,2], Phi_n[4,2]),
        ("",                              None, None),
        ("Phi[cape, cape]   own AR",   Phi_h[0,0], Phi_n[0,0]),
        ("Phi[spr, spr]     own AR",   Phi_h[1,1], Phi_n[1,1]),
        ("Phi[y_1, y_1]     own AR",   Phi_h[2,2], Phi_n[2,2]),
        ("",                              None, None),
        ("Phi[spr, y_1]   cross",      Phi_h[1,2], Phi_n[1,2]),
        ("Phi[y_1, spr]   cross",      Phi_h[2,1], Phi_n[2,1]),
        ("Phi[cape, spr]  cross",      Phi_h[0,1], Phi_n[0,1]),
        ("Phi[cape, y_1]  cross",      Phi_h[0,2], Phi_n[0,2]),
    ]
    for name, h, n in pairs:
        if name == "":
            print()
            continue
        diff = n - h
        flag = ""
        if abs(diff) > 0.5: flag = "  *** MAJOR"
        elif abs(diff) > 0.2: flag = "  ** material"
        elif abs(diff) > 0.1: flag = "  * notable"
        print(f"  {name:<24s}  {h:>+9.4f}   {n:>+9.4f}  {diff:>+9.4f}{flag}")
    print()

    # Spread predictability of bond excess returns
    print("=" * 80)
    print("SPREAD PREDICTABILITY:  xb_t+1 = a + beta * spr_t + eps")
    print("=" * 80)
    for label, df in [("Headline (AAA-HS+AR1)", headline),
                       ("New (CP-shiller-20y, v=0.998)", new)]:
        spr = df["spr"].to_numpy()
        xb = df["xb"].to_numpy()
        # Predict xb at t+1 from spr at t (one-period lead)
        spr_lag = spr[:-1]
        xb_lead = xb[1:]
        # OLS
        X = np.column_stack([np.ones(len(spr_lag)), spr_lag])
        b, *_ = np.linalg.lstsq(X, xb_lead, rcond=None)
        yhat = X @ b
        ss_res = np.sum((xb_lead - yhat)**2); ss_tot = np.sum((xb_lead - xb_lead.mean())**2)
        r2 = 1 - ss_res / ss_tot
        print(f"  {label:<40s} alpha={b[0]*100:+.3f}pp  beta={b[1]:+.3f}  R^2={r2:.4f}")
    print()

    # Sample stats
    print("=" * 80)
    print("SAMPLE MOMENTS COMPARISON")
    print("=" * 80)
    print(f"  {'series':<7s}  {'H mean':>10s}  {'N mean':>10s}  "
          f"{'H std':>10s}  {'N std':>10s}")
    for c in ALL_COLS:
        h = headline[c].dropna(); n = new[c].dropna()
        sc = 1.0 if c == "cape" else 100.0
        print(f"  {c:<7s}  {h.mean()*sc:>+9.3f}   {n.mean()*sc:>+9.3f}   "
              f"{h.std()*sc:>9.3f}   {n.std()*sc:>9.3f}")

    def sj(s):
        s = s.dropna(); mu = s.mean(); sigma = s.std(ddof=1)
        muj = mu + 0.5 * sigma**2
        return mu, sigma, muj, muj/sigma if sigma > 0 else float("nan")

    print()
    print(f"  Sharpe summary (Jensen-adjusted):")
    print(f"  {'':<10s}  {'Headline':>14s}  {'New':>14s}")
    for c in ["xr", "xb"]:
        _, sd_h, muj_h, sh_h = sj(headline[c])
        _, sd_n, muj_n, sh_n = sj(new[c])
        print(f"  Sharpe({c})  {sh_h:>+13.3f}   {sh_n:>+13.3f}")
        print(f"  E+J ({c}, pp)  {muj_h*100:>+12.3f}   {muj_n*100:>+12.3f}")
        print(f"  sd ({c}, pp)   {sd_h*100:>13.3f}   {sd_n*100:>13.3f}")


if __name__ == "__main__":
    main()
