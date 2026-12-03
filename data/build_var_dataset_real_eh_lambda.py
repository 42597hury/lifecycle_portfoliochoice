"""Build real-EH + lambda term-premium loading VAR datasets.

Pipeline:
  1. AR(1) inflation model  →  E_t[pi_1], E_t[pi_10]
  2. Real yields: y_1 = y_1_nom - E_pi_1,  y_10_obs = y_10_nom - E_pi_10
  3. Mean-pinned VAR(1) on (y_1, spr_obs) extracts EH real long yield:
       y_10_EH_t = (1/10) * sum_{j=0}^{9} E_t[y_1_{t+j}]
  4. Real long-yield residual (term-premium proxy):  TP^R = y_10_obs - y_10_EH
  5. Lambda-loaded yield:  y_10(lam) = y_10_EH + lam * TP^R
  6. CLM constant-maturity bond return from y_10(lam)
  7. Excess returns over ex ante real bill y_1_{t-1}:
       xb(lam) = r_bond(lam) - y_1_{t-1}
       xr      = r_stock_real - y_1_{t-1}  (same across all lambda)
  8. Output CSV per lambda:  (cape, spr(lam), y_1, xr, xb(lam))

Lambda grid:  {0, 0.25, 0.5, 0.75, 1}
Sample:       SAMPLE_START-SAMPLE_END  (default 1920-2011)
Output dir:   data/real_eh_lambda_scaling/

Final lifecycle VAR:
  lambda=0  ->  estimation='restricted_eh'  (Phi_xb=0, z_bar_xb=0)
  lambda>0  ->  estimation='restricted'
"""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from build_var_dataset_ar1_10y import (
    N_BOND,
    SAMPLE_END,
    SAMPLE_START,
    build_full_table,
)
from lifecycle.var import build_var_config_from_dataset

OUT_DIR = HERE / "real_eh_lambda_scaling"
LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]
FINAL_COLS = ("cape", "spr", "y_1", "xr", "xb")


# ============================================================================
# 2-variable real-rate construction VAR
# ============================================================================

def estimate_2var_real_rate_var(
    y_1: pd.Series,
    spr_obs: pd.Series,
    sample_start: int = SAMPLE_START,
    sample_end: int = SAMPLE_END,
) -> dict:
    """Mean-pinned VAR(1) on (y_1, spr_obs)."""
    z = pd.DataFrame({"y_1": y_1, "spr_obs": spr_obs})
    z = z.loc[sample_start:sample_end].dropna().astype(float)
    z_bar = z.mean(axis=0).to_numpy(dtype=float)
    Z = z.to_numpy(dtype=float) - z_bar
    Y_mat, X_mat = Z[1:], Z[:-1]
    coeffs, *_ = np.linalg.lstsq(X_mat, Y_mat, rcond=None)
    Phi = coeffs.T
    resid = Y_mat - X_mat @ coeffs
    k = Z.shape[1]
    Omega = (resid.T @ resid) / (len(Y_mat) - k)
    eigvals = np.linalg.eigvals(Phi)
    r2 = {}
    for i, name in enumerate(("y_1", "spr_obs")):
        ss_res = float(np.sum(resid[:, i] ** 2))
        ss_tot = float(np.sum(Z[1:, i] ** 2))
        r2[name] = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {
        "columns": ("y_1", "spr_obs"),
        "z_bar": z_bar,
        "Phi": Phi,
        "Omega": Omega,
        "max_abs_eig": float(np.max(np.abs(eigvals))),
        "nobs": len(z),
        "sample_start": int(z.index.min()),
        "sample_end": int(z.index.max()),
        "r2": r2,
    }


# ============================================================================
# EH real long yield
# ============================================================================

def compute_eh_real_long_yield(
    y_1: pd.Series,
    spr_obs: pd.Series,
    var_result: dict,
    n_bond: int = N_BOND,
) -> pd.Series:
    """EH real long yield: average of expected future short rates.

    y_10_EH_t = (1/n) * sum_{j=0}^{n-1} E_t[y_1_{t+j}]

    H1 = [1, 0] selects y_1 from the 2-variable state (y_1, spr_obs).
    """
    z_bar = var_result["z_bar"]
    Phi = var_result["Phi"]
    k = len(z_bar)
    H1 = np.zeros(k)
    H1[0] = 1.0
    # sum_row = sum_{j=0}^{n-1} H1 @ Phi^j  (shape k)
    sum_row = np.zeros(k)
    PhiJ = np.eye(k)
    for _ in range(n_bond):
        sum_row += H1 @ PhiJ
        PhiJ = Phi @ PhiJ
    z = pd.DataFrame({"y_1": y_1, "spr_obs": spr_obs}).reindex(y_1.index)
    z_demean = z.to_numpy(dtype=float) - z_bar
    y_10_EH = z_bar[0] + (1.0 / n_bond) * (z_demean @ sum_row)
    return pd.Series(y_10_EH, index=z.index, name="y_10_EH")


# ============================================================================
# CLM bond return
# ============================================================================

def clm_return_from_log_yield(y_log: pd.Series, n: int = N_BOND) -> tuple[pd.Series, pd.Series]:
    """CLM constant-maturity duration approximation.

    Duration uses simple yield Y = exp(y_log) - 1.
    Return approximation uses log yield y_log.
    Bond return realized from t-1 to t: r[t] = D[t-1]*y[t-1] - (D[t-1]-1)*y[t].
    Zero-yield limit: as Y -> 0, D -> n (L'Hopital).
    """
    Y = np.exp(y_log) - 1.0
    g = 1.0 + Y
    D_raw = (1.0 - g ** (-n)) / (1.0 - g ** (-1))
    D = D_raw.where(Y.abs() >= 1e-8, other=float(n))
    r_next = D * y_log - (D - 1.0) * y_log.shift(-1)
    return r_next.shift(1).rename("r_bond"), D.rename("duration")


# ============================================================================
# Per-lambda dataset builder
# ============================================================================

def build_lambda_dataset(
    lam: float,
    df: pd.DataFrame,
    y_10_EH: pd.Series,
    TP_R: pd.Series,
    sample_start: int = SAMPLE_START,
    sample_end: int = SAMPLE_END,
    n_bond: int = N_BOND,
) -> pd.DataFrame:
    y_10_lam = y_10_EH + lam * TP_R
    spr_lam = y_10_lam - df["y_1"]
    r_bond, _ = clm_return_from_log_yield(y_10_lam, n=n_bond)
    xb = r_bond - df["y_1"].shift(1)
    # Stock return Jan t-1 → Jan t; deflate by Dec t-2 → Dec t-1 = pi_dec(t-1) = pi_info[t].
    stock_gross = (df["P"] + df["D"]) / df["P"].shift(1)
    xr = np.log(stock_gross) - df["pi_info"] - df["y_1"].shift(1)
    out = pd.DataFrame({
        "cape": df["cape"],
        "spr":  spr_lam,
        "y_1":  df["y_1"],
        "xr":   xr,
        "xb":   xb,
    }, index=df.index)
    out = out.loc[sample_start:sample_end].dropna()
    out.index.name = "year"
    return out


# ============================================================================
# Main
# ============================================================================

def main() -> None:
    print("=" * 72)
    print("REAL-EH + LAMBDA TERM-PREMIUM LOADING PIPELINE")
    print("=" * 72)

    df, ar1 = build_full_table()
    print(f"\nInflation AR(1):  phi={ar1['phi']:.4f},  mu={ar1['mu']*100:.4f}%,  nobs={ar1['nobs']}")

    # 2-variable real-rate construction VAR
    y_1     = df["y_1"]
    y_10_obs = df["y_n_real"]
    spr_obs  = y_10_obs - y_1

    var_result = estimate_2var_real_rate_var(y_1, spr_obs)
    Phi_R   = var_result["Phi"]
    z_bar_R = var_result["z_bar"]

    print(f"\nReal-rate construction VAR(1) on (y_1, spr_obs):"
          f"  T={var_result['nobs']}, "
          f"sample {var_result['sample_start']}-{var_result['sample_end']}")
    print(f"  z_bar = [{z_bar_R[0]*100:+.4f}%,  {z_bar_R[1]*100:+.4f}%]")
    print(f"  Phi   = [[{Phi_R[0,0]:+.4f}, {Phi_R[0,1]:+.4f}],")
    print(f"           [{Phi_R[1,0]:+.4f}, {Phi_R[1,1]:+.4f}]]")
    print(f"  R2(y_1)={var_result['r2']['y_1']:.3f},  "
          f"R2(spr_obs)={var_result['r2']['spr_obs']:.3f},  "
          f"max|eig|={var_result['max_abs_eig']:.4f}")

    # EH real long yield and TP residual
    y_10_EH = compute_eh_real_long_yield(y_1, spr_obs, var_result)
    TP_R    = y_10_obs - y_10_EH
    tp_samp = TP_R.loc[SAMPLE_START:SAMPLE_END].dropna()
    print(f"\nTP^R (real long-yield residual, {SAMPLE_START}-{SAMPLE_END}):")
    print(f"  E[TP^R]  = {tp_samp.mean()*100:+.4f}%")
    print(f"  sd(TP^R) = {tp_samp.std(ddof=1)*100:.4f}%")
    print(f"  min      = {tp_samp.min()*100:+.4f}%")
    print(f"  max      = {tp_samp.max()*100:+.4f}%")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print()

    for lam in LAMBDAS:
        out = build_lambda_dataset(lam, df, y_10_EH, TP_R)
        lam_str = f"{lam:.2f}".replace(".", "p")
        csv_path = OUT_DIR / f"var_dataset_lambda_{lam_str}.csv"
        out.to_csv(csv_path)

        estimation = "restricted_eh" if lam == 0.0 else "restricted"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cfg, _, _ = build_var_config_from_dataset(
                csv_path=str(csv_path),
                columns=list(FINAL_COLS),
                state_indices=(0, 1, 2),
                return_indices=(3, 4),
                y_1_index_in_state=2,
                spr_index_in_state=1,
                rtb_index_in_state=None,
                estimation=estimation,
            )

        Phi_L   = np.asarray(cfg["Phi"],   dtype=float)
        z_bar_L = np.asarray(cfg["z_bar"], dtype=float)
        cols_L  = cfg["variable_names"]
        xb_row  = cols_L.index("xb")
        state_idx = list(cfg["state_indices"])
        Phi_ss  = Phi_L[np.ix_(state_idx, state_idx)]
        max_eig = float(np.max(np.abs(np.linalg.eigvals(Phi_ss))))

        print(f"lambda={lam:.2f}  [{estimation}]  T={len(out)}")
        print(f"  E[y_1] = {out['y_1'].mean()*100:+.4f}%  sd={out['y_1'].std(ddof=1)*100:.4f}%")
        print(f"  E[spr] = {out['spr'].mean()*100:+.4f}%  sd={out['spr'].std(ddof=1)*100:.4f}%")
        print(f"  E[xr]  = {out['xr'].mean()*100:+.4f}%  sd={out['xr'].std(ddof=1)*100:.4f}%")
        print(f"  E[xb]  = {out['xb'].mean()*100:+.4f}%  sd={out['xb'].std(ddof=1)*100:.4f}%")
        print(f"  Sharpe[xb] = {out['xb'].mean()/out['xb'].std(ddof=1):+.4f}")
        print(f"  max|eig(Phi_state)| = {max_eig:.4f}")
        if lam == 0.0:
            print(f"  [lambda=0 EH checks]")
            print(f"    z_bar[xb]     = {z_bar_L[xb_row]*100:+.2e}%  (target: 0)")
            print(f"    ||Phi[xb,:]|| = {np.linalg.norm(Phi_L[xb_row,:]):.2e}  (target: 0)")
        print()

    print(f"Output: {OUT_DIR}  ({len(LAMBDAS)} CSV files)")


if __name__ == "__main__":
    main()
