"""ICAPM hedging-beta analysis for the bond at lambda=0 and lambda=1.

Estimates VAR(1) on (cape, spr, y_1, xr, xb), extracts the 5x5 residual
covariance matrix, and computes the bond's ICAPM hedging beta against
shocks to its own future expected return.
"""

import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path(r"c:\Users\carlh\Projekt\thesisscripts_JAX\data\real_eh_lambda_scaling")
COLS = ["cape", "spr", "y_1", "xr", "xb"]


def estimate_var1(df: pd.DataFrame, cols=COLS):
    """Estimate VAR(1): y_t = c + Phi y_{t-1} + eps_t. Returns Phi, Sigma, resids."""
    Y = df[cols].values
    Y_t = Y[1:]
    Y_lag = Y[:-1]
    T = Y_t.shape[0]
    X = np.hstack([np.ones((T, 1)), Y_lag])  # (T, k+1)
    # OLS: B = (X'X)^-1 X'Y_t, shape (k+1, k)
    B, *_ = np.linalg.lstsq(X, Y_t, rcond=None)
    c = B[0]
    Phi = B[1:].T  # (k, k): row i is the equation for variable i
    resid = Y_t - X @ B
    Sigma = (resid.T @ resid) / (T - X.shape[1])
    return Phi, Sigma, resid, cols


def corr_from_cov(S):
    d = np.sqrt(np.diag(S))
    return S / np.outer(d, d)


def analyse(lam_str):
    fp = BASE / f"var_dataset_lambda_{lam_str}.csv"
    df = pd.read_csv(fp)
    Phi, Sigma, resid, cols = estimate_var1(df)
    R = corr_from_cov(Sigma)
    idx = {c: i for i, c in enumerate(cols)}

    print(f"\n========== lambda = {lam_str.replace('p', '.')} (T={len(df)}) ==========")
    print("\nPhi (rows = equation, cols = lagged regressor) — order:", cols)
    print(pd.DataFrame(Phi, index=cols, columns=cols).round(4).to_string())

    print("\nResidual correlation matrix:")
    print(pd.DataFrame(R, index=cols, columns=cols).round(3).to_string())

    print("\nResidual std devs:")
    print(pd.Series(np.sqrt(np.diag(Sigma)), index=cols).round(4).to_string())

    # ---- ICAPM hedging beta ----
    # dE_t[xb_{t+1}] given shock eps_t (innovation to state at t):
    #   xb-equation row of Phi gives loadings on (cape, spr, y_1, xr, xb) lagged.
    # The shock to next-period expected xb is Phi[xb,:] @ eps_t.
    # User specifies "loadings on spr and y_1" — use those two as the
    # investment-opportunity-set news (matches the task statement).
    phi_xb = Phi[idx["xb"]]  # length 5
    phi_xb_spr = phi_xb[idx["spr"]]
    phi_xb_y1 = phi_xb[idx["y_1"]]
    phi_xb_cape = phi_xb[idx["cape"]]
    print(f"\nxb-equation loadings: cape={phi_xb_cape:+.4f}, spr={phi_xb_spr:+.4f}, y_1={phi_xb_y1:+.4f}")

    # Construct news shock from (spr, y_1) innovations
    cov_eps = Sigma  # eps covariance
    # weight vector w in eps-space: places phi_xb_spr on spr, phi_xb_y1 on y_1
    w_news_2 = np.zeros(len(cols))
    w_news_2[idx["spr"]] = phi_xb_spr
    w_news_2[idx["y_1"]] = phi_xb_y1
    # also full-row variant
    w_news_full = phi_xb.copy()

    e_xb = np.zeros(len(cols)); e_xb[idx["xb"]] = 1.0
    e_xr = np.zeros(len(cols)); e_xr[idx["xr"]] = 1.0

    def cov_news(weight, asset):
        return float(asset @ Sigma @ weight)

    # Hedging "beta" — covariance form (Merton sign), and a normalized beta.
    cov_xb_news2 = cov_news(w_news_2, e_xb)
    cov_xb_newsF = cov_news(w_news_full, e_xb)
    cov_xr_news2 = cov_news(w_news_2, e_xr)
    cov_xr_newsF = cov_news(w_news_full, e_xr)

    var_news2 = float(w_news_2 @ Sigma @ w_news_2)
    var_newsF = float(w_news_full @ Sigma @ w_news_full)

    print("\nNews shock = phi_xb,spr * eps_spr + phi_xb,y1 * eps_y_1")
    print(f"  Cov(xb innov, news)  = {cov_xb_news2:+.6f}")
    print(f"  Cov(xr innov, news)  = {cov_xr_news2:+.6f}")
    print(f"  Var(news)            = {var_news2:.6f}")
    print(f"  Beta_xb (Cov/Var)    = {cov_xb_news2 / var_news2:+.4f}")
    print(f"  Beta_xr (Cov/Var)    = {cov_xr_news2 / var_news2:+.4f}")
    print(f"  Corr(xb, news)       = {cov_xb_news2 / (np.sqrt(Sigma[idx['xb'],idx['xb']]) * np.sqrt(var_news2)):+.4f}")
    print(f"  Corr(xr, news)       = {cov_xr_news2 / (np.sqrt(Sigma[idx['xr'],idx['xr']]) * np.sqrt(var_news2)):+.4f}")

    print("\nNews shock = full xb-equation row applied to eps (incl. cape):")
    print(f"  Cov(xb innov, news)  = {cov_xb_newsF:+.6f}")
    print(f"  Cov(xr innov, news)  = {cov_xr_newsF:+.6f}")
    print(f"  Beta_xb              = {cov_xb_newsF / var_newsF:+.4f}")
    print(f"  Beta_xr              = {cov_xr_newsF / var_newsF:+.4f}")

    return dict(lam=lam_str, Phi=Phi, Sigma=Sigma, R=R, cols=cols,
                phi_xb=phi_xb, beta_xb=cov_xb_news2 / var_news2,
                beta_xr=cov_xr_news2 / var_news2,
                cov_xb_news=cov_xb_news2, cov_xr_news=cov_xr_news2)


if __name__ == "__main__":
    np.set_printoptions(suppress=True, precision=4, linewidth=160)
    r0 = analyse("0p00")
    r1 = analyse("1p00")

    print("\n\n========== SUMMARY ==========")
    print(f"Bond hedging beta vs own future-opportunity news:")
    print(f"  lambda=0:  beta_xb = {r0['beta_xb']:+.4f}   beta_xr = {r0['beta_xr']:+.4f}")
    print(f"  lambda=1:  beta_xb = {r1['beta_xb']:+.4f}   beta_xr = {r1['beta_xr']:+.4f}")
    print(f"Bond cov with own news:")
    print(f"  lambda=0:  {r0['cov_xb_news']:+.6f}")
    print(f"  lambda=1:  {r1['cov_xb_news']:+.6f}")
    print(f"Equity cov with bond-opportunity news:")
    print(f"  lambda=0:  {r0['cov_xr_news']:+.6f}")
    print(f"  lambda=1:  {r1['cov_xr_news']:+.6f}")
