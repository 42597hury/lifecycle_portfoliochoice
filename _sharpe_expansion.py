"""Quantify static vs dynamic (tracking-strategy) max Sharpe at lambda=0 and lambda=1."""
import numpy as np
import pandas as pd

PATHS = {
    0.0: r"c:\Users\carlh\Projekt\thesisscripts_JAX\data\real_eh_lambda_scaling\var_dataset_lambda_0p00.csv",
    1.0: r"c:\Users\carlh\Projekt\thesisscripts_JAX\data\real_eh_lambda_scaling\var_dataset_lambda_1p00.csv",
}

STATE_COLS = ["cape", "spr", "y_1"]
RET_COLS = ["xr", "xb"]


def analyze(path: str, lam: float):
    df = pd.read_csv(path).sort_values("year").reset_index(drop=True)
    # Build lagged state z_{t-1} predicting r_t
    z = df[STATE_COLS].shift(1).values  # z_{t-1}
    r = df[RET_COLS].values             # r_t
    mask = ~np.isnan(z).any(axis=1)
    z = z[mask]
    r = r[mask]
    T = r.shape[0]

    # Unconditional moments
    mu = r.mean(axis=0)                             # (2,)
    Sigma_full = np.cov(r, rowvar=False, ddof=1)    # (2,2) total cov of returns

    # OLS: r_t = a + B z_{t-1} + u_t
    X = np.column_stack([np.ones(T), z])            # (T, 4)
    coef, *_ = np.linalg.lstsq(X, r, rcond=None)    # (4, 2)
    a = coef[0]
    B = coef[1:].T                                  # (2, 3) : asset x state
    fitted = X @ coef                               # (T,2) conditional mean E_t[r_{t+1}]
    resid = r - fitted
    Sigma_rr = resid.T @ resid / (T - 4)            # residual cov (innovation cov)

    # R^2 per asset
    ss_tot = ((r - mu) ** 2).sum(axis=0)
    ss_res = (resid ** 2).sum(axis=0)
    r2 = 1.0 - ss_res / ss_tot

    # ---- Static Sharpe (annual, single period) ----
    inv_S = np.linalg.inv(Sigma_rr)
    inv_Sfull = np.linalg.inv(Sigma_full)
    SR_static_resid = np.sqrt(mu @ inv_S @ mu)      # using residual cov (consistent with conditional)
    SR_static_full = np.sqrt(mu @ inv_Sfull @ mu)   # using total return cov

    # ---- Conditional Sharpe at each historical state ----
    cond_mu = fitted                                # E_t[r]
    quad = np.einsum("ti,ij,tj->t", cond_mu, inv_S, cond_mu)
    SR_cond = np.sqrt(np.maximum(quad, 0.0))
    SR_dyn = np.sqrt(quad.mean())                   # sqrt(E[SR_cond^2])

    return dict(
        lam=lam,
        T=T,
        mu=mu,
        Sigma_rr=Sigma_rr,
        Sigma_full=Sigma_full,
        B=B,
        r2=r2,
        SR_static_resid=SR_static_resid,
        SR_static_full=SR_static_full,
        SR_dyn=SR_dyn,
        SR_cond_mean=SR_cond.mean(),
        SR_cond_p50=np.median(SR_cond),
        SR_cond_p95=np.quantile(SR_cond, 0.95),
    )


def fmt(arr):
    return np.array2string(np.asarray(arr), precision=4, suppress_small=True)


for lam, path in PATHS.items():
    out = analyze(path, lam)
    print("=" * 70)
    print(f"lambda = {lam:.2f}    T = {out['T']}")
    print(f"  mu (xr, xb)        = {fmt(out['mu'])}")
    print(f"  Sigma_rr (resid)   =\n{fmt(out['Sigma_rr'])}")
    print(f"  B (asset x state)  =\n{fmt(out['B'])}    # cols: cape, spr, y_1")
    print(f"  R^2 (xr, xb)       = {fmt(out['r2'])}")
    print(f"  SR_static (resid)  = {out['SR_static_resid']:.4f}")
    print(f"  SR_static (full)   = {out['SR_static_full']:.4f}")
    print(f"  SR_dyn             = {out['SR_dyn']:.4f}")
    print(f"  mean SR_cond       = {out['SR_cond_mean']:.4f}")
    print(f"  median SR_cond     = {out['SR_cond_p50']:.4f}")
    print(f"  p95 SR_cond        = {out['SR_cond_p95']:.4f}")
    print(f"  Expansion factor   = SR_dyn / SR_static_resid = {out['SR_dyn']/out['SR_static_resid']:.3f}")
    print(f"  Expansion (full)   = SR_dyn / SR_static_full  = {out['SR_dyn']/out['SR_static_full']:.3f}")
