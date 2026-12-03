"""
AR(1) inflation forecast diagnostic.

Tests how well AR(1) — pi_{t+1} = a + b*pi_t + eps — forecasts annual US
log inflation, both in-sample and out-of-sample, against natural baselines:
  - random walk     pi_{t+1} = pi_t + eps
  - constant mean   pi_{t+1} = mu_pi + eps  (i.e., AR(1) with b=0)
  - rolling AR(1)   AR(1) refit each year on past 30 years (Hamilton et al.)

Also checks long-horizon (n=20) cumulative forecast accuracy by comparing
the static-AR(1) forecast at t against the realized 20-year average inflation
over [t+1, t+20].
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
THESIS = DATA / "Thesisdata"
sys.path.insert(0, str(DATA))
from inflation_expectations import cumulative_ar1_static, cumulative_ar1_rolling

CHAP26_XLSX = THESIS / "chapt26 (2).xlsx"
N_BOND = 20


def load_inflation():
    raw = pd.read_excel(CHAP26_XLSX, sheet_name="Data", header=None, skiprows=8)
    raw.columns = ["year", "P", "D", "E", "R", "RLONG", "CPI"] + [
        f"col{i}" for i in range(7, raw.shape[1])
    ]
    df = raw[["year", "CPI"]].dropna(subset=["year"])
    df["year"] = df["year"].astype(int)
    df["CPI"] = pd.to_numeric(df["CPI"], errors="coerce")
    df = df.set_index("year").sort_index()
    df["pi"] = np.log(df["CPI"] / df["CPI"].shift(1))
    return df["pi"].dropna()


def fit_ar1(pi):
    pi_t = pi.values[:-1]; pi_t1 = pi.values[1:]
    var = np.var(pi_t, ddof=1)
    b = float(np.cov(pi_t1, pi_t)[0, 1] / var)
    a = float(pi_t1.mean() - b * pi_t.mean())
    sigma = float(np.std(pi_t1 - a - b * pi_t, ddof=1))
    mu = a / (1 - b)
    half_life = -np.log(2) / np.log(abs(b)) if 0 < abs(b) < 1 else float("inf")
    R2 = 1 - np.var(pi_t1 - a - b * pi_t, ddof=1) / np.var(pi_t1, ddof=1)
    return dict(a=a, b=b, sigma=sigma, mu=mu, half_life=half_life, R2=R2)


def ljung_box(resid, lags=10):
    n = len(resid)
    rho = []
    for k in range(1, lags + 1):
        num = np.sum((resid[:-k] - resid.mean()) * (resid[k:] - resid.mean()))
        den = np.sum((resid - resid.mean()) ** 2)
        rho.append(num / den)
    rho = np.array(rho)
    Q = n * (n + 2) * np.sum(rho ** 2 / (n - np.arange(1, lags + 1)))
    return Q, rho


def rmse_scale(errs):
    return float(np.sqrt(np.mean(errs ** 2)))


def main():
    pi = load_inflation()
    print("=" * 78)
    print("AR(1) INFLATION FORECAST DIAGNOSTIC")
    print(f"Sample: {pi.index.min()}-{pi.index.max()},  T={len(pi)}")
    print("=" * 78)
    print()
    print(f"Unconditional moments:")
    print(f"  E[pi]   = {pi.mean()*100:+.3f}pp")
    print(f"  std(pi) = {pi.std()*100:.3f}pp")
    print(f"  min/max = {pi.min()*100:+.2f}pp / {pi.max()*100:+.2f}pp")
    print()

    # --- 1. Full-sample AR(1) fit -----------------------------------------
    fit_full = fit_ar1(pi)
    print("Full-sample AR(1):  pi_{t+1} = a + b*pi_t + eps")
    print(f"  a            = {fit_full['a']*100:+.4f}pp")
    print(f"  b            = {fit_full['b']:+.4f}     (persistence)")
    print(f"  sigma_eps    = {fit_full['sigma']*100:.3f}pp")
    print(f"  mu_pi        = {fit_full['mu']*100:+.3f}pp  (long-run mean)")
    print(f"  half-life    = {fit_full['half_life']:.2f} years")
    print(f"  R^2          = {fit_full['R2']:.4f}")
    print()

    # --- 2. AR(1) shrinkage factor for cumulative-n forecast --------------
    b = fit_full['b']
    print(f"Shrinkage S(b, n) = (1/n)*b*(1-b^n)/(1-b) -- weight of (pi_t - mu) in cumulative-n forecast:")
    print(f"  {'n':>3s}  {'S(b,n)':>9s}")
    for n in [1, 2, 5, 10, 20, 50]:
        if abs(1 - b) > 1e-9:
            S = (1.0 / n) * b * (1 - b ** n) / (1 - b)
        else:
            S = 1.0
        print(f"  {n:>3d}  {S:>9.4f}")
    print(f"  -> for n={N_BOND}, the 20-year forecast loads "
          f"{(1.0/N_BOND)*b*(1-b**N_BOND)/(1-b)*100:.2f}% on (pi_t - mu).")
    print()

    # --- 3. In-sample residual check (autocorrelation) ---------------------
    resid_in = pi.values[1:] - fit_full['a'] - fit_full['b'] * pi.values[:-1]
    Q, rho = ljung_box(resid_in, lags=5)
    print(f"In-sample residual autocorrelation (rho_k) for k=1..5:  "
          f"{['{:+.3f}'.format(r) for r in rho]}")
    print(f"  Ljung-Box Q(5) = {Q:.2f} "
          f"(chi-sq 5dof crit ~ 11.07; reject white noise if Q > 11)")
    print()

    # --- 4. Out-of-sample 1-step forecast comparison ----------------------
    print("Out-of-sample 1-step forecast (rolling 30y window):")
    pi_v = pi.values; yrs = pi.index.values
    err_ar1 = []; err_rw = []; err_const = []
    err_rolling = []
    for i in range(30, len(pi_v)):
        train = pi_v[i - 30:i]
        x = train[:-1]; y = train[1:]
        var_x = np.var(x, ddof=1)
        b_t = float(np.cov(y, x, ddof=1)[0, 1] / var_x)
        a_t = float(y.mean() - b_t * x.mean())
        # Forecasts at t for pi_{t+1}, where t = yrs[i-1]
        pi_t = pi_v[i - 1]
        pi_actual = pi_v[i]
        f_ar1 = a_t + b_t * pi_t
        f_rw = pi_t
        f_const = train.mean()
        err_ar1.append(pi_actual - f_ar1)
        err_rw.append(pi_actual - f_rw)
        err_const.append(pi_actual - f_const)
        # Rolling AR(1) (Hamilton et al.) is the same as our `f_ar1` here
        err_rolling.append(err_ar1[-1])

    err_ar1 = np.array(err_ar1)
    err_rw = np.array(err_rw)
    err_const = np.array(err_const)
    print(f"  T_oos     = {len(err_ar1)}")
    print(f"  RMSE AR(1)(rolling 30y)  = {rmse_scale(err_ar1)*100:.3f}pp")
    print(f"  RMSE Random Walk         = {rmse_scale(err_rw)*100:.3f}pp")
    print(f"  RMSE Constant (mean)     = {rmse_scale(err_const)*100:.3f}pp")
    print(f"  std(pi)                  = {pi.std()*100:.3f}pp")
    rmse_ratio = rmse_scale(err_ar1) / rmse_scale(err_rw)
    print(f"  AR(1)/RW ratio           = {rmse_ratio:.3f}  "
          f"(< 1 means AR(1) beats RW)")
    rmse_ratio_const = rmse_scale(err_ar1) / rmse_scale(err_const)
    print(f"  AR(1)/Const ratio        = {rmse_ratio_const:.3f}  "
          f"(< 1 means AR(1) beats constant)")
    print()

    # --- 5. Sub-sample stability ------------------------------------------
    print("Sub-sample stability of AR(1):")
    splits = [(1872, 1950), (1950, 2011), (1872, 2011), (1920, 2011)]
    print(f"  {'sample':<14s}  {'T':>4s}  {'b':>9s}  {'mu_pi':>9s}  "
          f"{'sigma':>9s}  {'R^2':>6s}")
    for lo, hi in splits:
        sub = pi.loc[lo:hi].dropna()
        if len(sub) < 10: continue
        f = fit_ar1(sub)
        print(f"  {lo}-{hi}    {len(sub):>4d}  {f['b']:>+9.4f}  "
              f"{f['mu']*100:>+8.3f}pp  {f['sigma']*100:>8.3f}pp  {f['R2']:>6.3f}")
    print()

    # --- 6. Long-horizon (n=20) cumulative forecast accuracy --------------
    print(f"Long-horizon n={N_BOND} cumulative forecast accuracy:")
    print(f"  Compare static-AR(1) forecast E_t[pi_bar_n] at t to realized")
    print(f"  geometric-average inflation over [t+1, t+{N_BOND}] for years where data permits.")
    E_pi_n = cumulative_ar1_static(pi, n=N_BOND)
    pi_v2 = pi.values; yrs2 = pi.index.values
    realized_avg = pd.Series(np.nan, index=pi.index)
    for i, yr in enumerate(yrs2):
        end_idx = i + N_BOND
        if end_idx >= len(pi_v2): break
        realized_avg.loc[yr] = float(np.mean(pi_v2[i + 1:end_idx + 1]))
    valid = pd.concat([E_pi_n.rename("forecast"),
                       realized_avg.rename("realized")], axis=1).dropna()
    fcst_err = valid["realized"] - valid["forecast"]
    print(f"  T_valid           = {len(valid)}")
    print(f"  forecast mean     = {valid['forecast'].mean()*100:+.3f}pp")
    print(f"  realized   mean   = {valid['realized'].mean()*100:+.3f}pp  "
          f"(forecast bias: {(valid['forecast'].mean() - valid['realized'].mean())*100:+.3f}pp)")
    print(f"  forecast std      = {valid['forecast'].std()*100:.3f}pp")
    print(f"  realized   std    = {valid['realized'].std()*100:.3f}pp")
    print(f"  RMSE              = {rmse_scale(fcst_err.values)*100:.3f}pp")
    print(f"  MAE               = {fcst_err.abs().mean()*100:.3f}pp")
    print(f"  corr(fcst, realized) = {valid['forecast'].corr(valid['realized']):+.3f}")
    print()
    print(f"  Constant-mean baseline (predict mu_pi every period) for n={N_BOND}:")
    err_const_n = valid["realized"] - fit_full['mu']
    print(f"  RMSE (const)      = {rmse_scale(err_const_n.values)*100:.3f}pp")
    print(f"  AR(1)/Const ratio = {rmse_scale(fcst_err.values)/rmse_scale(err_const_n.values):.3f}")
    print()
    # Sample of forecasts vs realized
    print("  Sample (every ~10 years):")
    print(f"  {'year':>6s}  {'forecast(pp)':>13s}  {'realized(pp)':>13s}  {'error(pp)':>10s}")
    show = valid.iloc[::max(1, len(valid)//10)]
    for yr in show.index:
        f = valid.loc[yr, "forecast"] * 100
        r = valid.loc[yr, "realized"] * 100
        e = r - f
        print(f"  {yr:>6d}  {f:>+12.3f}   {r:>+12.3f}   {e:>+9.3f}")
    print()

    # --- 7. Summary ----------------------------------------------------
    print("=" * 78)
    print("VERDICT")
    print("=" * 78)
    print(f"  In-sample R^2 = {fit_full['R2']:.3f}: AR(1) explains "
          f"{fit_full['R2']*100:.0f}% of pi_{{t+1}} variance from pi_t alone.")
    print(f"  Out-of-sample 1-step: AR(1) RMSE = {rmse_scale(err_ar1)*100:.2f}pp,")
    print(f"    {(1-rmse_ratio_const)*100:+.1f}% improvement over constant-mean baseline.")
    print(f"  Long-horizon n={N_BOND}: AR(1) cumulative-n RMSE = "
          f"{rmse_scale(fcst_err.values)*100:.2f}pp,")
    print(f"    {(1-rmse_scale(fcst_err.values)/rmse_scale(err_const_n.values))*100:+.1f}% improvement over constant baseline.")
    print(f"    The shrinkage factor S(b, {N_BOND}) ~ "
          f"{(1.0/N_BOND)*b*(1-b**N_BOND)/(1-b):.3f} explains why these are similar:")
    print(f"    the cumulative-n forecast is ~{(1-(1.0/N_BOND)*b*(1-b**N_BOND)/(1-b))*100:.0f}% "
          f"long-run mean and only ~{(1.0/N_BOND)*b*(1-b**N_BOND)/(1-b)*100:.0f}% current pi.")


if __name__ == "__main__":
    main()
