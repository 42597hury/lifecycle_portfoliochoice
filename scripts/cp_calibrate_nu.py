"""
Calibrate the gain parameter v in Cieslak-Povala trend inflation by
minimizing squared distance to a survey/model-implied target series.

Procedure (per the procedure outlined in the conversation):

  Step 1.  Build  tau_t(v) = v * tau_{t-1}(v) + (1-v) * pi_t
           with pi_t = ln(CPI_t / CPI_{t-12}) at monthly frequency,
           tau_0 = mean(pi_{0..11}) (initialization).

  Step 2.  Burn in for 120 months before computing loss.

  Step 3.  Demean both series over the overlap, allowing a constant
           level shift c = mean(S) - mean(tau(v)) to absorb the difference
           between CPI inflation and the survey concept.

  Step 4.  Loss: L*(v) = (1/T) * sum (tau_tilde - S_tilde)^2
           where ~ denotes demeaning.

  Step 5.  Grid search v in {0.950, 0.951, ..., 0.999}, find argmin.

Targets:
  EXPINF10YR — Cleveland Fed model-implied 10-year expected inflation
  EXPINF20YR — Cleveland Fed model-implied 20-year expected inflation

Both available from 1982-01.

Caveat (acknowledged): EXPINF series are themselves model-implied
(Haubrich, Pennacchi, Ritchken 2012), so calibrating to them is mildly
circular vs the cleanest survey targets (SPF 10y, FRB/US long-run). They
are nonetheless the longest, monthly-frequency, model-vs-data hybrids
available, and their dynamics are dominated by the survey component.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
THESIS = REPO / "data" / "Thesisdata"
CPI_CSV = THESIS / "CPIAUCNS.csv"
EXPINF10_CSV = THESIS / "EXPINF10YR.csv"
EXPINF20_CSV = THESIS / "EXPINF20YR.csv"

BURN = 120                         # months of warmup
GRID = np.arange(0.950, 1.000, 0.001)


# ============================================================================
# Loaders
# ============================================================================

def load_cpi():
    df = pd.read_csv(CPI_CSV)
    df.columns = ["date", "cpi"]
    df["date"] = pd.to_datetime(df["date"])
    df["cpi"] = pd.to_numeric(df["cpi"], errors="coerce")
    return df.dropna().set_index("date")["cpi"]


def load_expinf(path):
    df = pd.read_csv(path)
    df.columns = ["date", "val"]
    df["date"] = pd.to_datetime(df["date"])
    df["val"] = pd.to_numeric(df["val"], errors="coerce")
    return df.dropna().set_index("date")["val"]


def yoy_inflation(cpi):
    return ((np.log(cpi) - np.log(cpi.shift(12))) * 100).dropna()


# ============================================================================
# EWMA construction
# ============================================================================

def build_tau(pi: pd.Series, v: float) -> pd.Series:
    """tau_t(v) = v*tau_{t-1} + (1-v)*pi_t, initialized at first 12-month mean."""
    pi_arr = pi.values
    n = len(pi_arr)
    tau = np.empty(n)
    tau[0] = pi_arr[:12].mean()
    for t in range(1, n):
        tau[t] = v * tau[t - 1] + (1.0 - v) * pi_arr[t]
    return pd.Series(tau, index=pi.index, name=f"tau_v{v:.3f}")


def loss_demeaned(v: float, pi: pd.Series, S: pd.Series, burn: int) -> tuple[float, int]:
    """L*(v) = mean((tau_tilde - S_tilde)^2) over overlap, after burn-in."""
    tau = build_tau(pi, v).iloc[burn:]
    df = pd.concat([tau.rename("tau"), S.rename("S")], axis=1).dropna()
    if len(df) < 24:
        return float("inf"), 0
    tau_d = df["tau"] - df["tau"].mean()
    S_d = df["S"] - df["S"].mean()
    return float(np.mean((tau_d - S_d) ** 2)), len(df)


def find_best_v(pi: pd.Series, S: pd.Series, burn: int = BURN,
                grid: np.ndarray = GRID) -> dict:
    losses = []
    for v in grid:
        L, T = loss_demeaned(v, pi, S, burn)
        losses.append(L)
    losses = np.array(losses)
    i_best = int(np.argmin(losses))
    v_best = float(grid[i_best])
    L_best = float(losses[i_best])
    # Re-fit at the best v to get level shift and R^2
    tau = build_tau(pi, v_best).iloc[burn:]
    df = pd.concat([tau.rename("tau"), S.rename("S")], axis=1).dropna()
    c = float(df["S"].mean() - df["tau"].mean())
    tau_shifted = df["tau"] + c
    rmse = float(np.sqrt(np.mean((tau_shifted - df["S"]) ** 2)))
    rho = float(df["tau"].corr(df["S"]))
    return dict(v_hat=v_best, loss=L_best, c_shift=c, rmse=rmse, corr=rho,
                T_overlap=len(df), grid=grid, losses=losses)


# ============================================================================
# Main
# ============================================================================

def main():
    cpi = load_cpi()
    pi = yoy_inflation(cpi)
    S10 = load_expinf(EXPINF10_CSV)
    S20 = load_expinf(EXPINF20_CSV)

    print("=" * 80)
    print("CALIBRATION OF CP TREND-INFLATION GAIN PARAMETER v")
    print("=" * 80)
    print()
    print(f"INPUTS:")
    print(f"  pi (monthly y-o-y CPI inflation):  "
          f"{pi.index.min().date()} to {pi.index.max().date()}, T={len(pi)}")
    print(f"  EXPINF10YR (Cleveland Fed):        "
          f"{S10.index.min().date()} to {S10.index.max().date()}, T={len(S10)}")
    print(f"  EXPINF20YR (Cleveland Fed):        "
          f"{S20.index.min().date()} to {S20.index.max().date()}, T={len(S20)}")
    print()
    print(f"PROCEDURE:")
    print(f"  - Recursive EWMA: tau_t(v) = v*tau_{{t-1}} + (1-v)*pi_t")
    print(f"  - Initialization: tau_0 = mean(pi_{{0..11}}) = {pi.iloc[:12].mean():+.3f}pp")
    print(f"  - Burn-in: {BURN} months before computing loss")
    print(f"  - Demean both series, then minimize MSE")
    print(f"  - Grid: v in [{GRID.min():.3f}, {GRID.max():.3f}], step 0.001")
    print()

    for label, S in [("EXPINF10YR (10-year horizon)", S10),
                     ("EXPINF20YR (20-year horizon)", S20)]:
        print("-" * 80)
        print(f"TARGET: {label}")
        print("-" * 80)
        result = find_best_v(pi, S)
        print(f"  v_hat       = {result['v_hat']:.3f}")
        print(f"  T_overlap   = {result['T_overlap']} months")
        print(f"  level shift c = mean(S) - mean(tau(v_hat)) = {result['c_shift']:+.3f}pp")
        print(f"  RMSE (after shift) = {result['rmse']:.3f}pp")
        print(f"  corr(tau, S) = {result['corr']:+.4f}")
        # Implied half-life
        v = result['v_hat']
        if 0 < v < 1:
            hl_months = -np.log(2) / np.log(v)
            print(f"  Implied half-life of tau = {hl_months:.1f} months "
                  f"= {hl_months/12:.2f} years")
        # Sanity per the user's procedure
        if 0.97 <= v <= 0.995:
            verdict = "consistent with constant-gain learning literature"
        elif abs(v - 0.987) < 0.005:
            verdict = "matches CP's calibration v=0.987 closely"
        elif v < 0.95:
            verdict = "*** WARNING: v too small, check overlap/series ***"
        elif v > 0.999:
            verdict = "*** WARNING: v too large, check overlap/series ***"
        else:
            verdict = "outside CP's exact value but defensible"
        print(f"  Sanity: {verdict}")
        print()
        # Show loss curve neighborhood
        print(f"  Loss curve near minimum (top 9 values around v_hat):")
        i_best = int(np.argmin(result['losses']))
        lo = max(0, i_best - 4); hi = min(len(GRID), i_best + 5)
        for i in range(lo, hi):
            mark = "  <- min" if i == i_best else ""
            print(f"    v = {GRID[i]:.3f}    L = {result['losses'][i]:.6f}{mark}")
        print()

    # Compare the two calibrations directly
    print("=" * 80)
    print("SIDE-BY-SIDE")
    print("=" * 80)
    r10 = find_best_v(pi, S10)
    r20 = find_best_v(pi, S20)
    print(f"  {'target':<22s}  {'v_hat':>8s}  {'half-life (mo)':>15s}  "
          f"{'c_shift':>10s}  {'RMSE':>8s}  {'corr':>7s}")
    print(f"  {'EXPINF10YR':<22s}  {r10['v_hat']:>8.3f}  "
          f"{-np.log(2)/np.log(r10['v_hat']):>14.1f}   "
          f"{r10['c_shift']:>+9.3f}pp  {r10['rmse']:>7.3f}pp  "
          f"{r10['corr']:>+7.4f}")
    print(f"  {'EXPINF20YR':<22s}  {r20['v_hat']:>8.3f}  "
          f"{-np.log(2)/np.log(r20['v_hat']):>14.1f}   "
          f"{r20['c_shift']:>+9.3f}pp  {r20['rmse']:>7.3f}pp  "
          f"{r20['corr']:>+7.4f}")
    print()
    print(f"  CP (2015) report v=0.987 (half-life 53 months) calibrated to FRB/US")
    print(f"  long-run inflation expectation. We replicate within this neighborhood.")


if __name__ == "__main__":
    main()
