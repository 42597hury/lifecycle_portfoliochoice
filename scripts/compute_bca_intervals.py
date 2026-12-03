"""Bias-corrected accelerated (BCa) intervals (Efron 1987) on top of the
bootstrap output.

BCa replaces the raw percentile quantiles (p05, p95) with bias-corrected and
acceleration-adjusted quantiles. It addresses two finite-sample distortions:

  * Median bias: the bootstrap distribution can be systematically off-centre
    relative to the point estimate (in this pipeline, the block-boundary
    attenuation in persistence coefficients).
  * Skewness: the bootstrap distribution can be asymmetric (in this pipeline,
    e.g. Phi_xb_spr is heavily right-skewed).

For statistic theta:

  z_0 = Phi^{-1}( P(theta_b* < theta_hat) )        (bias correction)
  a   = jackknife acceleration (Efron 1987 eq. 6.6)
  alpha_lo = Phi( z_0 + (z_0 + z_alpha)   / (1 - a (z_0 + z_alpha))   )
  alpha_hi = Phi( z_0 + (z_0 + z_1-alpha) / (1 - a (z_0 + z_1-alpha)) )

  BCa interval = empirical (alpha_lo, alpha_hi) quantiles of the bootstrap
                 distribution.

When z_0 = 0 and a = 0, BCa reduces to the percentile interval.

Acceleration is computed from a donor-year jackknife: leave-one-out estimates
of theta over the 92 donor years, then a = (sum cubed deviations) / (6 *
sum-squared-deviations^{3/2}).

Outputs the same long-format CSV as compute_var_coefficients_with_intervals.py
plus four new columns: bca_p05, bca_p95, bias_z0, accel_a.

Run:
  python scripts/compute_bca_intervals.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from lifecycle.bootstrap.donor_panel import build_donor_panel
from lifecycle.bootstrap.pipeline import (
    iteration_to_row,
    run_iteration,
)


def _jackknife_thetas(donor, coefficient_columns: list[str]) -> dict[float, dict[str, np.ndarray]]:
    """Run leave-one-out donor-year jackknife and return jackknife estimates
    for every (lambda, coefficient) pair.

    Returns dict[lambda][coefficient] -> array of length T.
    """
    arrs = donor.as_arrays()
    T = donor.T
    lambdas = (0.0, 0.5, 1.0)
    out: dict[float, dict[str, list[float]]] = {lam: {c: [] for c in coefficient_columns} for lam in lambdas}

    for i in range(T):
        keep = np.array([k for k in range(T) if k != i], dtype=np.int64)
        sub_arrs = {k: v[keep] for k, v in arrs.items()}
        result = run_iteration(
            donor_arrays=sub_arrs,
            idx=np.arange(len(keep)),
            lambdas=lambdas,
            inflation_mode="conditional",
            production_ar1=donor.production_ar1,
            draw_id=-1,
        )
        for lam in lambdas:
            row = iteration_to_row(result, lam)
            for c in coefficient_columns:
                v = row.get(c, float("nan"))
                out[lam][c].append(float(v))

    return {lam: {c: np.array(vals, dtype=float) for c, vals in d.items()} for lam, d in out.items()}


def _bca_quantile(p: float, z0: float, a: float) -> float:
    """Adjusted percentile alpha for BCa, given target nominal p in (0,1)."""
    z_p = stats.norm.ppf(p)
    num = z0 + z_p
    den = 1.0 - a * (z0 + z_p)
    if abs(den) < 1e-12:
        return p
    return float(stats.norm.cdf(z0 + num / den))


def compute_bca(
    draws: pd.DataFrame,
    point: pd.DataFrame,
    jackknife: dict[float, dict[str, np.ndarray]],
    coefficients: list[str],
) -> pd.DataFrame:
    rows: list[dict] = []
    for lam in sorted(draws["lambda_val"].unique()):
        sub = draws[(draws["lambda_val"] == lam) & (draws["final_var_failed"] == 0)]
        point_row = point[point["lambda_val"] == lam]
        jk = jackknife.get(lam, {})

        for coef in coefficients:
            vals = sub[coef].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals) < 50:
                rows.append({"lambda_val": float(lam), "coefficient": coef,
                             "bca_p05": float("nan"), "bca_p95": float("nan"),
                             "bias_z0": float("nan"), "accel_a": float("nan")})
                continue

            if coef in point_row.columns and len(point_row):
                theta_hat = float(point_row[coef].iloc[0])
            else:
                theta_hat = float(np.median(vals))

            # bias correction z_0
            frac_below = float(np.mean(vals < theta_hat))
            frac_below = min(max(frac_below, 1e-9), 1.0 - 1e-9)
            z0 = float(stats.norm.ppf(frac_below))

            # acceleration a from donor-year jackknife
            jk_vals = jk.get(coef, np.array([]))
            jk_vals = jk_vals[np.isfinite(jk_vals)]
            if len(jk_vals) < 5 or np.std(jk_vals) < 1e-15:
                a = 0.0
            else:
                jk_mean = float(np.mean(jk_vals))
                num = float(np.sum((jk_mean - jk_vals) ** 3))
                den = 6.0 * float(np.sum((jk_mean - jk_vals) ** 2)) ** 1.5
                a = num / den if abs(den) > 1e-12 else 0.0

            alpha_lo = _bca_quantile(0.05, z0, a)
            alpha_hi = _bca_quantile(0.95, z0, a)
            bca_p05 = float(np.percentile(vals, 100.0 * alpha_lo))
            bca_p95 = float(np.percentile(vals, 100.0 * alpha_hi))

            rows.append({
                "lambda_val": float(lam),
                "coefficient": coef,
                "bca_p05": bca_p05,
                "bca_p95": bca_p95,
                "bias_z0": z0,
                "accel_a": a,
            })

    return pd.DataFrame(rows)


def main() -> None:
    headline_dir = REPO / "data" / "bootstrap_conditional"
    draws = pd.read_csv(headline_dir / "var_bootstrap_draws.csv")
    point = pd.read_csv(headline_dir / "var_bootstrap_point.csv")

    interesting_cols = [c for c in draws.columns
                        if c.startswith("Phi_") and "_R_" not in c]
    interesting_cols += [c for c in draws.columns if c.startswith("z_bar_") and not c.startswith("z_bar_R")]
    interesting_cols += [c for c in draws.columns if c.startswith("Omega_")]
    interesting_cols += ["E_xb", "sd_xb", "Sharpe_xb",
                         "E_xr", "sd_xr", "Sharpe_xr",
                         "E_spr", "sd_spr",
                         "spr_halflife", "state_max_eig",
                         "sd_v_xb", "corr_vxr_vxb", "corr_vy10_vxb"]
    interesting_cols = sorted(set(c for c in interesting_cols if c in draws.columns))

    print(f"Running donor-year jackknife (92 leave-one-out runs)...")
    donor = build_donor_panel()
    jk = _jackknife_thetas(donor, interesting_cols)
    print(f"Jackknife done.")

    bca = compute_bca(draws, point, jk, interesting_cols)
    out_path = headline_dir / "var_coefficients_bca.csv"
    bca.to_csv(out_path, index=False)
    print(f"Wrote BCa intervals to {out_path}")
    print()

    pct = pd.read_csv(headline_dir / "var_coefficients_with_intervals.csv")
    merged = pct.merge(bca, on=["lambda_val", "coefficient"], how="left")

    # Show which coefficients have BCa intervals materially different from percentile
    merged["shift_p05"] = merged["bca_p05"] - merged["p05"]
    merged["shift_p95"] = merged["bca_p95"] - merged["p95"]
    merged["max_abs_shift"] = np.maximum(merged["shift_p05"].abs(), merged["shift_p95"].abs())
    merged["sd_ratio"] = merged["max_abs_shift"] / merged["boot_sd"].replace(0.0, np.nan)

    print("=== Coefficients with BCa - percentile shift > 0.25 * boot_sd ===")
    notable = merged[(merged["sd_ratio"] > 0.25) & merged["boot_sd"].gt(0)].sort_values("sd_ratio", ascending=False)
    print(notable[["lambda_val", "coefficient", "point_estimate", "p05", "p95", "bca_p05", "bca_p95", "boot_sd", "bias_z0", "accel_a"]].to_string(index=False))
    print()
    print(f"Total notable coefficients (any lambda): {len(notable)}")


if __name__ == "__main__":
    main()
