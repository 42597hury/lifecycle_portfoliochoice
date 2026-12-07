"""Produce a tidy table of every VAR coefficient with point estimate and
90% bootstrap percentile interval, as input to figures/tables/var_estimates.py.

Reads:
  data/bootstrap_conditional/var_bootstrap_draws.csv  (headline: B=500, conditional AR(1))
  data/bootstrap_conditional/var_bootstrap_point.csv  (point estimates)
  data/bootstrap/var_bootstrap_draws.csv              (robustness: B=1000, refit AR(1))
  data/bootstrap/var_bootstrap_point.csv

Writes:
  data/bootstrap_conditional/var_coefficients_with_intervals.csv
  data/bootstrap/var_coefficients_with_intervals.csv

Each output CSV has one row per (lambda, coefficient) and the columns:
  lambda_val      lambda value (0.0, 0.5, 1.0)
  group           Phi | z_bar | Omega | derived
  coefficient     human-readable coefficient name, e.g., "Phi_xb_spr"
  equation        equation/row variable name (cape, spr, y_1, xr, xb), where applicable
  regressor       regressor/column variable name (cape, spr, y_1), where applicable
  point_estimate  production point estimate (computed at identity resample,
                  conditional AR(1) -- this is what the agent should use for
                  the table cell point estimate regardless of which bootstrap
                  mode is being summarised; the point estimate is invariant to
                  bootstrap mode)
  boot_mean       mean of the bootstrap distribution across the B draws
  boot_sd         standard deviation of the bootstrap distribution (the
                  bootstrap standard error)
  p05             5th percentile of the bootstrap distribution
  p50             50th percentile (median) of the bootstrap distribution
  p95             95th percentile of the bootstrap distribution
  n_used          number of bootstrap draws with a non-failed final VAR

Run:
  python analysis/var_coefficients_with_intervals.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]

VAR_NAMES = ("cape", "spr", "y_1", "xr", "xb")        # equation row names
STATE_NAMES = ("cape", "spr", "y_1")                   # regressor column names

PHI_FIELDS = [
    (f"Phi_{eqn.replace('_','')}_{state.replace('_','')}", eqn, state)
    for eqn in VAR_NAMES for state in STATE_NAMES
]
Z_BAR_FIELDS = [(f"z_bar_{name.replace('_','')}", name, None) for name in VAR_NAMES]
OMEGA_FIELDS = [
    (f"Omega_{ni.replace('_','')}_{nj.replace('_','')}", ni, nj)
    for i, ni in enumerate(VAR_NAMES)
    for j, nj in enumerate(VAR_NAMES)
    if i <= j
]
DERIVED_FIELDS = [
    ("E_spr", None, None), ("sd_spr", None, None),
    ("E_xb", None, None), ("sd_xb", None, None), ("Sharpe_xb", None, None),
    ("E_xr", None, None), ("sd_xr", None, None), ("Sharpe_xr", None, None),
    ("spr_halflife", None, None), ("state_max_eig", None, None),
    ("sd_v_xb", None, None), ("corr_vxr_vxb", None, None), ("corr_vy10_vxb", None, None),
]

GROUPS: dict[str, list[tuple[str, str | None, str | None]]] = {
    "Phi": PHI_FIELDS,
    "z_bar": Z_BAR_FIELDS,
    "Omega": OMEGA_FIELDS,
    "derived": DERIVED_FIELDS,
}


def summarise(draws_path: Path, point_path: Path) -> pd.DataFrame:
    draws = pd.read_csv(draws_path)
    point = pd.read_csv(point_path)

    rows: list[dict] = []
    for lam in sorted(draws["lambda_val"].unique()):
        sub = draws[(draws["lambda_val"] == lam) & (draws["final_var_failed"] == 0)]
        n_used = len(sub)
        point_row = point[point["lambda_val"] == lam]

        for group, fields in GROUPS.items():
            for coef, eqn, regr in fields:
                if coef not in sub.columns:
                    continue
                vals = sub[coef].to_numpy(dtype=float)
                vals = vals[np.isfinite(vals)]
                if len(vals) == 0:
                    boot_mean = boot_sd = p05 = p50 = p95 = float("nan")
                else:
                    boot_mean = float(np.mean(vals))
                    boot_sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")
                    p05 = float(np.percentile(vals, 5))
                    p50 = float(np.percentile(vals, 50))
                    p95 = float(np.percentile(vals, 95))

                point_val = float("nan")
                if coef in point_row.columns and len(point_row):
                    raw = point_row[coef].iloc[0]
                    if np.isfinite(raw):
                        point_val = float(raw)

                rows.append({
                    "lambda_val": float(lam),
                    "group": group,
                    "coefficient": coef,
                    "equation": eqn if eqn is not None else "",
                    "regressor": regr if regr is not None else "",
                    "point_estimate": point_val,
                    "boot_mean": boot_mean,
                    "boot_sd": boot_sd,
                    "p05": p05,
                    "p50": p50,
                    "p95": p95,
                    "n_used": int(n_used),
                })

    return pd.DataFrame(rows)


def main() -> None:
    for run_label, run_dir in [
        ("conditional (B=1000, headline)", REPO / "data" / "bootstrap_conditional"),
        ("refit (B=1000, robustness)", REPO / "data" / "bootstrap"),
    ]:
        draws = run_dir / "var_bootstrap_draws.csv"
        point = run_dir / "var_bootstrap_point.csv"
        if not draws.exists() or not point.exists():
            print(f"[skip] {run_label}: missing draws or point file in {run_dir}")
            continue

        out = summarise(draws, point)
        out_path = run_dir / "var_coefficients_with_intervals.csv"
        out.to_csv(out_path, index=False)
        print(f"[ok] {run_label}: wrote {out_path}  ({len(out)} rows)")

        n_lam = out["lambda_val"].nunique()
        n_coef = out["coefficient"].nunique()
        print(f"     {n_lam} lambdas x {n_coef} coefficients")


if __name__ == "__main__":
    main()
