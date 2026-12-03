"""Run the lifecycle VAR bootstrap for the System 1 and System 2 ablation specifications.

The construction pipeline (donor panel resampling, inflation AR(1), proxy real
yields, two-variable construction VAR, EH yield, term-premium residual, and
per-lambda y_10/spr/xb/xr construction) is identical across systems. Only the
final-VAR estimation step differs:

  System 1: state = (y_1,),       returns = (xr, xb)     - columns (y_1, xr, xb)
  System 2: state = (spr, y_1),   returns = (xr, xb)     - columns (spr, y_1, xr, xb)
  Full:     state = (cape, spr, y_1), returns = (xr, xb) - columns (cape, spr, y_1, xr, xb)

For each draw and each lambda, this script builds the full 5-column Z matrix
once (using the existing bootstrap pipeline) and then subsets to each
system's columns, estimating the per-system restricted (or restricted_eh at
lambda=0) VAR.

Produces, per system:
    data/bootstrap_conditional_system{1,2}/var_bootstrap_draws.csv
    data/bootstrap_conditional_system{1,2}/var_bootstrap_point.csv
    data/bootstrap_conditional_system{1,2}/var_coefficients_with_intervals.csv

Conditional inflation AR(1), B=1000, mean block length 8, seed 0.

Run:
    python scripts/run_bootstrap_ablation_systems.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from lifecycle.bootstrap.donor_panel import build_donor_panel
from lifecycle.bootstrap.pipeline import (
    N_BOND,
    compute_eh_real_long_yield_arr,
    estimate_construction_var,
    expected_average_inflation_arr,
    _per_lambda_block,
)
from lifecycle.bootstrap.stationary_block import (
    identity_indices,
    stationary_block_indices,
)

LAMBDAS: tuple[float, ...] = (0.0, 0.5, 1.0)
B_DEFAULT = 1000
ELL_MEAN_DEFAULT = 8.0
SEED_DEFAULT = 0


SYSTEM_SPECS: dict[str, dict] = {
    "system1": {
        "label": "System 1",
        "columns": ("y_1", "xr", "xb"),
        # Indices into the full 5-col Z (cape, spr, y_1, xr, xb)
        "full_cols_idx": (2, 3, 4),
        "state_indices": (0,),
        "return_indices": (1, 2),
        "xb_index": 2,
        "var_names": ("y1", "xr", "xb"),
        "state_names": ("y1",),
        "out_dir": REPO / "data" / "bootstrap_conditional_system1",
    },
    "system2": {
        "label": "System 2",
        "columns": ("spr", "y_1", "xr", "xb"),
        "full_cols_idx": (1, 2, 3, 4),
        "state_indices": (0, 1),
        "return_indices": (2, 3),
        "xb_index": 3,
        "var_names": ("spr", "y1", "xr", "xb"),
        "state_names": ("spr", "y1"),
        "out_dir": REPO / "data" / "bootstrap_conditional_system2",
    },
}


def _estimate_restricted_inmemory(Z, state_indices):
    n = Z.shape[1]
    z_bar = Z.mean(axis=0)
    Zt = Z - z_bar
    Y = Zt[1:, :]
    state_idx = np.asarray(state_indices, dtype=int)
    X = Zt[:-1, state_idx]
    coeffs, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
    Phi = np.zeros((n, n), dtype=float)
    for k, j in enumerate(state_idx):
        Phi[:, j] = coeffs[k, :]
    const = (np.eye(n) - Phi) @ z_bar
    resid = Y - X @ coeffs
    dof = Y.shape[0] - X.shape[1]
    if dof <= 0:
        raise ValueError("Insufficient observations")
    Omega = (resid.T @ resid) / dof
    return {"z_bar": z_bar, "Phi": Phi, "Omega": Omega, "const": const, "resid": resid, "Y": Y}


def _estimate_restricted_eh_inmemory(Z, state_indices, xb_index):
    n = Z.shape[1]
    z_bar = Z.mean(axis=0)
    z_bar[xb_index] = 0.0
    Zt = Z - z_bar
    Y = Zt[1:, :]
    state_idx = np.asarray(state_indices, dtype=int)
    X = Zt[:-1, state_idx]
    coeffs, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
    Phi = np.zeros((n, n), dtype=float)
    for k, j in enumerate(state_idx):
        Phi[:, j] = coeffs[k, :]
    Phi[xb_index, :] = 0.0
    const = (np.eye(n) - Phi) @ z_bar
    Y_hat = X @ coeffs
    Y_hat[:, xb_index] = 0.0
    resid = Y - Y_hat
    dof = Y.shape[0] - X.shape[1]
    if dof <= 0:
        raise ValueError("Insufficient observations")
    Omega = (resid.T @ resid) / dof
    return {"z_bar": z_bar, "Phi": Phi, "Omega": Omega, "const": const, "resid": resid, "Y": Y}


def _estimate_per_system(Z_full, lam, spec):
    Z_sys = Z_full[:, list(spec["full_cols_idx"])]
    if lam == 0.0:
        return _estimate_restricted_eh_inmemory(Z_sys, spec["state_indices"], spec["xb_index"])
    return _estimate_restricted_inmemory(Z_sys, spec["state_indices"])


def _per_system_coefficient_fields(spec):
    """Return ordered lists of (field_name, *idx) for Phi, z_bar, Omega entries."""
    var_names = spec["var_names"]
    state_names = spec["state_names"]
    phi_fields = []
    for i, eqn in enumerate(var_names):
        for j_pos, state in enumerate(state_names):
            phi_fields.append((f"Phi_{eqn}_{state}", i, j_pos))
    z_bar_fields = [(f"z_bar_{name}", i) for i, name in enumerate(var_names)]
    omega_fields = []
    for i, ni in enumerate(var_names):
        for j, nj in enumerate(var_names):
            if j < i:
                continue
            omega_fields.append((f"Omega_{ni}_{nj}", i, j))
    return phi_fields, z_bar_fields, omega_fields


def _iteration_row(spec, lam, draw_id, Z_full, fr_failed):
    phi_fields, z_bar_fields, omega_fields = _per_system_coefficient_fields(spec)
    base = {"draw_id": draw_id, "lambda_val": float(lam)}

    if fr_failed:
        for nm, _i, _j in phi_fields:
            base[nm] = float("nan")
        for nm, _i in z_bar_fields:
            base[nm] = float("nan")
        for nm, _i, _j in omega_fields:
            base[nm] = float("nan")
        base["state_max_eig"] = float("nan")
        base["Sharpe_xb"] = float("nan")
        base["Sharpe_xr"] = float("nan")
        base["E_xb"] = float("nan")
        base["E_xr"] = float("nan")
        base["sd_xb"] = float("nan")
        base["sd_xr"] = float("nan")
        base["E_spr"] = float("nan")
        base["sd_spr"] = float("nan")
        base["final_var_failed"] = 1
        return base

    try:
        fvar = _estimate_per_system(Z_full, lam, spec)
    except Exception:
        return _iteration_row(spec, lam, draw_id, Z_full, fr_failed=True)

    Phi = fvar["Phi"]
    z_bar = fvar["z_bar"]
    Omega = fvar["Omega"]

    Z_sys = Z_full[:, list(spec["full_cols_idx"])]
    n_vars = len(spec["var_names"])
    xb_idx = spec["xb_index"]
    xr_pos = spec["return_indices"][0]
    spr_pos = None
    if "spr" in spec["columns"]:
        spr_pos = spec["columns"].index("spr")

    for nm, i, j in phi_fields:
        base[nm] = float(Phi[i, j])
    for nm, i in z_bar_fields:
        base[nm] = float(z_bar[i])
    for nm, i, j in omega_fields:
        base[nm] = float(Omega[i, j])

    state_idx = list(spec["state_indices"])
    Phi_state = Phi[np.ix_(state_idx, state_idx)]
    eigvals = np.linalg.eigvals(Phi_state) if Phi_state.size > 0 else np.array([0.0])
    base["state_max_eig"] = float(np.max(np.abs(eigvals)))

    xb_col = Z_sys[:, xb_idx]
    xr_col = Z_sys[:, xr_pos]
    base["E_xb"] = float(np.mean(xb_col))
    base["E_xr"] = float(np.mean(xr_col))
    base["sd_xb"] = float(np.std(xb_col, ddof=1))
    base["sd_xr"] = float(np.std(xr_col, ddof=1))
    base["Sharpe_xb"] = (base["E_xb"] + 0.5 * base["sd_xb"] ** 2) / base["sd_xb"] if base["sd_xb"] > 0 else float("nan")
    base["Sharpe_xr"] = (base["E_xr"] + 0.5 * base["sd_xr"] ** 2) / base["sd_xr"] if base["sd_xr"] > 0 else float("nan")

    if spr_pos is not None:
        spr_col = Z_sys[:, spr_pos]
        base["E_spr"] = float(np.mean(spr_col))
        base["sd_spr"] = float(np.std(spr_col, ddof=1))
    else:
        base["E_spr"] = float("nan")
        base["sd_spr"] = float("nan")

    base["final_var_failed"] = 0
    return base


def _build_z_full(donor_arrays, idx, production_ar1):
    R = donor_arrays["R"][idx]
    RLONG = donor_arrays["RLONG"][idx]
    CAPE = donor_arrays["CAPE"][idx]
    pi_info = donor_arrays["pi_info"][idx]
    R_lag = donor_arrays["R_lag"][idx]
    RLONG_lag = donor_arrays["RLONG_lag"][idx]
    pi_info_lag = donor_arrays["pi_info_lag"][idx]
    log_stock_gross = donor_arrays["log_stock_gross"][idx]

    ar1 = {
        "intercept": float(production_ar1["intercept"]),
        "phi": float(production_ar1["phi"]),
        "mu": float(production_ar1["mu"]),
    }

    E_pi_1 = expected_average_inflation_arr(pi_info, ar1, 1)
    E_pi_n = expected_average_inflation_arr(pi_info, ar1, N_BOND)
    E_pi_1_lag = expected_average_inflation_arr(pi_info_lag, ar1, 1)
    E_pi_n_lag = expected_average_inflation_arr(pi_info_lag, ar1, N_BOND)
    y_1 = np.log1p(R / 100.0) - E_pi_1
    y_n_real = np.log1p(RLONG / 100.0) - E_pi_n
    spr_obs = y_n_real - y_1
    y_1_lag = np.log1p(R_lag / 100.0) - E_pi_1_lag
    y_n_real_lag = np.log1p(RLONG_lag / 100.0) - E_pi_n_lag
    spr_obs_lag = y_n_real_lag - y_1_lag

    cvar = estimate_construction_var(y_1, spr_obs)
    y_10_EH = compute_eh_real_long_yield_arr(y_1, spr_obs, cvar)
    TP_R = y_n_real - y_10_EH
    y_10_EH_lag = compute_eh_real_long_yield_arr(y_1_lag, spr_obs_lag, cvar)
    TP_R_lag = y_n_real_lag - y_10_EH_lag

    Z_per_lam = {}
    for lam in LAMBDAS:
        Z, _ = _per_lambda_block(
            lam, y_1, y_10_EH, TP_R, y_1_lag, y_10_EH_lag, TP_R_lag,
            pi_info, log_stock_gross, CAPE,
        )
        Z_per_lam[lam] = Z
    return Z_per_lam


def run_for_system(spec, donor, indices, point_idx):
    donor_arrays = donor.as_arrays()
    rows = []
    Z_point = _build_z_full(donor_arrays, point_idx, donor.production_ar1)
    for lam in LAMBDAS:
        rows.append(_iteration_row(spec, lam, -1, Z_point[lam], fr_failed=False))
    point_df = pd.DataFrame(rows)

    draw_rows = []
    for b, idx in enumerate(indices):
        Z_per_lam = _build_z_full(donor_arrays, idx, donor.production_ar1)
        for lam in LAMBDAS:
            draw_rows.append(_iteration_row(spec, lam, b, Z_per_lam[lam], fr_failed=False))
    draws_df = pd.DataFrame(draw_rows)
    return point_df, draws_df


def build_coefficient_table(point_df, draws_df, spec):
    """Long-format coefficient table compatible with the table-design agent's schema."""
    phi_fields, z_bar_fields, omega_fields = _per_system_coefficient_fields(spec)
    derived_fields = [
        "E_spr", "sd_spr", "E_xb", "sd_xb", "Sharpe_xb",
        "E_xr", "sd_xr", "Sharpe_xr", "state_max_eig",
    ]

    rows = []
    for lam in sorted(draws_df["lambda_val"].unique()):
        sub = draws_df[(draws_df["lambda_val"] == lam) & (draws_df["final_var_failed"] == 0)]
        point_row = point_df[point_df["lambda_val"] == lam]
        n_used = len(sub)

        def add_row(group, coef, eqn, regr):
            if coef not in sub.columns:
                return
            vals = sub[coef].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals) == 0:
                p = bm = bsd = q05 = q50 = q95 = float("nan")
            else:
                bm = float(np.mean(vals))
                bsd = float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")
                q05 = float(np.percentile(vals, 5))
                q50 = float(np.percentile(vals, 50))
                q95 = float(np.percentile(vals, 95))
            p_val = float(point_row[coef].iloc[0]) if coef in point_row.columns and len(point_row) and np.isfinite(point_row[coef].iloc[0]) else float("nan")
            rows.append({
                "lambda_val": float(lam),
                "group": group,
                "coefficient": coef,
                "equation": eqn,
                "regressor": regr,
                "point_estimate": p_val,
                "boot_mean": bm,
                "boot_sd": bsd,
                "p05": q05,
                "p50": q50,
                "p95": q95,
                "n_used": int(n_used),
            })

        for nm, i, _j in phi_fields:
            var_names = spec["var_names"]
            state_names = spec["state_names"]
            eqn = spec["columns"][i]
            regr = spec["columns"][list(spec["state_indices"])[_j]]
            add_row("Phi", nm, eqn, regr)
        for nm, i in z_bar_fields:
            eqn = spec["columns"][i]
            add_row("z_bar", nm, eqn, "")
        for nm, i, j in omega_fields:
            add_row("Omega", nm, spec["columns"][i], spec["columns"][j])
        for nm in derived_fields:
            add_row("derived", nm, "", "")

    return pd.DataFrame(rows)


def main(B: int = B_DEFAULT, ell_mean: float = ELL_MEAN_DEFAULT, seed: int = SEED_DEFAULT):
    donor = build_donor_panel()
    point_idx = identity_indices(donor.T)[0]
    indices = stationary_block_indices(T=donor.T, ell_mean=ell_mean, n_draws=B, seed=seed)
    print(f"Donor panel T={donor.T}, B={B}, ell_mean={ell_mean}, seed={seed}")
    print(f"Production AR(1): phi={donor.production_ar1['phi']:.4f}, mu={donor.production_ar1['mu'] * 100:.4f}%")
    print()

    for key, spec in SYSTEM_SPECS.items():
        print(f"=== {spec['label']} ({key}) ===")
        spec["out_dir"].mkdir(parents=True, exist_ok=True)
        point_df, draws_df = run_for_system(spec, donor, indices, point_idx)
        point_path = spec["out_dir"] / "var_bootstrap_point.csv"
        draws_path = spec["out_dir"] / "var_bootstrap_draws.csv"
        point_df.to_csv(point_path, index=False)
        draws_df.to_csv(draws_path, index=False)
        print(f"  Wrote point: {point_path}")
        print(f"  Wrote draws: {draws_path}  (n_failed = {(draws_df['final_var_failed']==1).sum()})")

        coef_table = build_coefficient_table(point_df, draws_df, spec)
        coef_path = spec["out_dir"] / "var_coefficients_with_intervals.csv"
        coef_table.to_csv(coef_path, index=False)
        print(f"  Wrote coefficients: {coef_path}  ({len(coef_table)} rows)")

        # Per-system point-estimate audit at identity (vs production CSV builder)
        if key == "system1":
            from lifecycle.var import build_real_system1_var_config
            builder = build_real_system1_var_config
        elif key == "system2":
            from lifecycle.var import build_real_system2_var_config
            builder = build_real_system2_var_config
        else:
            builder = None
        if builder:
            for lam, tag in [(0.0, '0p00'), (0.5, '0p50'), (1.0, '1p00')]:
                est = 'restricted_eh' if lam == 0.0 else 'restricted'
                csv = f'data/real_eh_lambda_scaling/var_dataset_lambda_{tag}.csv'
                import io, contextlib
                with contextlib.redirect_stdout(io.StringIO()):
                    cfg, _, _ = builder(csv_path=csv, estimation=est)
                prod_phi = np.asarray(cfg["Phi"], dtype=float)
                point_row = point_df[point_df["lambda_val"] == lam].iloc[0]
                phi_fields, _, _ = _per_system_coefficient_fields(spec)
                max_phi_diff = 0.0
                for nm, i, j_pos in phi_fields:
                    state_col = list(spec["state_indices"])[j_pos]
                    diff = abs(float(point_row[nm]) - prod_phi[i, state_col])
                    if diff > max_phi_diff:
                        max_phi_diff = diff
                print(f"    lam={lam}: max abs Phi diff vs production (T=92 builder): {max_phi_diff:.4f}")

        print()


if __name__ == "__main__":
    main()
