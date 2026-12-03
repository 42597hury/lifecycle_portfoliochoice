"""LAB: dp-based CCV pipeline — dp (log D/P) replaces cape as equity predictor.

Identical to data/build_var_dataset_ccv_nominal_yield_theta.py except:
  dp = log(D/P)  replaces  cape = -log(CAPE)

Construction VAR state: (rtb, xr, y_1_nom, spr_nom, dp)
Final lifecycle VAR:    (dp, spr, y_1, xr, xb)   — state = (dp, spr, y_1)

No existing files are modified. Output CSV written to data/ccv_dp_yield_scaling/.
Run as:  python _lab_dp_var.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "data"))
sys.path.insert(0, str(HERE))

from build_var_dataset_ar1_10y import (
    N_BOND,
    SAMPLE_END,
    SAMPLE_START,
    load_chap26,
)
from build_var_dataset_ccv_nominal_yield_theta import average_expected_variable
from build_var_dataset_term_premium_scale import (
    assert_contiguous_year_index,
    constant_maturity_return_from_log_yield,
)
from lifecycle.var import build_var_config_from_dataset

LAB_OUT = HERE / "data" / "ccv_dp_yield_scaling"

DP_CONSTRUCTION_COLS = ("rtb", "xr", "y_1_nom", "spr_nom", "dp")
DP_FINAL_COLS = ("dp", "spr", "y_1", "xr", "xb")


def build_dp_construction_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build construction VAR panel using dp = log(D/P) instead of cape."""
    chap = load_chap26()
    df = chap.copy()

    df["pi"] = np.log(df["CPI"] / df["CPI"].shift(1))
    df["y_1_nom"] = np.log1p(df["R"] / 100.0)
    df["y_10_nom_obs"] = np.log1p(df["RLONG"] / 100.0)
    df["spr_nom"] = df["y_10_nom_obs"] - df["y_1_nom"]

    # dp = log dividend-price ratio; higher = cheaper stocks (same direction as cape)
    df["dp"] = np.log(df["D"]) - np.log(df["P"])

    stock_gross = (df["P"] + df["D"]) / df["P"].shift(1)
    df["xr"] = np.log(stock_gross) - df["y_1_nom"].shift(1)
    df["rtb"] = df["y_1_nom"].shift(1) - df["pi"]

    z_panel = df[list(DP_CONSTRUCTION_COLS)].copy()
    return z_panel, df


def estimate_dp_construction_var(sample: pd.DataFrame) -> dict:
    """Mean-pinned unrestricted VAR(1) on the dp construction panel."""
    assert_contiguous_year_index(sample["rtb"], "dp CCV construction VAR")
    z_bar = sample.mean(axis=0).to_numpy(dtype=float)
    Z = sample.to_numpy(dtype=float) - z_bar
    Y, X = Z[1:], Z[:-1]
    coeffs, *_ = np.linalg.lstsq(X, Y, rcond=None)
    Phi = coeffs.T
    eigvals = np.linalg.eigvals(Phi)
    return {
        "columns": tuple(sample.columns),
        "z_bar": z_bar,
        "Phi": Phi,
        "max_abs_eig": float(np.max(np.abs(eigvals))),
        "nobs": len(sample),
        "sample_start": int(sample.index.min()),
        "sample_end": int(sample.index.max()),
    }


def build_theta0_dp_dataset(
    *,
    sample_start: int = SAMPLE_START,
    sample_end: int = SAMPLE_END,
    n_bond: int = N_BOND,
) -> tuple[pd.DataFrame, dict]:
    """Build the theta=0 final VAR dataset using dp as equity state."""
    z_panel, raw = build_dp_construction_panel()
    sample = z_panel.loc[sample_start:sample_end].dropna().astype(float)
    cvar = estimate_dp_construction_var(sample)

    # CCV component construction — reuses the generic averaging helper
    y_1_real = average_expected_variable(
        z_panel, cvar, "rtb", first_horizon=1, count=1
    )
    y_10_real_EH = average_expected_variable(
        z_panel, cvar, "rtb", first_horizon=1, count=n_bond
    )
    y_10_nom_EH = average_expected_variable(
        z_panel, cvar, "y_1_nom", first_horizon=0, count=n_bond
    )
    term_prem_nom = raw["y_10_nom_obs"] - y_10_nom_EH

    # theta=0: pure EH real yield (no nominal TP loading)
    y_theta = y_10_real_EH + 0.0 * term_prem_nom
    r_theta, _ = constant_maturity_return_from_log_yield(y_theta, n_bond, zero_coupon=True)

    out = pd.DataFrame(
        {
            "dp":  raw["dp"],
            "spr": y_theta - y_1_real,
            "y_1": y_1_real,
            "xr":  raw["xr"],
            "xb":  r_theta - y_1_real.shift(1),
        },
        index=raw.index,
    )
    out = out.loc[sample_start:sample_end].dropna()
    out.index.name = "year"
    return out, cvar


def main() -> None:
    print("=" * 70)
    print("LAB: dp-based CCV VAR (theta=0)")
    print("=" * 70)

    out, cvar = build_theta0_dp_dataset()
    print(
        f"Construction VAR: T={cvar['nobs']}, "
        f"max|eig|={cvar['max_abs_eig']:.4f}, "
        f"sample {cvar['sample_start']}-{cvar['sample_end']}"
    )
    print(f"Final dataset:    T={len(out)}, years {int(out.index.min())}-{int(out.index.max())}")
    print()

    # Write to lab directory so build_var_config_from_dataset can read it
    LAB_OUT.mkdir(parents=True, exist_ok=True)
    csv_path = LAB_OUT / "var_dataset_theta_0p00.csv"
    out.to_csv(csv_path)

    # Estimate final lifecycle VAR — restricted_eh because theta=0
    import contextlib, io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cfg, _, _ = build_var_config_from_dataset(
            csv_path=str(csv_path),
            columns=list(DP_FINAL_COLS),
            state_indices=(0, 1, 2),     # dp, spr, y_1
            return_indices=(3, 4),        # xr, xb
            y_1_index_in_state=2,         # y_1 at state[2]
            spr_index_in_state=1,         # spr at state[1]
            rtb_index_in_state=None,      # bill is locally risk-free, not on grid
            estimation="restricted_eh",
        )

    # ── Report xr equation ───────────────────────────────────────────────────
    Phi = np.asarray(cfg["Phi"], dtype=float)
    z_bar = np.asarray(cfg["z_bar"], dtype=float)
    Omega = np.asarray(cfg["Omega"], dtype=float)
    cols = cfg["variable_names"]
    state_idx = cfg["state_indices"]
    xr_row = cols.index("xr")

    D_inv = np.diag(1.0 / np.sqrt(np.diag(Omega)))
    rcorr = D_inv @ Omega @ D_inv

    print("=" * 70)
    print("xr EQUATION — final lifecycle VAR (dp lab, theta=0, restricted_eh)")
    print("=" * 70)
    print()
    print(f"  Unconditional mean:  z_bar[xr] = {z_bar[xr_row]*100:+.4f}%")
    print()
    print("  Predictors (Phi[xr, state]):")
    for j in state_idx:
        print(f"    lag_{cols[j]:5s}: {Phi[xr_row, j]:+.6f}")
    print()
    print(f"  Innovation sigma:    {np.sqrt(Omega[xr_row, xr_row])*100:.4f}%")
    print(f"  R2(xr):              {cfg['equation_r2']['xr']:.4f}")
    print()
    print("  Residual correlations with v_xr:")
    for j, name in enumerate(cols):
        if j != xr_row:
            print(f"    corr(v_xr, v_{name:5s}) = {rcorr[xr_row, j]:+.4f}")
    print()

    # Also print the full Phi for context
    print("Full Phi matrix (state block only):")
    header = "  eq    " + "".join(f"  lag_{cols[j]}" for j in state_idx)
    print(header)
    print("  " + "-" * (len(header) - 2))
    for i, eq in enumerate(cols):
        vals = "".join(f"  {Phi[i, j]:+10.4f}" for j in state_idx)
        r2_val = cfg["equation_r2"].get(eq, float("nan"))
        print(f"  {eq:5s} {vals}    R2={r2_val:.3f}")
    print()
    print(f"Wrote dataset to: {csv_path}")


if __name__ == "__main__":
    main()
