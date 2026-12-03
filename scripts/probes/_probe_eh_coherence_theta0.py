"""Quantify how far the current theta=0 final VAR fit deviates from the
EH-coherent restriction (xb row of Phi zero, intercept zero, mean zero).

Reports for theta=0 Shi-10:
  1. Sample mean and std of xb
  2. Current fitted xb row of Phi_1 (slopes on cape, spr, y_1) and intercept
  3. R^2 of the xb equation
  4. Implied E_t[xb_{t+1}] at the sample mean of state (should be 0 under EH)
  5. Implied unconditional sigma(xb) under current spec vs EH-coherent spec
  6. Residual correlation row for xb (kept under EH spec)
  7. For comparison, the same for theta=0.25, 0.50, 0.75, 1.00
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

from lifecycle.var import (
    build_real_full_var_config_ccv_nominal_theta,
    partition_var,
)

FINAL_COLS = ["cape", "spr", "y_1", "xr", "xb"]
XB_ROW = 4  # position of xb in FINAL_COLS


def probe_theta(theta: float) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        cfg, _fit, data = build_real_full_var_config_ccv_nominal_theta(theta)

    Phi = np.asarray(cfg["Phi"], dtype=float)
    Omega = np.asarray(cfg["Omega"], dtype=float)
    z_bar = np.asarray(cfg["z_bar"], dtype=float)
    const = np.asarray(cfg["const"], dtype=float)
    rcorr = np.asarray(cfg["residual_correlation"], dtype=float)
    r2 = cfg["equation_r2"]

    xb = data["xb"].to_numpy()
    T = len(xb)
    m_hat = float(np.mean(xb))
    sd_hat = float(np.std(xb, ddof=1))
    raw2 = float(np.mean(xb ** 2))  # = var + m^2 (using N, not N-1)
    sd_raw = float(np.sqrt(raw2))   # MLE under H0: E[xb]=0

    # Current xb-row coefficients
    xb_row = Phi[XB_ROW, :].copy()
    xb_const = float(const[XB_ROW])

    # Sigma diagonal and correlations
    sigma_xb_innov_current = float(np.sqrt(Omega[XB_ROW, XB_ROW]))
    corr_xb_with = {
        FINAL_COLS[k]: float(rcorr[XB_ROW, k])
        for k in range(5) if k != XB_ROW
    }

    # Under the EH-coherent restriction, the xb "residual" is xb itself.
    # Sigma[xb, xb] becomes raw second moment of xb.
    # Sigma[xb, k] becomes (1/T) * sum( xb_t+1 * eps_k,t+1 ), where eps_k is the
    # OLS residual of equation k under the current restricted estimator.
    # For simplicity here, report what changes mechanically.
    sigma_xb_eh = float(np.sqrt(raw2))

    return {
        "theta": theta,
        "T": T,
        "sample_mean_xb_pct": m_hat * 100,
        "sample_sd_xb_pct": sd_hat * 100,
        "Phi_xb_cape": xb_row[0],
        "Phi_xb_spr": xb_row[1],
        "Phi_xb_y_1": xb_row[2],
        "Phi_xb_xr_lag": xb_row[3],
        "Phi_xb_xb_lag": xb_row[4],
        "const_xb_pct": xb_const * 100,
        "implied_uncond_mean_xb_pct": float(z_bar[XB_ROW] * 100),
        "r2_xb": r2["xb"],
        "sigma_xb_innov_current_pct": sigma_xb_innov_current * 100,
        "sigma_xb_eh_raw2_pct": sigma_xb_eh * 100,
        "corr_v_xb_v_cape": corr_xb_with["cape"],
        "corr_v_xb_v_spr": corr_xb_with["spr"],
        "corr_v_xb_v_y_1": corr_xb_with["y_1"],
        "corr_v_xb_v_xr": corr_xb_with["xr"],
    }


def implied_Et_xb_at_state_quantiles(theta: float) -> dict:
    """E_t[xb_{t+1}] under the current fit at the 10th/50th/90th percentile
    of each state, holding the others at sample mean."""
    with contextlib.redirect_stdout(io.StringIO()):
        cfg, _fit, data = build_real_full_var_config_ccv_nominal_theta(theta)
    Phi = np.asarray(cfg["Phi"], dtype=float)
    z_bar = np.asarray(cfg["z_bar"], dtype=float)

    state_idx = [0, 1, 2]
    state_names = ["cape", "spr", "y_1"]
    out = {}
    for k, name in zip(state_idx, state_names):
        col = data[name].to_numpy()
        q10, q50, q90 = np.percentile(col, [10, 50, 90])
        ranges = {"q10": q10, "q50": q50, "q90": q90}
        for label, qv in ranges.items():
            z = z_bar.copy()
            z[k] = qv
            # E_t[z_{t+1}] = z_bar + Phi @ (z - z_bar)
            Etz = z_bar + Phi @ (z - z_bar)
            out[f"{name}_{label}_Etxb_pct"] = float(Etz[XB_ROW] * 100)
    return out


def main():
    print("=" * 78)
    print("EH-coherence probe: theta=0 final VAR (Shi-10, 1920-2011)")
    print("=" * 78)

    thetas = [0.0, 0.25, 0.50, 0.75, 1.0]
    rows = [probe_theta(t) for t in thetas]
    df = pd.DataFrame(rows)

    print()
    print("[1] SAMPLE STATS OF xb (decimal log returns -> pct)")
    print(df[["theta", "T", "sample_mean_xb_pct", "sample_sd_xb_pct"]].to_string(index=False))

    print()
    print("[2] CURRENT FITTED xb ROW OF Phi  (lag columns xr_lag, xb_lag are zero by construction)")
    print(df[[
        "theta", "Phi_xb_cape", "Phi_xb_spr", "Phi_xb_y_1",
        "Phi_xb_xr_lag", "Phi_xb_xb_lag",
    ]].to_string(index=False))

    print()
    print("[3] INTERCEPT, IMPLIED UNCONDITIONAL MEAN, R^2 of xb equation")
    print(df[[
        "theta", "const_xb_pct", "implied_uncond_mean_xb_pct", "r2_xb",
    ]].to_string(index=False))

    print()
    print("[4] INNOVATION SIGMA(xb): current (residuals) vs EH-coherent (raw 2nd moment)")
    print(df[[
        "theta", "sigma_xb_innov_current_pct", "sigma_xb_eh_raw2_pct",
    ]].to_string(index=False))

    print()
    print("[5] RESIDUAL CORRELATIONS of v_xb with other innovations (unchanged under EH spec)")
    print(df[[
        "theta",
        "corr_v_xb_v_cape", "corr_v_xb_v_spr",
        "corr_v_xb_v_y_1",  "corr_v_xb_v_xr",
    ]].to_string(index=False))

    print()
    print("[6] IMPLIED E_t[xb_{t+1}] AT STATE QUANTILES under current theta=0 fit")
    print("    (should be 0 everywhere under coherent EH spec)")
    qt0 = implied_Et_xb_at_state_quantiles(0.0)
    qt1 = implied_Et_xb_at_state_quantiles(1.0)
    print(f"    theta=0.0:")
    for k, v in qt0.items():
        print(f"      {k:35s}  {v:+8.3f}%")
    print(f"    theta=1.0 (for reference, predictability allowed):")
    for k, v in qt1.items():
        print(f"      {k:35s}  {v:+8.3f}%")

    print()
    print("[7] HOW BIG IS THE SPURIOUS PREDICTABILITY in theta=0?")
    r0 = rows[0]
    # Range of state -> range of Et[xb]
    with contextlib.redirect_stdout(io.StringIO()):
        cfg, _fit, data = build_real_full_var_config_ccv_nominal_theta(0.0)
    Phi = np.asarray(cfg["Phi"], dtype=float)
    z_bar = np.asarray(cfg["z_bar"], dtype=float)
    Z = data[FINAL_COLS].to_numpy()
    Etxb = (z_bar[XB_ROW] + (Phi[XB_ROW, :3] @ (Z[:, :3] - z_bar[:3]).T)) * 100
    print(f"    Range of E_t[xb_{{t+1}}] over sample (pct): "
          f"[{Etxb.min():+.3f}, {Etxb.max():+.3f}]")
    print(f"    Sd of E_t[xb_{{t+1}}] over sample (pct): {Etxb.std(ddof=1):.3f}")
    print(f"    For context: sample sd(xb) = {r0['sample_sd_xb_pct']:.3f}%")
    print(f"    Implied R^2 of conditional mean: {(Etxb.std(ddof=1) / r0['sample_sd_xb_pct'])**2:.4f}")

    print()
    print("=" * 78)
    print("INTERPRETATION KEYS")
    print("=" * 78)
    print("- Under EH-coherent theta=0: Phi_xb_cape = Phi_xb_spr = Phi_xb_y_1 = 0,")
    print("  const_xb = 0, implied_uncond_mean_xb = 0, r2_xb = 0.")
    print("  Innovation sigma_xb becomes sqrt(mean(xb^2)) = sqrt(var + mean^2).")
    print("- Numbers in [2], [3] for theta=0 quantify the deviation.")
    print("- [4] sigma_xb_eh_raw2 / sigma_xb_innov_current measures how much bigger")
    print("  the solver-input bond-return volatility becomes under the EH spec.")


if __name__ == "__main__":
    main()
