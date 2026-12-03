"""Sanity check: iid lifecycle policy at high-W retirement vs closed-form Merton.

At late retirement and high financial wealth, the Social Security income flow
is negligible relative to W, so the lifecycle policy should approach the
single-period myopic Merton/Markowitz allocation:

    alpha = (1/gamma) * Sigma_xx^-1 * (mu + 0.5 * diag(Sigma_xx))

with mu = sample mean of (xr, xb), Sigma_xx = sample cov of (xr, xb), gamma=5.
Mismatch at low W is the human-wealth (Social Security) tilt; mismatch at the
very last age is the bequest motive.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs._canonical import (
    BASE_CONFIG,
    TERM_PREMIUM_THETA,
    TERM_PREMIUM_DATASET,
    prepare_canonical_predictability_system,
)
from lifecycle.policy_io import load_policy_bundle


def merton_two_asset(mu_xr, mu_xb, var_xr, var_xb, cov_xrxb, gamma):
    """Closed-form myopic Merton allocation with log returns.

    With log returns (xr, xb) ~ iid Normal, the static CRRA log-utility
    optimum on alpha is:

        alpha = (1/gamma) * Sigma^-1 * (mu + 0.5 * diag(Sigma))

    where the 0.5*diag is the Jensen / arithmetic-vs-log correction.
    """
    Sigma = np.array([[var_xr, cov_xrxb], [cov_xrxb, var_xb]])
    mu = np.array([mu_xr, mu_xb])
    Sigma_inv = np.linalg.inv(Sigma)
    return (1.0 / gamma) * Sigma_inv @ (mu + 0.5 * np.diag(Sigma))


def main():
    lam_str = str(float(TERM_PREMIUM_THETA)).replace(".", "p")
    bundle_dir = os.path.join("saved_runs", f"lifecycle_iid_{TERM_PREMIUM_DATASET}_{lam_str}")
    if not os.path.exists(os.path.join(bundle_dir, "policy_arrays.npz")):
        print(f"Bundle not found at {bundle_dir}", flush=True)
        sys.exit(1)

    print(f"Loading bundle: {bundle_dir}", flush=True)
    C, S, B, _diag, _meta = load_policy_bundle(bundle_dir)
    wealth_grid = np.load(os.path.join(bundle_dir, "wealth_grid.npy"))

    n_age, n_z, N_state, n_w = S.shape
    print(f"Policy shape: C/S/B = {S.shape}  (n_age, n_z, N_state, n_w)", flush=True)
    print(f"Wealth grid: {n_w} points  [{wealth_grid[0]:.3f}, {wealth_grid[-1]:.3f}] AWI", flush=True)

    # Reload the iid VAR config to get the sample moments.
    print("\nReloading iid VAR for moment comparison ...", flush=True)
    system = prepare_canonical_predictability_system(system="iid")
    vc = system["var_config"]
    ret_idx = list(vc["return_indices"])
    var_names = list(vc["variable_names"])
    mu_xr = float(vc["z_bar"][ret_idx[0]])
    mu_xb = float(vc["z_bar"][ret_idx[1]])
    Omega_ret = vc["Omega"][np.ix_(ret_idx, ret_idx)]
    var_xr = float(Omega_ret[0, 0])
    var_xb = float(Omega_ret[1, 1])
    cov_xrxb = float(Omega_ret[0, 1])
    gamma = float(BASE_CONFIG["gamma"])

    alpha_merton = merton_two_asset(mu_xr, mu_xb, var_xr, var_xb, cov_xrxb, gamma)
    print(f"\nClosed-form Merton (gamma={gamma:.1f}, iid sample moments):", flush=True)
    print(f"  E[xr]     = {mu_xr:.6f}    Var(xr) = {var_xr:.6f}", flush=True)
    print(f"  E[xb]     = {mu_xb:.6f}    Var(xb) = {var_xb:.6f}", flush=True)
    print(f"  Cov(xr,xb)= {cov_xrxb:.6f}", flush=True)
    print(f"  alpha_s_merton = {alpha_merton[0]:.4f}", flush=True)
    print(f"  alpha_b_merton = {alpha_merton[1]:.4f}", flush=True)

    # Compare against the iid lifecycle policy at:
    #   - Highest W on the grid (SS income negligible)
    #   - Middle z (z_grid[n_z//2])
    #   - Several late retirement ages (terminal-age bequest distortion fades)
    #   - The single state cell (N_state=1)
    print(f"\nLifecycle policy at high W (W={wealth_grid[-1]:.1f} AWI) ", flush=True)
    print(f"  central z (z_idx={n_z // 2}), state cell 0:", flush=True)
    print(f"  {'Age':>4}  {'alpha_s':>9}  {'alpha_b':>9}  {'alpha_bill':>10}  "
          f"{'d_s vs Merton':>14}  {'d_b vs Merton':>14}", flush=True)
    iz = n_z // 2
    is_ = 0
    # n_age indexing — ages array runs 22..99 across n_age=78 indices.
    for age in [99, 95, 90, 85, 80, 75, 70, 67]:
        t = age - 22  # ages[t] = age
        if t < 0 or t >= n_age:
            continue
        a_s = float(S[t, iz, is_, -1])
        a_b = float(B[t, iz, is_, -1])
        a_bill = 1.0 - a_s - a_b
        d_s = a_s - alpha_merton[0]
        d_b = a_b - alpha_merton[1]
        print(f"  {age:>4d}  {a_s:>9.4f}  {a_b:>9.4f}  {a_bill:>10.4f}  "
              f"{d_s:>+14.4f}  {d_b:>+14.4f}", flush=True)

    # Also check at lower W and central z, where SS income tilt should be largest.
    w_mid = n_w // 2
    print(f"\nLifecycle policy at moderate W (W={wealth_grid[w_mid]:.2f} AWI) "
          f"central z, state cell 0:", flush=True)
    print(f"  {'Age':>4}  {'alpha_s':>9}  {'alpha_b':>9}  {'alpha_bill':>10}", flush=True)
    for age in [99, 95, 90, 85, 80, 75, 70, 67]:
        t = age - 22
        if t < 0 or t >= n_age:
            continue
        a_s = float(S[t, iz, is_, w_mid])
        a_b = float(B[t, iz, is_, w_mid])
        a_bill = 1.0 - a_s - a_b
        print(f"  {age:>4d}  {a_s:>9.4f}  {a_b:>9.4f}  {a_bill:>10.4f}", flush=True)

    # And at the youngest working age, where human wealth dominates.
    print(f"\nLifecycle policy at age 22 (youngest), central z, state 0:", flush=True)
    for w_idx, w_label in [(0, "wmin"), (n_w // 4, "low"), (n_w // 2, "mid"),
                            (-1, "wmax")]:
        a_s = float(S[0, iz, is_, w_idx])
        a_b = float(B[0, iz, is_, w_idx])
        a_bill = 1.0 - a_s - a_b
        print(f"  W[{w_label}]={wealth_grid[w_idx]:.3f}  "
              f"alpha_s={a_s:.4f}  alpha_b={a_b:.4f}  alpha_bill={a_bill:.4f}",
              flush=True)


if __name__ == "__main__":
    main()
