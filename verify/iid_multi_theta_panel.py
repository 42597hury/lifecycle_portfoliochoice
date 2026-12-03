"""Cross-theta panel for iid lifecycle bundles (gamma=5).

Loads the three iid lifecycle bundles produced under TERM_PREMIUM_THETA in
{0.0, 0.5, 1.0} and prints, for each:
  - The Merton closed-form allocation given that theta's sample moments.
  - The lifecycle policy at three representative (age, W) corners.

This isolates how theta (bond risk premium) shifts BOTH the iid Merton
benchmark and the lifecycle iid policy.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs._canonical import (
    BASE_CONFIG,
    TERM_PREMIUM_DATASET,
    prepare_canonical_predictability_system,
)
from lifecycle.policy_io import load_policy_bundle


def merton_two_asset(mu_xr, mu_xb, var_xr, var_xb, cov_xrxb, gamma):
    Sigma = np.array([[var_xr, cov_xrxb], [cov_xrxb, var_xb]])
    mu = np.array([mu_xr, mu_xb])
    return (1.0 / gamma) * np.linalg.inv(Sigma) @ (mu + 0.5 * np.diag(Sigma))


THETAS = [0.0, 0.5, 1.0]


def main():
    gamma = float(BASE_CONFIG["gamma"])
    rows = []

    for theta in THETAS:
        lam_str = str(float(theta)).replace(".", "p")
        bundle_dir = os.path.join("saved_runs", f"lifecycle_iid_{TERM_PREMIUM_DATASET}_{lam_str}")
        arrays_path = os.path.join(bundle_dir, "policy_arrays.npz")
        if not os.path.exists(arrays_path):
            rows.append((theta, None, None, None, None, f"MISSING: {arrays_path}"))
            continue

        C, S, B, _diag, _meta = load_policy_bundle(bundle_dir)
        wealth_grid = np.load(os.path.join(bundle_dir, "wealth_grid.npy"))
        n_age, n_z, N_state, n_w = S.shape
        iz = n_z // 2
        is_ = 0

        sys_iid = prepare_canonical_predictability_system(
            system="iid", term_premium_theta=theta,
        )
        vc = sys_iid["var_config"]
        ret_idx = list(vc["return_indices"])
        mu_xr = float(vc["z_bar"][ret_idx[0]])
        mu_xb = float(vc["z_bar"][ret_idx[1]])
        Omega_rr = vc["Omega"][np.ix_(ret_idx, ret_idx)]
        am = merton_two_asset(mu_xr, mu_xb, float(Omega_rr[0, 0]),
                              float(Omega_rr[1, 1]), float(Omega_rr[0, 1]), gamma)

        # Three corners:
        #   (a) age 99 (terminal), W=wmax — should hit Merton exactly
        #   (b) age 67 (start of retirement), W=median   — SS tilt
        #   (c) age 22 (youngest),  W=median  — full human-wealth tilt
        w_mid = n_w // 2
        a99 = (float(S[99 - 22, iz, is_, -1]), float(B[99 - 22, iz, is_, -1]))
        a67 = (float(S[67 - 22, iz, is_, w_mid]), float(B[67 - 22, iz, is_, w_mid]))
        a22 = (float(S[22 - 22, iz, is_, w_mid]), float(B[22 - 22, iz, is_, w_mid]))

        rows.append((theta, am, a99, a67, a22, wealth_grid[w_mid]))

    print("\n" + "=" * 96)
    print(f"  iid LIFECYCLE PANEL — gamma={gamma:.1f}, dataset={TERM_PREMIUM_DATASET}, central z, single state cell")
    print("=" * 96)
    print(f"{'theta':>6}  {'point':>22}  {'alpha_s':>9}  {'alpha_b':>9}  {'alpha_bill':>11}")
    print("-" * 96)
    for theta, am, a99, a67, a22, w_mid in rows:
        if am is None:
            print(f"{theta:>6.2f}  {'(bundle missing)':>22}  {a22}")  # last entry is the error string
            continue
        print(f"{theta:>6.2f}  {'closed-form Merton':>22}  "
              f"{am[0]:>9.4f}  {am[1]:>9.4f}  {1.0 - am[0] - am[1]:>+11.4f}")
        print(f"{'':>6}  {'lc age99 W=wmax':>22}  "
              f"{a99[0]:>9.4f}  {a99[1]:>9.4f}  {1.0 - a99[0] - a99[1]:>+11.4f}"
              f"   (vs Merton: ds={a99[0]-am[0]:+.4f}, db={a99[1]-am[1]:+.4f})")
        print(f"{'':>6}  {f'lc age67 W={w_mid:.1f}AWI':>22}  "
              f"{a67[0]:>9.4f}  {a67[1]:>9.4f}  {1.0 - a67[0] - a67[1]:>+11.4f}"
              f"   (vs Merton: ds={a67[0]-am[0]:+.4f}, db={a67[1]-am[1]:+.4f})")
        print(f"{'':>6}  {f'lc age22 W={w_mid:.1f}AWI':>22}  "
              f"{a22[0]:>9.4f}  {a22[1]:>9.4f}  {1.0 - a22[0] - a22[1]:>+11.4f}"
              f"   (vs Merton: ds={a22[0]-am[0]:+.4f}, db={a22[1]-am[1]:+.4f})")
        print("-" * 96)


if __name__ == "__main__":
    main()
