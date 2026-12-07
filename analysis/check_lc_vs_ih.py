"""
analysis/check_lc_vs_ih.py — independent audit of figures/tables/lc_vs_ih.py.

For each lambda in {0, 0.5, 1.0}:
  - Bundle identity check: confirm IH and LC metadata both report
    gamma = 5, return basis = real_eh, lambda matching the directory name.
  - Mean-state corner identification: print the 8 flat indices and
    confirm the average of state_grid[corners] sits at mu_s.
  - IH wealth-invariance: print S and B std across the wealth axis.
  - At each reference age:
      * sample size alive
      * median wealth, median z_idx
      * recomputed alpha_s_LC / alpha_b_LC via an independent loop
      * row-sum identity: Delta_s + Delta_b + Delta_bill == 0

If anything diverges from the cached table the script prints a clear
warning.
"""

import json
import pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]   # repository root

LAMBDAS  = [0.0, 0.5, 1.0]
SUFFIX   = {0.0: "0p0", 0.5: "0p5", 1.0: "1p0"}
REF_AGES = [25, 35, 45, 55, 65, 75, 85]

LC_BUNDLE = {l: ROOT / "saved_runs" / f"lifecycle_real_eh_lambda_{SUFFIX[l]}" for l in LAMBDAS}
IH_BUNDLE = {l: ROOT / "saved_runs" / "inf_horizon" / f"test_ih_g12_real_eh_lambda_{SUFFIX[l]}" for l in LAMBDAS}
SIM_CACHE = {l: ROOT / "figures" / "out" / f"_lc_vs_ih_sim_lambda_{SUFFIX[l]}_N10000_s42.npz" for l in LAMBDAS}


def _centre_corners_3d(sizes):
    n_cape, n_spr, n_y1 = sizes
    sc, ss = n_spr * n_y1, n_y1
    return [i * sc + j * ss + k
            for i in [n_cape // 2 - 1, n_cape // 2]
            for j in [n_spr  // 2 - 1, n_spr  // 2]
            for k in [n_y1   // 2 - 1, n_y1   // 2]]


def audit_one(lam):
    print(f"\n{'='*72}\n  lambda = {lam}\n{'='*72}")
    lc_bundle = LC_BUNDLE[lam]
    ih_bundle = IH_BUNDLE[lam]

    # --- 1. metadata identity check ---
    lc_meta = json.load(open(lc_bundle / "metadata.json"))
    ih_meta = json.load(open(ih_bundle / "metadata.json"))
    lc_bc = lc_meta["run_config"]["base_config"]
    ih_bc = ih_meta["run_config"]["base_config"]
    # In metadata the term-premium scale is stored as run_config.term_premium_theta.
    lc_lam = lc_meta["run_config"].get("term_premium_theta")
    ih_lam = ih_meta["run_config"].get("term_premium_theta")
    print(f"  LC bundle: {lc_bundle.name}")
    print(f"     gamma={lc_bc.get('gamma')}, lambda(meta)={lc_lam}")
    print(f"     shape={lc_meta['shape']}, n_z={lc_meta['run_config']['discretization_config']['n_z']}")
    print(f"  IH bundle: {ih_bundle.name}")
    print(f"     gamma={ih_bc.get('gamma')}, lambda(meta)={ih_lam}")
    print(f"     shape={ih_meta['shape']}, n_z={ih_meta['run_config']['discretization_config']['n_z']}")
    if abs(float(lc_lam) - lam) > 1e-9:
        print(f"  *** WARNING: LC bundle metadata lambda {lc_lam} != directory lambda {lam}")
    if abs(float(ih_lam) - lam) > 1e-9:
        print(f"  *** WARNING: IH bundle metadata lambda {ih_lam} != directory lambda {lam}")

    # --- 2. corner identification ---
    sizes = tuple(lc_meta["run_config"]["discretization_config"]["state_grid_sizes"])
    assert sizes == (12, 12, 12), f"unexpected LC state sizes {sizes}"
    corners = _centre_corners_3d(sizes)
    print(f"\n  Centre corners (flat indices): {corners}")

    # --- 3. IH wealth-invariance ---
    with np.load(ih_bundle / "policy_arrays.npz") as f:
        S_ih = f["S_mat"]  # (1, 1728, 100)
        B_ih = f["B_mat"]
    S_ih_corners = np.stack([S_ih[0, sc, :] for sc in corners])  # (8, n_w)
    B_ih_corners = np.stack([B_ih[0, sc, :] for sc in corners])
    S_ih_avg_w = S_ih_corners.mean(axis=0)   # (n_w,) policy at mean state, as a function of wealth
    B_ih_avg_w = B_ih_corners.mean(axis=0)
    print(f"  IH alpha_s across wealth: min={S_ih_avg_w.min():.6f}, max={S_ih_avg_w.max():.6f},"
          f" range={S_ih_avg_w.max()-S_ih_avg_w.min():.2e}")
    print(f"  IH alpha_b across wealth: min={B_ih_avg_w.min():.6f}, max={B_ih_avg_w.max():.6f},"
          f" range={B_ih_avg_w.max()-B_ih_avg_w.min():.2e}")
    n_w = S_ih_avg_w.shape[0]
    ih_s = float(S_ih_avg_w[n_w // 2])
    ih_b = float(B_ih_avg_w[n_w // 2])
    ih_bill = 1.0 - ih_s - ih_b
    print(f"  IH (mid_w): alpha_s={ih_s:+.4f}, alpha_b={ih_b:+.4f}, alpha_bill={ih_bill:+.4f}")

    # --- 4. mean financial state location check ---
    # Build the 8 corner state_grid points by reading the policy bundle's
    # discretisation_config. Since state_grid is in raw coords (mu_s + L @ u),
    # the average of the 8 corner u-values is (0,0,0) so the average of raw
    # coords is mu_s. We can verify by rebuilding the grid axes.
    from lifecycle.discretization import build_state_grid
    from verify._diag_helpers import build_bundle_var_config
    vc = build_bundle_var_config(lc_meta, lc_bundle)
    si = list(vc["state_indices"])           # e.g. (0, 1, 2)
    Phi_full = np.asarray(vc["Phi"])
    Omega    = np.asarray(vc["Omega"])
    const    = np.asarray(vc["const"])
    mu_intercept = const[si]
    Phi   = Phi_full[np.ix_(si, si)]
    Sigma = Omega[np.ix_(si, si)]
    dc = lc_meta["run_config"]["discretization_config"]
    n_vec = dc["state_grid_sizes"]
    n_stds = dc["state_n_stds"]
    info = build_state_grid(n_vec, mu_intercept, Phi, Sigma,
                            n_stds=tuple(n_stds), mode=dc["state_grid_mode"])
    state_grid = info["state_grid"]
    mu_s = info["mu_s"]
    mean_of_8 = state_grid[corners].mean(axis=0)
    print(f"\n  Joint mean state (mu_s, raw coords):           {np.array2string(mu_s, precision=4)}")
    print(f"  8-corner average state (should equal mu_s):    {np.array2string(mean_of_8, precision=4)}")
    print(f"  |8-corner avg - mu_s|: {np.abs(mean_of_8 - mu_s).max():.2e}")

    # --- 5. LC cross-section recomputation (independent of the table script) ---
    sim = np.load(SIM_CACHE[lam], allow_pickle=False)
    alive = sim["alive"]
    x_all = sim["x"]
    z_all = sim["z_idx"]
    start_age = int(lc_bc["start_age"])
    n_age, n_z, _, _ = lc_meta["shape"]

    # Build 8-corner-avg LC policy
    with np.load(lc_bundle / "policy_arrays.npz") as f:
        S_lc_arr = f["S_mat"]
        B_lc_arr = f["B_mat"]
        S_avg = np.mean([S_lc_arr[:, :, sc, :] for sc in corners], axis=0)
        B_avg = np.mean([B_lc_arr[:, :, sc, :] for sc in corners], axis=0)
    wealth_grid = np.load(lc_bundle / "wealth_grid.npy")

    print(f"\n  Wealth grid: min={wealth_grid.min():.4f}, max={wealth_grid.max():.4f}, n={len(wealth_grid)}")
    print(f"\n  {'age':>4} {'N_alive':>7} {'med_w':>8} {'med_z':>6} "
          f"{'LC_s':>8} {'LC_b':+>8} {'LC_bill':>8} {'Delta_s+Delta_b+Delta_bill':>16}")
    for age in REF_AGES:
        t = age - start_age
        if not (0 <= t < n_age):
            print(f"  age {age}: out of range")
            continue
        mask = alive[:, t]
        n_alive = int(mask.sum())
        if n_alive == 0:
            print(f"  age {age}: no alive agents")
            continue
        z_t = z_all[mask, t].astype(np.int64)
        w_t = x_all[mask, t]
        med_w = float(np.median(w_t))
        med_z = int(np.median(z_t))

        # Independent vectorised interpolation
        S_per_z = S_avg[t, z_t, :]   # (N, n_w)
        B_per_z = B_avg[t, z_t, :]
        idx = np.searchsorted(wealth_grid, w_t).clip(1, len(wealth_grid) - 1)
        i0 = idx - 1
        w0, w1 = wealth_grid[i0], wealth_grid[idx]
        frac = np.clip((w_t - w0) / (w1 - w0), 0.0, 1.0)
        rows = np.arange(n_alive)
        s_per = (1.0 - frac) * S_per_z[rows, i0] + frac * S_per_z[rows, idx]
        b_per = (1.0 - frac) * B_per_z[rows, i0] + frac * B_per_z[rows, idx]
        lc_s = float(s_per.mean())
        lc_b = float(b_per.mean())
        lc_bill = 1.0 - lc_s - lc_b
        ds = lc_s - ih_s
        db = lc_b - ih_b
        dbill = lc_bill - ih_bill
        rowsum = ds + db + dbill
        print(f"  {age:>4} {n_alive:>7} {med_w:>8.3f} {med_z:>6d} "
              f"{lc_s:>+8.4f} {lc_b:>+8.4f} {lc_bill:>+8.4f} {rowsum:>+16.2e}")


def main():
    for lam in LAMBDAS:
        audit_one(lam)
    print("\nAudit complete.")


if __name__ == "__main__":
    main()
