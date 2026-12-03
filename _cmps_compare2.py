"""Second pass: report bond/(bond+bill) using population aggregates
(not per-agent ratios), and a 'bond share of safe portfolio when bill>=0' branch."""
import json, pathlib, numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
BUNDLE = ROOT / "saved_runs" / "lifecycle_real_eh_lambda_0p0"
SIMFILE = ROOT / "figures" / "out" / "_lc_vs_ih_sim_lambda_0p0_N10000_s42.npz"

def _centre_corners_3d(sizes):
    n_cape, n_spr, n_y1 = sizes
    sc, ss = n_spr * n_y1, n_y1
    return [i * sc + j * ss + k
            for i in [n_cape // 2 - 1, n_cape // 2]
            for j in [n_spr // 2 - 1, n_spr // 2]
            for k in [n_y1 // 2 - 1, n_y1 // 2]]

def main():
    meta = json.load(open(BUNDLE / "metadata.json"))
    bc = meta["run_config"]["base_config"]
    start_age = int(bc["start_age"])
    n_age, n_z, _, n_w = meta["shape"]
    sizes = tuple(meta["run_config"]["discretization_config"]["state_grid_sizes"])
    corners = _centre_corners_3d(sizes)

    with np.load(BUNDLE / "policy_arrays.npz") as f:
        S_arr = f["S_mat"]; B_arr = f["B_mat"]
        S_avg = np.mean([S_arr[:, :, sc, :] for sc in corners], axis=0)
        B_avg = np.mean([B_arr[:, :, sc, :] for sc in corners], axis=0)
    wealth_grid = np.load(BUNDLE / "wealth_grid.npy")

    sim = np.load(SIMFILE, allow_pickle=False)
    alive = sim["alive"]; x_all = sim["x"]; z_all = sim["z_idx"]

    print(f"{'age':>4} {'N':>5} {'med_w':>7} {'alpha_s':>8} {'alpha_b':>8} {'alpha_bill':>10} "
          f"{'frac_short_bill':>15} {'pop_b/(b+bill)':>15} {'cond_b/(b+bill)|bill>=0':>22}")
    for age in range(start_age, start_age + n_age):
        t = age - start_age
        mask = alive[:, t]
        n_alive = int(mask.sum())
        if n_alive == 0: continue
        z_t = z_all[mask, t].astype(np.int64)
        w_t = x_all[mask, t]
        med_w = float(np.median(w_t))
        S_per_z = S_avg[t, z_t, :]; B_per_z = B_avg[t, z_t, :]
        idx = np.searchsorted(wealth_grid, w_t).clip(1, len(wealth_grid) - 1)
        i0 = idx - 1
        w0, w1 = wealth_grid[i0], wealth_grid[idx]
        frac = np.clip((w_t - w0) / (w1 - w0), 0.0, 1.0)
        rng = np.arange(n_alive)
        s_per = (1.0 - frac) * S_per_z[rng, i0] + frac * S_per_z[rng, idx]
        b_per = (1.0 - frac) * B_per_z[rng, i0] + frac * B_per_z[rng, idx]
        bill_per = 1.0 - s_per - b_per
        # Three measures of "bond share within safe assets":
        # (1) population aggregate: mean(b) / (mean(b) + mean(bill))
        mean_b = b_per.mean(); mean_bill = bill_per.mean()
        pop_bond_safe = mean_b / (mean_b + mean_bill) if (mean_b + mean_bill) != 0 else np.nan
        # (2) conditional on bill_per >= 0 (agents not shorting bills): mean per-agent ratio
        ok = bill_per >= 0
        frac_short = float((~ok).mean())
        if ok.sum() > 0:
            denom_ok = b_per[ok] + bill_per[ok]
            safe = denom_ok > 1e-6
            if safe.sum() > 0:
                cond_bond_safe = float((b_per[ok][safe] / denom_ok[safe]).mean())
            else:
                cond_bond_safe = np.nan
        else:
            cond_bond_safe = np.nan

        if age in (22, 25, 30, 35, 40, 45, 50, 55, 60, 65, 67, 70, 75, 80, 85, 90, 95):
            print(f"  {age:>2} {n_alive:>5} {med_w:>7.2f} "
                  f"{s_per.mean():>+8.4f} {b_per.mean():>+8.4f} {bill_per.mean():>+10.4f} "
                  f"{frac_short:>15.2%} {pop_bond_safe:>+15.4f} {cond_bond_safe:>+22.4f}")

if __name__ == "__main__":
    main()
