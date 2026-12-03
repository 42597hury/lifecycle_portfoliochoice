"""
_cmps_compare.py — compute thesis bond demand by age at lambda=0
                   and the bond-share-within-(bonds+bills) ratio
                   for comparison to CMPS Figure 7.
"""
import json
import pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
BUNDLE = ROOT / "saved_runs" / "lifecycle_real_eh_lambda_0p0"
SIMFILE = ROOT / "figures" / "out" / "_lc_vs_ih_sim_lambda_0p0_N10000_s42.npz"

# 8 corners around mean financial state in 12x12x12 cube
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
    retire_age = int(bc["retire_age"])
    n_age, n_z, _, n_w = meta["shape"]
    sizes = tuple(meta["run_config"]["discretization_config"]["state_grid_sizes"])
    corners = _centre_corners_3d(sizes)

    with np.load(BUNDLE / "policy_arrays.npz") as f:
        S_arr = f["S_mat"]   # (n_age, n_z, 1728, n_w)
        B_arr = f["B_mat"]
        S_avg = np.mean([S_arr[:, :, sc, :] for sc in corners], axis=0)  # (n_age, n_z, n_w)
        B_avg = np.mean([B_arr[:, :, sc, :] for sc in corners], axis=0)

    wealth_grid = np.load(BUNDLE / "wealth_grid.npy")

    sim = np.load(SIMFILE, allow_pickle=False)
    alive = sim["alive"]
    x_all = sim["x"]
    z_all = sim["z_idx"]

    rows = []
    print(f"{'age':>4} {'N_alive':>7} {'med_w':>8} "
          f"{'alpha_s':>9} {'alpha_b':>9} {'alpha_bill':>10} "
          f"{'bond/(bond+bill)':>17}")
    for age in range(start_age, start_age + n_age):
        t = age - start_age
        mask = alive[:, t]
        n_alive = int(mask.sum())
        if n_alive == 0:
            continue
        z_t = z_all[mask, t].astype(np.int64)
        w_t = x_all[mask, t]
        med_w = float(np.median(w_t))
        S_per_z = S_avg[t, z_t, :]
        B_per_z = B_avg[t, z_t, :]
        idx = np.searchsorted(wealth_grid, w_t).clip(1, len(wealth_grid) - 1)
        i0 = idx - 1
        w0, w1 = wealth_grid[i0], wealth_grid[idx]
        frac = np.clip((w_t - w0) / (w1 - w0), 0.0, 1.0)
        rng = np.arange(n_alive)
        s_per = (1.0 - frac) * S_per_z[rng, i0] + frac * S_per_z[rng, idx]
        b_per = (1.0 - frac) * B_per_z[rng, i0] + frac * B_per_z[rng, idx]
        bill_per = 1.0 - s_per - b_per
        alpha_s = float(s_per.mean())
        alpha_b = float(b_per.mean())
        alpha_bill = float(bill_per.mean())
        # bond-share within (bond+bill), excluding equity
        per_agent_bond_in_safe = np.where(
            (b_per + bill_per) > 1e-8,
            b_per / (b_per + bill_per),
            np.nan,
        )
        bond_in_safe = float(np.nanmean(per_agent_bond_in_safe))
        rows.append((age, n_alive, med_w, alpha_s, alpha_b, alpha_bill, bond_in_safe))
        if age in (22, 25, 30, 35, 40, 45, 50, 55, 60, 65, 67, 70, 75, 80, 85, 90, 95):
            print(f"  {age:>2} {n_alive:>7} {med_w:>8.3f} "
                  f"{alpha_s:>+9.4f} {alpha_b:>+9.4f} {alpha_bill:>+10.4f} "
                  f"{bond_in_safe:>+17.4f}")

    # save full table
    out = ROOT / "_cmps_compare_table.csv"
    with open(out, "w") as f:
        f.write("age,N_alive,med_w,alpha_s,alpha_b,alpha_bill,bond_in_safe\n")
        for r in rows:
            f.write(",".join(str(v) for v in r) + "\n")
    print(f"\nWrote {out}")

if __name__ == "__main__":
    main()
