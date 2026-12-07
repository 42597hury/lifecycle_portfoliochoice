"""
figures/scripts/make_gamma_compare.py — Figure 2 of the thesis: policy portfolio shares
by age for gamma in {3, 5, 10}, all at lambda = 0. Three vertically stacked panels.

No simulation. Evaluates policy directly at:
  - z = median grid index
  - joint state = grid centre (mid cape, mid spr, mid y_1)
  - wealth = the median simulated wealth path from the existing
    gamma=5/lambda=0 sim cache produced by figures/scripts/make_pyramid.py
  - age varies across all 78 model ages

Three sequential bundle loads (one per gamma). No sim, so ~10 seconds total.

Run: python figures/scripts/make_gamma_compare.py
Output: figures/out/lab_lc_gamma_compare.pdf + .png
"""

import gc
import json
import sys
import pathlib

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

ROOT = pathlib.Path(__file__).resolve().parents[2]   # repository root
sys.path.insert(0, str(ROOT))

from figures.style import apply, COLORS, TEXTWIDTH_IN

apply()

GAMMAS = [3, 5, 10]
BUNDLE_DIRS = {
    3:  ROOT / "saved_runs" / "lifecycle_real_eh_lambda_0p0_gamma3",
    5:  ROOT / "saved_runs" / "lifecycle_real_eh_lambda_0p0",          # baseline gamma=5 has no gamma suffix
    10: ROOT / "saved_runs" / "lifecycle_real_eh_lambda_0p0_gamma10",
}

# Use the existing gamma=5 sim cache for the median wealth path.
SIM_CACHE_FOR_WEALTH = ROOT / "figures" / "out" / "_pyramid_sim_lifecycle_real_eh_lambda_0p0_N10000_s42.npz"


def median_wealth_path_from_cache():
    if not SIM_CACHE_FOR_WEALTH.exists():
        raise FileNotFoundError(
            f"Need {SIM_CACHE_FOR_WEALTH.name} -- run figures/scripts/make_pyramid.py first."
        )
    print(f"Loading wealth path from {SIM_CACHE_FOR_WEALTH.name}", flush=True)
    d = np.load(SIM_CACHE_FOR_WEALTH, allow_pickle=False)
    alive = d["alive"].astype(bool)
    x = d["x"]
    n_age = x.shape[1]
    med = np.zeros(n_age)
    for t in range(n_age):
        m = alive[:, t]
        if not m.any():
            continue
        v = x[m, t]
        v = v[np.isfinite(v)]
        if v.size:
            med[t] = float(np.median(v))
    return med, np.asarray(d["ages"]).astype(int), int(d["retire_age"])


def policy_at_mean(bundle: pathlib.Path, median_wealth: np.ndarray):
    """Policy at the joint MEAN of the (z, financial-state) distribution.

    All discretised dimensions are even (n_z = 20, state-grid = 12^3) so no
    single grid point lies exactly at the unconditional mean. The mean lies
    between indices (n // 2 - 1) and (n // 2) on each axis. Multilinear
    interpolation at the joint midpoint of an even grid reduces to a uniform
    average over the 2x2x2x2 = 16 surrounding grid corners.
    """
    with open(bundle / "metadata.json") as f:
        meta = json.load(f)
    n_age, n_z, N_state, n_w = meta["shape"]

    z_corners = [n_z // 2 - 1, n_z // 2]

    state_grid_sizes = meta["run_config"]["discretization_config"]["state_grid_sizes"]
    n_cape, n_spr, n_y1 = state_grid_sizes
    stride_cape = n_spr * n_y1
    stride_spr  = n_y1
    state_corners = [
        i * stride_cape + j * stride_spr + k
        for i in [n_cape // 2 - 1, n_cape // 2]
        for j in [n_spr  // 2 - 1, n_spr  // 2]
        for k in [n_y1   // 2 - 1, n_y1   // 2]
    ]

    wealth_grid = np.load(bundle / "wealth_grid.npy")
    w_idx = np.array([
        int(np.argmin(np.abs(wealth_grid - w))) if np.isfinite(w) else 0
        for w in median_wealth
    ], dtype=np.int64)

    print(f"  loading policy from {bundle.name} ...", flush=True)
    with np.load(bundle / "policy_arrays.npz", allow_pickle=False) as f:
        S = f["S_mat"]
        B = f["B_mat"]
        S_avg = np.zeros((n_age, n_w))
        B_avg = np.zeros((n_age, n_w))
        n_combos = len(z_corners) * len(state_corners)
        for zi in z_corners:
            for sc in state_corners:
                S_avg += S[:, zi, sc, :]
                B_avg += B[:, zi, sc, :]
        S_avg /= n_combos
        B_avg /= n_combos

    alpha_s = S_avg[np.arange(n_age), w_idx]
    alpha_b = B_avg[np.arange(n_age), w_idx]
    alpha_bill = 1.0 - alpha_s - alpha_b
    return alpha_s, alpha_b, alpha_bill


def main():
    median_wealth, ages, retire_age = median_wealth_path_from_cache()
    print(f"  median wealth: age 22={median_wealth[0]:.2f}, "
          f"age 50={median_wealth[28]:.2f}, age 95={median_wealth[73]:.2f}", flush=True)

    data = {}
    for g in GAMMAS:
        a_s, a_b, a_bill = policy_at_mean(BUNDLE_DIRS[g], median_wealth)
        data[g] = {"alpha_s": a_s, "alpha_b": a_b, "alpha_bill": a_bill}
        gc.collect()

    # ── figure ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(
        3, 1, figsize=(TEXTWIDTH_IN, 5.6),
        sharex=True,
        gridspec_kw={"hspace": 0.22},
    )
    LW = 1.5

    for i, g in enumerate(GAMMAS):
        d = data[g]
        ax = axes[i]
        ax.plot(ages, d["alpha_s"],    color=COLORS["stocks"], lw=LW, label="Stocks")
        ax.plot(ages, d["alpha_b"],    color=COLORS["bonds"],  lw=LW, label="Bonds")
        ax.plot(ages, d["alpha_bill"], color=COLORS["bills"],  lw=LW, label="Bills")

        ax.set_title(rf"$\gamma = {g}$", fontsize=10)
        ax.axhline(0, color="#999999", lw=0.5)
        ax.axvline(retire_age, color="#999999", lw=0.5, ls="--")
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
        ax.set_ylim(-1.5, 2.5)
        ax.set_yticks([-1.0, 0.0, 1.0, 2.0])
        ax.yaxis.grid(True); ax.xaxis.grid(False)
        ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda y, _: rf"{int(round(y*100))}\%")
        )

    # Single shared y-axis label on the middle panel only.
    axes[1].set_ylabel("Portfolio share")

    axes[-1].legend(loc="best", frameon=False, fontsize=8, handlelength=1.4, ncol=3)
    axes[-1].set_xlabel("Age")
    axes[-1].set_xlim(25, int(ages.max()) - 1)

    out_dir = ROOT / "figures" / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "lab_lc_gamma_compare.pdf")
    fig.savefig(out_dir / "lab_lc_gamma_compare.png")
    plt.close()
    print(f"\nSaved -> {out_dir / 'lab_lc_gamma_compare.pdf'}")
    print(f"         {out_dir / 'lab_lc_gamma_compare.png'}")


if __name__ == "__main__":
    main()
