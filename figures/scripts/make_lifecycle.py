"""
figures/scripts/make_lifecycle.py — Figure 3 of the thesis: single-panel lifecycle portfolio
shares for gamma=5 across the three lambda values. Color intensity (alpha)
encodes lambda: faint at lambda=0, vivid at lambda=1.

Conditioning point matches figures/scripts/make_gamma_compare.py:
  z      : multilinear midpoint over indices (n_z // 2 - 1, n_z // 2)
  state  : multilinear midpoint over the 2x2x2 state-grid corners
           (i.e., 8 corners around the joint mean of cape, spr, y_1)
  wealth : grid index closest to the median simulated wealth at each age,
           read from the cached gamma=5 / lambda=0 forward sim.

Run: python figures/scripts/make_lifecycle.py
Output: figures/out/lab_lc_gamma5.pdf + .png
"""

import json
import pathlib
import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

ROOT = pathlib.Path(__file__).resolve().parents[2]   # repository root
sys.path.insert(0, str(ROOT))

from figures.style import apply, COLORS, TEXTWIDTH_IN, HEIGHT_LC

apply()

# ── model constants ───────────────────────────────────────────────────────────
START_AGE   = 22
RETIRE_AGE  = 67
DISPLAY_END = 98

# Bundles (gamma = 5; the baseline gamma has no suffix in the directory name).
BUNDLE_DIRS = {
    0.0: ROOT / "saved_runs" / "lifecycle_real_eh_lambda_0p0",
    0.5: ROOT / "saved_runs" / "lifecycle_real_eh_lambda_0p5",
    1.0: ROOT / "saved_runs" / "lifecycle_real_eh_lambda_1p0",
}
SIM_CACHE = ROOT / "figures" / "out" / "_pyramid_sim_lifecycle_real_eh_lambda_0p0_N10000_s42.npz"

ALPHAS = {0.0: 0.35, 0.5: 0.65, 1.0: 1.0}
LBLS   = {0.0: r"$\lambda = 0$", 0.5: r"$\lambda = 0.5$", 1.0: r"$\lambda = 1$"}


# ── median wealth path from sim cache ─────────────────────────────────────────
def median_wealth_path() -> np.ndarray:
    if not SIM_CACHE.exists():
        raise FileNotFoundError(
            f"Need {SIM_CACHE.name} -- run figures/scripts/make_pyramid.py first to populate the cache."
        )
    print(f"Loading wealth path from {SIM_CACHE.name}", flush=True)
    d = np.load(SIM_CACHE, allow_pickle=False)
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
    return med


# ── policy at the joint (z, financial-state) mean for each age ────────────────
def policy_at_mean(bundle: pathlib.Path, median_wealth: np.ndarray):
    """Returns (alpha_s, alpha_b, alpha_bill) over all model ages."""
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

    alpha_s    = S_avg[np.arange(n_age), w_idx]
    alpha_b    = B_avg[np.arange(n_age), w_idx]
    alpha_bill = 1.0 - alpha_s - alpha_b
    return alpha_s, alpha_b, alpha_bill


# ── load all 3 lambda variants ────────────────────────────────────────────────
med_w = median_wealth_path()

shares: dict[float, dict[str, np.ndarray]] = {}
for lam, bdir in BUNDLE_DIRS.items():
    a_s, a_b, a_bill = policy_at_mean(bdir, med_w)
    shares[lam] = {"stocks": a_s, "bonds": a_b, "bills": a_bill}

# Trim to display range (drop terminal-age boundary artefact at age 99).
end_idx = DISPLAY_END - START_AGE + 1   # 77
ages = np.arange(START_AGE, DISPLAY_END + 1)
for lam in shares:
    for k in shares[lam]:
        shares[lam][k] = shares[lam][k][:end_idx]


# ── plot ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN, HEIGHT_LC))

# Bordered look.
ax.spines["top"].set_visible(True)
ax.spines["right"].set_visible(True)

# Reference lines.
ax.axhline(0.0, color="#999999", lw=0.7, zorder=2)
ax.axvline(RETIRE_AGE, color="#999999", lw=0.5, ls="--", zorder=2)

LW = 1.8
for lam in BUNDLE_DIRS:
    a = ALPHAS[lam]
    for asset in ("stocks", "bonds", "bills"):
        ax.plot(ages, shares[lam][asset],
                color=COLORS[asset], alpha=a, lw=LW, zorder=3)

# ── axes ──────────────────────────────────────────────────────────────────────
ax.set_xlabel("Age")
ax.set_ylabel("Portfolio share")
ax.set_xlim(START_AGE, DISPLAY_END)
ax.set_ylim(-1.5, 1.5)
ax.yaxis.grid(True)
ax.xaxis.grid(False)
ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
ax.yaxis.set_major_formatter(
    mticker.FuncFormatter(lambda y, _: rf"{int(round(y * 100))}\%")
)

# ── legend ────────────────────────────────────────────────────────────────────
# 3 columns (one per asset), placed at lower-right.
# Each column reads top-down:
#   **Asset**            (bold header, no marker, on its own row)
#   lambda = 0           (lightest line)
#   lambda = 0.5         (medium line)
#   lambda = 1           (darkest line)
# matplotlib legend fills COLUMN-major by default, so handles are ordered
# column-by-column: each asset's block is contiguous in the handle list.
asset_names = [("stocks", "Stocks"), ("bonds", "Bonds"), ("bills", "Bills")]
handles, labels = [], []
for asset, name in asset_names:
    handles.append(Line2D([0], [0], color="none"))
    labels.append(rf"\textbf{{{name}}}")
    for lam in BUNDLE_DIRS:
        handles.append(
            Line2D([0], [0], color=COLORS[asset], alpha=ALPHAS[lam], lw=LW)
        )
        labels.append(LBLS[lam])

ax.legend(
    handles, labels,
    ncol=3,
    frameon=False,
    loc="lower right",
    handlelength=1.4,
    handletextpad=0.5,
    columnspacing=1.4,
    borderpad=0.4,
    labelspacing=0.3,
    fontsize=8,
)

# ── save ──────────────────────────────────────────────────────────────────────
out = ROOT / "figures" / "out"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "lab_lc_gamma5.pdf")
fig.savefig(out / "lab_lc_gamma5.png")
plt.close()
print(f"\nSaved -> {out / 'lab_lc_gamma5.pdf'}")
print(f"         {out / 'lab_lc_gamma5.png'}")
