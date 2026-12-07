"""
figures/scripts/make_ablation.py — Figure 5 of the thesis: predictability ablation.
Lifecycle portfolio shares for the four VAR systems at gamma=5, lambda=1.

  IID:                no predictability                  — dotted
  System 1 (+y_1):    bill yield only                    — dashdot
  System 2 (+spr):    bill yield + term spread           — dashed
  Full:               cape + spr + y_1                   — solid

Three vertically-stacked panels (Stocks / Bonds / Bills). Hue is preserved
across the thesis (matplotlib tab:blue / tab:red / tab:green); since this
figure lives at lambda = 1, lines use the deep tone (no alpha modulation,
matching the lambda = 1 lines in Figure 3).

Conditioning point mirrors figures/scripts/make_lifecycle.py:
  z      : multilinear midpoint over (n_z // 2 - 1, n_z // 2)
  state  : multilinear midpoint over the 2^k centre corners (k = state dim;
           IID has N_state = 1 so only the z-corner average applies)
  wealth : age-specific median simulated wealth, read from the cached
           gamma = 5 / lambda = 0 sim (same wealth conditioning as the
           lambda comparison figure, for cross-figure consistency).

Run: python figures/scripts/make_ablation.py
Output: figures/out/lab_ablation_systems.pdf + .png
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

from figures.style import apply, COLORS, TEXTWIDTH_IN

apply()

# ── model constants ───────────────────────────────────────────────────────────
START_AGE   = 22
RETIRE_AGE  = 67
DISPLAY_END = 98

# Bundle paths (all at gamma = 5, lambda = 1).
BUNDLE_DIRS = {
    "IID":   ROOT / "saved_runs" / "lifecycle_iid_real_eh_lambda_1p0",
    "+y_1":  ROOT / "saved_runs" / "thesis_bundles" / "lifecycle" / "system1" / "gamma5_lambda1p0",
    "+spr":  ROOT / "saved_runs" / "thesis_bundles" / "lifecycle" / "system2" / "gamma5_lambda1p0",
    "Full":  ROOT / "saved_runs" / "thesis_bundles" / "lifecycle" / "full"    / "gamma5_lambda1p0",
}
SYSTEM_ORDER = ["IID", "+y_1", "+spr", "Full"]
SYSTEM_LABEL = {
    "IID":  r"IID",
    "+y_1": r"$\mathrm{y}_{1}$",
    "+spr": r"$\mathrm{y}_{1} + \mathrm{spr}$",
    "Full": r"$\mathrm{y}_{1} + \mathrm{spr} + \mathrm{cape}$",
}

# Linestyle per system: weight rises with predictability content.
# Explicit (on, off) tuples in points — render uniformly in both plot and
# legend swatch (the matplotlib short-codes ":/-./--/-" scale with linewidth
# and can land mid-cycle in a short legend swatch, reading as dash+dot).
LINESTYLES = {
    "IID":  (0, (1, 2)),                # dotted
    "+y_1": (0, (4, 2, 1, 2)),          # dashdot
    "+spr": (0, (5, 2)),                # dashed
    "Full": "-",                         # solid
}

SIM_CACHE = ROOT / "figures" / "out" / "_pyramid_sim_lifecycle_real_eh_lambda_0p0_N10000_s42.npz"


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


# ── state corner enumeration (dimension-aware) ────────────────────────────────
def _state_centre_corners(sizes: tuple[int, ...]) -> list[int]:
    """Flat C-order indices of the 2^k centre corners across k state axes.
    For an axis of size 1, the single index 0 is used (degenerate axis collapses)."""
    axis_corners = [[0] if s == 1 else [s // 2 - 1, s // 2] for s in sizes]
    strides = []
    s = 1
    for n in reversed(sizes):
        strides.append(s)
        s *= n
    strides.reverse()
    out: list[int] = []
    def _rec(d: int, acc: int) -> None:
        if d == len(sizes):
            out.append(acc); return
        for ci in axis_corners[d]:
            _rec(d + 1, acc + ci * strides[d])
    _rec(0, 0)
    return out


# ── policy at conditioning point ──────────────────────────────────────────────
def policy_at_mean(bundle: pathlib.Path, median_wealth: np.ndarray):
    """Returns (alpha_s, alpha_b, alpha_bill) over all model ages."""
    with open(bundle / "metadata.json") as f:
        meta = json.load(f)
    n_age, n_z, N_state, n_w = meta["shape"]
    sizes = tuple(meta["run_config"]["discretization_config"]["state_grid_sizes"])
    z_corners = [n_z // 2 - 1, n_z // 2]
    state_corners = _state_centre_corners(sizes)

    wealth_grid = np.load(bundle / "wealth_grid.npy")
    w_idx = np.array([
        int(np.argmin(np.abs(wealth_grid - w))) if np.isfinite(w) else 0
        for w in median_wealth
    ], dtype=np.int64)

    print(f"  loading policy from {bundle.relative_to(ROOT)} ...", flush=True)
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


# ── load all 4 systems ────────────────────────────────────────────────────────
med_w = median_wealth_path()

shares: dict[str, dict[str, np.ndarray]] = {}
for sys_name in SYSTEM_ORDER:
    a_s, a_b, a_bill = policy_at_mean(BUNDLE_DIRS[sys_name], med_w)
    shares[sys_name] = {"stocks": a_s, "bonds": a_b, "bills": a_bill}

# Trim to display range (drop terminal-age boundary artefact at age 99).
end_idx = DISPLAY_END - START_AGE + 1
ages = np.arange(START_AGE, DISPLAY_END + 1)
for s in shares:
    for k in shares[s]:
        shares[s][k] = shares[s][k][:end_idx]


# ── plot ──────────────────────────────────────────────────────────────────────
LARGE_H = 6.4   # full-page figure block, leaving ~2.5in for caption + notes
fig, axes = plt.subplots(
    3, 1, figsize=(TEXTWIDTH_IN, LARGE_H),
    sharex=True,
    gridspec_kw={"hspace": 0.22},
)

# Per-panel y-axis: stocks/bonds mostly positive, bills mostly negative.
ASSET_PANELS = [
    ("stocks", "Stocks", (-0.2, 1.2), [0.0, 0.5, 1.0]),
    ("bonds",  "Bonds",  (-0.2, 1.6), [0.0, 0.5, 1.0, 1.5]),
    ("bills",  "Bills",  (-1.4, 0.4), [-1.0, -0.5, 0.0]),
]
LW = 1.8

for ax, (asset_key, asset_label, ylim, yticks) in zip(axes, ASSET_PANELS):
    for sys_name in SYSTEM_ORDER:
        ax.plot(
            ages, shares[sys_name][asset_key],
            color=COLORS[asset_key],
            lw=LW,
            linestyle=LINESTYLES[sys_name],
            solid_capstyle="round",
        )
    ax.set_title(asset_label, fontsize=10)
    ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True)
    ax.axhline(0.0, color="#999999", lw=0.7, zorder=1)
    ax.axvline(RETIRE_AGE, color="#999999", lw=0.5, ls="--", zorder=1)
    ax.set_xlim(START_AGE, DISPLAY_END)
    ax.set_ylim(*ylim)
    ax.yaxis.grid(True); ax.xaxis.grid(False)
    ax.set_yticks(yticks)
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda y, _: rf"{int(round(y * 100))}\%")
    )

axes[1].set_ylabel("Portfolio share")
axes[-1].set_xlabel("Age")

# Legend: one row on the top panel; neutral gray so linestyle encodes system.
legend_handles = [
    Line2D([0], [0], color="#555555", lw=LW,
           linestyle=LINESTYLES[sys_name], label=SYSTEM_LABEL[sys_name])
    for sys_name in SYSTEM_ORDER
]
axes[0].legend(
    handles=legend_handles,
    loc="upper right",
    frameon=False,
    fontsize=8,
    handlelength=3.6,
    handletextpad=0.5,
    columnspacing=1.4,
    ncol=4,
)

# ── save ──────────────────────────────────────────────────────────────────────
out = ROOT / "figures" / "out"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "lab_ablation_systems.pdf")
fig.savefig(out / "lab_ablation_systems.png")
plt.close()
print(f"\nSaved -> {out / 'lab_ablation_systems.pdf'}")
print(f"         {out / 'lab_ablation_systems.png'}")
