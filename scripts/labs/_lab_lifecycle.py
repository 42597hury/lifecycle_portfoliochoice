"""
_lab_lifecycle.py — Lab: retirement portfolio shares vs age for 3 theta values.

Loads real policy bundles (test_retire_real_eh_lambda_*).
Plots stocks / bonds / bills by age (67-99), one shaded line per theta per asset.

Run: python _lab_lifecycle.py
Output: figures/out/lab_lc_retirement.pdf + .png
"""

import os, sys, pathlib
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from figures.style import apply, COLORS, THETAS, THETA_ALPHA, THETA_LBLS, TEXTWIDTH_IN, HEIGHT_LC

apply()

# ── model constants ───────────────────────────────────────────────────────────
START_AGE    = 22
RETIRE_AGE   = 67
DISPLAY_END  = 98     # trim terminal age 99 (boundary-condition artifact)
N_AGE_FULL   = 78
RET_IDX      = RETIRE_AGE - START_AGE                  # = 45
END_IDX      = DISPLAY_END - START_AGE + 1             # = 77 (exclusive)
AGES         = np.arange(RETIRE_AGE, DISPLAY_END + 1)  # 67..98

# Wealth grid index to condition on.
# Index 49 = median of 100-point log1p grid (~5 AWI), a representative middle wealth.
W_IDX = 49

# ── bundle paths ──────────────────────────────────────────────────────────────
BUNDLE_DIRS = {
    0.0: "saved_runs/test_retire_real_eh_lambda_0p0",
    0.5: "saved_runs/test_retire_real_eh_lambda_0p5",
    1.0: "saved_runs/test_retire_real_eh_lambda_1p0",
}


def load_retirement_shares(bundle_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (alpha_s, alpha_b) averaged over z- and VAR-state at median wealth.

    Arrays are shaped (n_retire_ages,) = (33,) for ages 67-99.
    Loads S_mat and B_mat one at a time to avoid triple-array peak RAM.
    """
    path = pathlib.Path(bundle_dir) / "policy_arrays.npz"
    print(f"  Loading {path} ...", flush=True)
    with np.load(path, allow_pickle=False) as f:
        # shape [78, 20, 1728, 100] -> slice [RET_IDX:END_IDX], mean over z+state at median wealth
        s_raw  = f["S_mat"][RET_IDX:END_IDX, :, :, W_IDX]   # [32, 20, 1728]
        alpha_s = s_raw.mean(axis=(1, 2))                    # [32]
        b_raw  = f["B_mat"][RET_IDX:END_IDX, :, :, W_IDX]
        alpha_b = b_raw.mean(axis=(1, 2))
    return alpha_s, alpha_b


# ── load all three theta variants ─────────────────────────────────────────────
print("Loading policy bundles (this takes ~30-60s per file) ...", flush=True)
shares: dict[float, dict[str, np.ndarray]] = {}
for theta, bdir in BUNDLE_DIRS.items():
    alpha_s, alpha_b = load_retirement_shares(bdir)
    shares[theta] = {
        "stocks": alpha_s,
        "bonds":  alpha_b,
        "bills":  1.0 - alpha_s - alpha_b,
    }
    print(f"  theta={theta}: stocks=[{alpha_s.min():.2f},{alpha_s.max():.2f}]  "
          f"bonds=[{alpha_b.min():.2f},{alpha_b.max():.2f}]  "
          f"bills=[{(1-alpha_s-alpha_b).min():.2f},{(1-alpha_s-alpha_b).max():.2f}]")

# ── plot ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN, HEIGHT_LC))

# zero reference line (drawn under data)
ax.axhline(0.0, color="#999999", lw=0.7, zorder=2)

LW = 1.8
for i, theta in enumerate(THETAS):
    for asset in ("stocks", "bonds", "bills"):
        ax.plot(AGES, shares[theta][asset],
                color=COLORS[asset], alpha=THETA_ALPHA[i],
                lw=LW, zorder=3)

# ── axes ──────────────────────────────────────────────────────────────────────
ax.set_xlabel("Age")
ax.set_ylabel("Portfolio share")
ax.set_xlim(RETIRE_AGE, DISPLAY_END)
ax.set_ylim(-0.5, 1.0)
ax.yaxis.grid(True)
ax.xaxis.grid(False)

# y-axis: percentage labels, ticks every 25%
ax.yaxis.set_major_locator(mticker.MultipleLocator(0.25))
ax.yaxis.set_major_formatter(
    mticker.FuncFormatter(lambda y, _: rf"{int(round(y * 100))}\%")
)

# ── legend ────────────────────────────────────────────────────────────────────
# 3x3 grid: rows = asset, cols = theta.
# Build handles in row-major order so ncol=3 produces the right layout.
handles, labels = [], []
asset_names = {"stocks": "Stocks", "bonds": "Bonds", "bills": "Bills"}
for asset, name in asset_names.items():
    for i, tlbl in enumerate(THETA_LBLS):
        handles.append(Line2D([0], [0], color=COLORS[asset],
                              alpha=THETA_ALPHA[i], lw=LW))
        label = rf"\textbf{{{name}}},\ {tlbl}" if i == 0 else tlbl
        labels.append(label)

ax.legend(
    handles, labels,
    ncol=3,
    frameon=False,
    loc="best",
    handlelength=1.4,
    handletextpad=0.5,
    columnspacing=1.2,
    borderpad=0.4,
)

# ── save ──────────────────────────────────────────────────────────────────────
out = pathlib.Path("figures/out")
out.mkdir(parents=True, exist_ok=True)

fig.savefig(out / "lab_lc_retirement.pdf")
fig.savefig(out / "lab_lc_retirement.png")
plt.close()
print(f"\nSaved -> {out / 'lab_lc_retirement.pdf'}")
print(f"         {out / 'lab_lc_retirement.png'}")
