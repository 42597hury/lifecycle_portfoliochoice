"""figures/scripts/make_convergence.py — appendix Figures 1–2 of the thesis (grid convergence).

Appendix Figure 1: c/W vs W at age 45, bracket-center state cell, median
labour shock. Overlays the odd-grid refinement sequence g7, g9, g11 (all use
the same bracket center at u=0, so no interpolation artifact).

Appendix Figure 2: Step-to-step mean |Delta c/W| across the full refinement
sequence on a log-y axis. The final step (g11 -> ref) collapses by ~30x.

Both saved as PDF to figures/out/.
"""
from __future__ import annotations

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

# Repository root is two levels up; make the package importable.
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir, os.pardir))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from lifecycle.policy_io import load_policy_bundle  # noqa: E402

OUTDIR = os.path.join(_ROOT, "figures", "out")
os.makedirs(OUTDIR, exist_ok=True)

BUNDLES = [
    (r"$g_7\;(7^3)$",      "saved_runs/thesis_bundles/convergence/g7_nz16",   7),
    (r"$g_9\;(9^3)$",      "saved_runs/thesis_bundles/convergence/g9_nz18",   9),
    (r"$g_{11}\;(11^3)$",  "saved_runs/thesis_bundles/convergence/g11_nz20", 11),
]
BUNDLES = [(label, os.path.join(_ROOT, path), n) for label, path, n in BUNDLES]
START_AGE = 22


# ---------------- Figure 1 ----------------
fig, ax = plt.subplots(figsize=(6.0, 3.8))
for label, path, n in BUNDLES:
    C, S, B, _diag, meta = load_policy_bundle(path)
    wgrid = np.load(os.path.join(path, "wealth_grid.npy"))
    rc = meta["run_config"]
    disc = rc["discretization_config"]
    n_z = int(disc["n_z"])
    sizes = tuple(int(s) for s in disc["state_grid_sizes"])
    n_c, n_sp, n_y = sizes
    mid = n // 2
    state_idx = mid * n_sp * n_y + mid * n_y + mid  # bracket center for cholesky odd grids
    age_idx = 45 - START_AGE
    z_med = n_z // 2
    cw = np.asarray(C[age_idx, z_med, state_idx, :]) / np.maximum(wgrid, 1e-8)
    mask = (wgrid >= 0.1) & (wgrid <= 5.0)
    ax.plot(wgrid[mask], cw[mask], label=label, lw=1.6)

ax.set_xlabel(r"Wealth $W$ (multiples of AWI)")
ax.set_ylabel(r"Consumption share $c/W$")
ax.set_title(r"Policy at age 45, state-bracket center, median persistent income")
ax.grid(True, alpha=0.3)
ax.legend(loc="upper right", frameon=False)
fig.tight_layout()
out1 = os.path.join(OUTDIR, "fig_convergence_policy.pdf")
fig.savefig(out1)
print(f"wrote {out1}")
plt.close(fig)


# ---------------- Figure 2 ----------------
steps = [r"$g_7\to g_8$", r"$g_8\to g_9$", r"$g_9\to g_{10}$",
         r"$g_{10}\to g_{11}$", r"$g_{11}\to \mathrm{ref}$"]
vals = [0.0151, 0.0111, 0.0131, 0.0103, 0.0003]

fig, ax = plt.subplots(figsize=(6.0, 3.8))
ax.plot(range(len(vals)), vals, "o-", lw=1.6, markersize=8, color="C0")
ax.set_yscale("log")
ax.set_xticks(range(len(vals)))
ax.set_xticklabels(steps, rotation=15)
ax.set_ylabel(r"Mean $|\Delta(c/W)|$ at refinement step")
ax.set_title("Refinement step magnitude")
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
out2 = os.path.join(OUTDIR, "fig_convergence_step.pdf")
fig.savefig(out2)
print(f"wrote {out2}")
plt.close(fig)

print("DONE")
