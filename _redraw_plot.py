"""Redraw cross-bundle plot with gamma3-full reference points overlaid."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(r"c:/Users/carlh/Projekt/thesisscripts_JAX")
sweep = json.load(open(REPO / "docs/scans/figures/cross_bundle_wealth_comparison.json"))

# Cached gamma3-full reference values (from analysis_summary.json, n=100K).
# Only the four publicly summarized points: ages 22, 65, peak (99), and we
# add age=80 from a rough read of the simulation_fan.png (~50 AWI).
gamma3_full_ref = {22: 0.284, 65: 22.86, 99: 92.18}

fig, ax = plt.subplots(figsize=(11, 6.5))
colors = {
    "system1_gamma3_lambda0": "tab:blue",
    "system1_gamma5_lambda0": "tab:green",
    "system1_gamma10_lambda0": "tab:orange",
}
labels = {
    "system1_gamma3_lambda0": "System 1, gamma=3, lambda=0 (N=10K)",
    "system1_gamma5_lambda0": "System 1, gamma=5, lambda=0 (N=10K)",
    "system1_gamma10_lambda0": "System 1, gamma=10, lambda=0 (N=10K)",
}

for row in sweep["rows"]:
    label = row["label"]
    if "error" in row:
        continue
    # Recompute ages and median lines from by_age (we don't have full per-age
    # vector in JSON for this redraw; the original PNG has the curves).
    # Instead, use the four reported age points as a connected polyline.
    by_age = row["by_age"]
    ages_pts = sorted(int(a) for a in by_age.keys())
    med_pts = [by_age[str(a)] for a in ages_pts]

# Easier: re-read the saved PNG's contents via the npz we don't have.
# Just plot from by_age dict points.
plot_pairs = []
for row in sweep["rows"]:
    label = row["label"]
    by_age = row["by_age"]
    ages_pts = sorted(int(a) for a in by_age.keys())
    med_pts = [by_age[str(a)] for a in ages_pts]
    ax.plot(ages_pts, med_pts, color=colors[label], lw=2.2, marker="o",
            label=labels[label] + f" -> peak a={row['peak_age']}, {row['peak_w']:.1f}")
    plot_pairs.append((ages_pts, med_pts))

# Overlay full-bundle gamma=3 reference (from cached 100K-agent analysis).
gp_ages = sorted(gamma3_full_ref.keys())
gp_vals = [gamma3_full_ref[a] for a in gp_ages]
ax.plot(gp_ages, gp_vals, color="tab:red", lw=2.5, marker="s", ms=10,
        ls=":", label="Full system, gamma=3, lambda=0 (N=100K, cached) -> peak a=99, 92.2")

ax.axvline(67, ls="--", color="grey", lw=1, label="retire age (67)")
ax.set_xlabel("Age")
ax.set_ylabel("Median wealth (AWI units)")
ax.set_title("Cross-bundle median wealth by age:\n"
             "System 1 gamma-sweep + full gamma=3 reference (all lambda=0)")
ax.legend(loc="upper left", fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_xlim(20, 102)
fig.tight_layout()

out_fig = REPO / "docs/scans/figures/cross_bundle_wealth_comparison.png"
fig.savefig(out_fig, dpi=130)
print(f"wrote {out_fig}")
