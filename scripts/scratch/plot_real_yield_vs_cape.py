"""
Real yield curve vs CAPE: visual co-movement check.

Source: data/var_dataset.csv (canonical AR(1)-matched 10y real-yield build).
  y_1       = 1-year real yield (Shiller R deflated by AR(1) one-step pi forecast)
  y_1 + spr = 10-year real yield (Shiller RLONG deflated by 10y avg pi forecast)
  cape      = -log Shiller CAPE  -> CAPE level recovered as exp(-cape)

Output: figures/real_yield_vs_cape.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[2]
DATA = HERE / "data" / "var_dataset.csv"
OUT = HERE / "figures" / "real_yield_vs_cape.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA)
df["y_short"] = df["y_1"] * 100.0
df["y_long"] = (df["y_1"] + df["spr"]) * 100.0
df["cape_level"] = np.exp(-df["cape"])  # canonical stores -log(CAPE)

corr_short = df["y_short"].corr(df["cape_level"])
corr_long = df["y_long"].corr(df["cape_level"])
corr_slope = df["spr"].corr(df["cape_level"])

fig, (ax_top, ax_bot) = plt.subplots(
    2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
)

ax2 = ax_top.twinx()
l1, = ax_top.plot(df["year"], df["y_short"], color="#1f77b4", lw=1.4, label="1y real yield")
l2, = ax_top.plot(df["year"], df["y_long"], color="#d62728", lw=1.4, label="10y real yield")
l3, = ax2.plot(df["year"], df["cape_level"], color="#2ca02c", lw=1.8, ls="--", label="CAPE (level)")

ax_top.axhline(0, color="black", lw=0.5, alpha=0.4)
ax_top.set_ylabel("Real yield (% p.a.)")
ax2.set_ylabel("CAPE ratio")
ax_top.set_title(
    f"Real yield curve vs CAPE  (1920-2011)\n"
    f"corr(CAPE, 1y) = {corr_short:+.2f}   "
    f"corr(CAPE, 10y) = {corr_long:+.2f}   "
    f"corr(CAPE, slope) = {corr_slope:+.2f}"
)
ax_top.legend(handles=[l1, l2, l3], loc="upper left", framealpha=0.9)
ax_top.grid(alpha=0.3)

ax_bot.plot(df["year"], df["spr"] * 100.0, color="#9467bd", lw=1.4)
ax_bot.axhline(0, color="black", lw=0.5, alpha=0.4)
ax_bot.set_ylabel("Real term spread\n(10y - 1y, pp)")
ax_bot.set_xlabel("Year")
ax_bot.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(OUT, dpi=140)
print(f"wrote {OUT}")
print(f"N = {len(df)}, range = {df['year'].min()}-{df['year'].max()}")
print(f"corr(CAPE, y_1)         = {corr_short:+.3f}")
print(f"corr(CAPE, y_1+spr)     = {corr_long:+.3f}")
print(f"corr(CAPE, spr)         = {corr_slope:+.3f}")

d_cape = df["cape_level"].diff()
d_ys = df["y_short"].diff()
d_yl = df["y_long"].diff()
print()
print("first differences (year-over-year changes):")
print(f"corr(d_CAPE, d_y_1)     = {d_cape.corr(d_ys):+.3f}")
print(f"corr(d_CAPE, d_y_10y)   = {d_cape.corr(d_yl):+.3f}")
