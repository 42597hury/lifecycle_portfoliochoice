"""Bakhvalov grid v2 — proper density-weighted monitor.

Monitor M(W) = sqrt(mu(W) * |V''(W)|) where mu(W) is total simulated wealth
density across all ages + a small floor to prevent tail collapse.
"""
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lifecycle.policy_io import load_policy_bundle
from lifecycle.precompute import build_model, build_precompute
from lifecycle.var import build_iid_var_config
from lifecycle.model import DiscretizationConfig
from lifecycle.simulation import simulate_lifecycle
from scipy.ndimage import uniform_filter1d
from scipy.integrate import cumulative_trapezoid

C, S, B, _, metadata = load_policy_bundle(
    "saved_runs/ablations/system_i_grid7_nz70_calib1")
rc = metadata["run_config"]
disc_dict = rc["discretization_config"]
def lt(v): return tuple(lt(x) for x in v) if isinstance(v, list) else v
tuple_fields = {"state_grid_sizes","n_state_quad_nodes","n_ret_nodes_1d",
                 "state_n_stds","ret_lobatto_Z","state_lobatto_Z"}
disc = DiscretizationConfig(**{k: (lt(v) if k in tuple_fields else v)
                                for k, v in disc_dict.items()
                                if k in DiscretizationConfig._fields})
var_config, _, _ = build_iid_var_config(csv_path="data/var_dataset.csv")
model = build_model(rc["base_config"], var_config, verbose=False)
pc = build_precompute(model, disc, verbose=False)
w = np.asarray(pc.wealth_grid)


def d2_along_w(arr_4d, w_grid):
    hL = w_grid[1:-1] - w_grid[:-2]
    hR = w_grid[2:] - w_grid[1:-1]
    return 2 * ((arr_4d[..., 2:] - arr_4d[..., 1:-1]) / hR
                - (arr_4d[..., 1:-1] - arr_4d[..., :-2]) / hL) / (hL + hR)


d2C = np.abs(d2_along_w(C, w))
d2S = np.abs(d2_along_w(S, w))
d2B = np.abs(d2_along_w(B, w))

print("Simulating for wealth density...", flush=True)
sim = simulate_lifecycle(C, S, B, pc, model, n_simulations=10_000,
                          initial_wealth=0.1, initial_z="stationary",
                          initial_state="median", seed=42, verbose=False)
sim_x = np.asarray(sim["x"]); sim_alive = np.asarray(sim["alive"])

n_age, n_z, n_state, n_w = C.shape

# Build TOTAL density per wealth bin (summed over all ages and households)
# Per UNIT wealth (not per bin) so it's interpretable as a probability density.
mu_w = np.zeros(n_w)
for t in range(n_age):
    m = sim_alive[:, t]
    if not m.any(): continue
    wp = sim_x[m, t]
    idx = np.clip(np.searchsorted(w, wp, side="right") - 1, 0, n_w - 2)
    frac = np.clip((wp - w[idx]) / (w[idx + 1] - w[idx]), 0, 1)
    np.add.at(mu_w, idx, 1 - frac)
    np.add.at(mu_w, idx + 1, frac)

# Convert from per-bin counts to per-AWI density by dividing by the local h
# (so the density is interpretable across the log-spaced grid)
local_h = np.empty(n_w)
local_h[1:-1] = 0.5 * (w[2:] - w[:-2])
local_h[0] = w[1] - w[0]
local_h[-1] = w[-1] - w[-2]
mu_per_awi = mu_w / local_h
mu_per_awi /= mu_per_awi.sum() * local_h.mean()  # normalize

print("\n=== Simulated wealth-density across ALL ages ===")
print(f"{'wealth band':>30} {'sim mass %':>12}")
total_mass = mu_w.sum()
for label, lo, hi in [
    ("W < 1 AWI (<$54k)", 0, 1.0),
    ("1-5 AWI ($54-270k)", 1.0, 5.0),
    ("5-20 AWI ($270k-$1.1M)", 5.0, 20.0),
    ("20-50 AWI ($1.1-$2.7M)", 20.0, 50.0),
    ("50-200 AWI ($2.7-$10.8M)", 50.0, 200.0),
    ("200-750 AWI ($10.8-$40.6M)", 200.0, 750.0),
]:
    mask = (w >= lo) & (w < hi)
    band_mass = mu_w[mask].sum()
    print(f"{label:>30} {band_mass/total_mass*100:>11.2f}%")

# Density-weighted curvature aggregation
# d2 has shape (78, 70, 7, 178). Average over z and state uniformly. For age,
# weight by per-age stationary density at this wealth bin.
mu_age_w = np.zeros((n_age, n_w))
for t in range(n_age):
    m = sim_alive[:, t]
    if not m.any(): continue
    wp = sim_x[m, t]
    idx = np.clip(np.searchsorted(w, wp, side="right") - 1, 0, n_w - 2)
    frac = np.clip((wp - w[idx]) / (w[idx + 1] - w[idx]), 0, 1)
    np.add.at(mu_age_w[t], idx, 1 - frac)
    np.add.at(mu_age_w[t], idx + 1, frac)
mu_age_w_int = mu_age_w[:, 1:-1]
# Mean across (z, state)
d2C_a = d2C.mean(axis=(1, 2))   # (78, 178)
d2S_a = d2S.mean(axis=(1, 2))
d2B_a = d2B.mean(axis=(1, 2))
# Multi-policy: max-of-normalized
norm_C = float(np.median(np.abs(C[C > 0])))
norm_S = float(np.median(np.abs(S))); norm_B = float(np.median(np.abs(B)))
d2_a = np.maximum.reduce([d2C_a / norm_C**2,
                           d2S_a / norm_S**2,
                           d2B_a / norm_B**2])  # (78, 178)
# Density-weighted average curvature at each (W) — this is E[|V''| | mu]
mu_age_sum_w = mu_age_w_int.sum(axis=0)
d2_avg_w = (d2_a * mu_age_w_int).sum(axis=0) / np.maximum(mu_age_sum_w, 1e-30)
# Total wealth density (already computed as mu_w)
mu_w_int = mu_w[1:-1]
mu_w_int_norm = mu_w_int / max(mu_w_int.sum(), 1e-30)

# Proper Bakhvalov monitor: M(W) = sqrt(density(W) * curvature(W))
# This is the density-weighted L2 error per cell, which equidistribution targets.
d2_smooth = uniform_filter1d(d2_avg_w, size=9, mode="nearest")

# FLOOR to prevent collapse: monitor should never drop below ~5% of max
mu_floor_frac = 0.01
floor_value = mu_floor_frac * mu_w_int.max()
mu_w_int_floored = np.maximum(mu_w_int, floor_value)
mu_w_int_floored = mu_w_int_floored / mu_w_int_floored.sum()

# Combined monitor
M = np.sqrt(mu_w_int_floored * d2_smooth + 1e-30)

w_int = w[1:-1]
F = cumulative_trapezoid(M, w_int, initial=0.0)
F_max = F[-1]
N = 180
target = np.linspace(0, F_max, N)
new_grid = np.interp(target, F, w_int)
new_grid[0] = w[0]; new_grid[-1] = w[-1]

print(f"\n=== Bakhvalov v2 grid: density-weighted with {mu_floor_frac:.0%} density floor ===\n")

print("Spacing pattern:")
print(f"{'i':>4} {'W (AWI)':>10} {'W ($k)':>10} "
      f"{'step (AWI)':>11} {'log step':>11} {'ratio':>7}")
log_steps = np.diff(w)
new_steps = np.diff(new_grid)
for i in [0, 1, 2, 5, 10, 15, 20, 30, 50, 70, 90, 110, 130, 150, 165, 170, 175, 178, 179]:
    if i >= len(new_grid): continue
    step = new_steps[i] if i < len(new_steps) else 0
    log_step = log_steps[i] if i < len(log_steps) else 0
    ratio = step / log_step if log_step > 0 else 0
    print(f"{i:>4} {new_grid[i]:>10.4f} {new_grid[i]*54.1:>10.1f} "
          f"{step:>11.4f} {log_step:>11.4f} {ratio:>6.2f}x")

print("\nNode count by wealth band:")
print(f"{'band':>30} {'log':>5} {'Bakhv v2':>9} {'change':>8} {'sim mass':>10}")
for label, lo, hi in [
    ("W < 1 AWI (<$54k)", 0, 1.0),
    ("1-5 AWI ($54-270k)", 1.0, 5.0),
    ("5-20 AWI ($270k-$1.1M)", 5.0, 20.0),
    ("20-50 AWI ($1.1-$2.7M)", 20.0, 50.0),
    ("50-200 AWI ($2.7-$10.8M)", 50.0, 200.0),
    ("200-750 AWI ($10.8-$40.6M)", 200.0, 750.0),
]:
    log_n = int(((w >= lo) & (w < hi)).sum())
    bak_n = int(((new_grid >= lo) & (new_grid < hi)).sum())
    mass_pct = mu_w[(w >= lo) & (w < hi)].sum() / total_mass * 100
    print(f"{label:>30} {log_n:>5} {bak_n:>9} {bak_n-log_n:>+8} {mass_pct:>9.1f}%")

new_f32 = new_grid.astype(np.float32)
print(f"\nf32 min step: {np.diff(new_f32).min():.6f} AWI; "
      f"min step (f64): {new_steps.min():.6f} AWI = ${new_steps.min()*54.1*1000:.0f}; "
      f"max step: {new_steps.max():.4f} AWI = ${new_steps.max()*54.1/1000:.2f}M")
