"""Bakhvalov grid v3 — density weighted by MID-AGE households only.

Density excludes the early-working transient (where everyone starts at $5k)
and the late retirement (small samples). Uses ages 40-80 as the relevance
window. Captures where the household population actually lives most of life.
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

print("Simulating 100k households for wealth density (mid-age window)...", flush=True)
sim = simulate_lifecycle(C, S, B, pc, model, n_simulations=100_000,
                          initial_wealth=0.1, initial_z="stationary",
                          initial_state="median", seed=42, verbose=False)
sim_x = np.asarray(sim["x"]); sim_alive = np.asarray(sim["alive"])
ages = np.asarray(sim["ages"])
n_age, n_z, n_state, n_w = C.shape

# Density restricted to mid-age window: 40-80
MID_AGE_LO, MID_AGE_HI = 40, 80
age_mask = (ages >= MID_AGE_LO) & (ages <= MID_AGE_HI)

mu_w_mid = np.zeros(n_w)
for t in range(n_age):
    if not age_mask[t]: continue
    m = sim_alive[:, t]
    if not m.any(): continue
    wp = sim_x[m, t]
    idx = np.clip(np.searchsorted(w, wp, side="right") - 1, 0, n_w - 2)
    frac = np.clip((wp - w[idx]) / (w[idx + 1] - w[idx]), 0, 1)
    np.add.at(mu_w_mid, idx, 1 - frac)
    np.add.at(mu_w_mid, idx + 1, frac)
total_mass = mu_w_mid.sum()

print(f"\n=== Mid-age (ages {MID_AGE_LO}-{MID_AGE_HI}) wealth density ===")
print(f"{'wealth band':>30} {'mid-age %':>12}")
for label, lo, hi in [
    ("W < 1 AWI (<$54k)", 0, 1.0),
    ("1-5 AWI ($54-270k)", 1.0, 5.0),
    ("5-20 AWI ($270k-$1.1M)", 5.0, 20.0),
    ("20-50 AWI ($1.1-$2.7M)", 20.0, 50.0),
    ("50-200 AWI ($2.7-$10.8M)", 50.0, 200.0),
    ("200-750 AWI ($10.8-$40.6M)", 200.0, 750.0),
]:
    mask = (w >= lo) & (w < hi)
    band_mass = mu_w_mid[mask].sum()
    print(f"{label:>30} {band_mass/total_mass*100:>11.2f}%")

# Curvature aggregation: mid-ages weighted by density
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
# Zero out non-mid-age rows
mu_age_w_int_mid = mu_age_w_int.copy()
mu_age_w_int_mid[~age_mask, :] = 0.0

d2C_a = d2C.mean(axis=(1, 2))
d2S_a = d2S.mean(axis=(1, 2))
d2B_a = d2B.mean(axis=(1, 2))
norm_C = float(np.median(np.abs(C[C > 0])))
norm_S = float(np.median(np.abs(S))); norm_B = float(np.median(np.abs(B)))
d2_a = np.maximum.reduce([d2C_a / norm_C**2,
                           d2S_a / norm_S**2,
                           d2B_a / norm_B**2])
mu_age_sum_w = mu_age_w_int_mid.sum(axis=0)
d2_avg_w = (d2_a * mu_age_w_int_mid).sum(axis=0) / np.maximum(mu_age_sum_w, 1e-30)
mu_w_mid_int = mu_w_mid[1:-1]
mu_w_mid_int_norm = mu_w_mid_int / max(mu_w_mid_int.sum(), 1e-30)

d2_smooth = uniform_filter1d(d2_avg_w, size=9, mode="nearest")

# Floor density at 1% of max to prevent tail collapse
mu_floor_frac = 0.01
floor_value = mu_floor_frac * mu_w_mid_int.max()
mu_floored = np.maximum(mu_w_mid_int, floor_value)
mu_floored = mu_floored / mu_floored.sum()

M = np.sqrt(mu_floored * d2_smooth + 1e-30)

w_int = w[1:-1]
F = cumulative_trapezoid(M, w_int, initial=0.0)
F_max = F[-1]
N = 180
target = np.linspace(0, F_max, N)
new_grid = np.interp(target, F, w_int)
new_grid[0] = w[0]; new_grid[-1] = w[-1]

print(f"\n=== Bakhvalov v3 grid: mid-age weighted (ages {MID_AGE_LO}-{MID_AGE_HI}) ===\n")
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
print(f"{'band':>30} {'log':>5} {'v2 (full)':>10} {'v3 (mid)':>10} {'mid mass':>10}")
# load v2 for comparison: we don't have it but we know its rough numbers
# Just print v3 vs log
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
    mass_pct = mu_w_mid[(w >= lo) & (w < hi)].sum() / total_mass * 100
    print(f"{label:>30} {log_n:>5} {'(76)':>10} {bak_n:>10} {mass_pct:>9.1f}%")

new_f32 = new_grid.astype(np.float32)
print(f"\nf32 min step: {np.diff(new_f32).min():.6f} AWI; "
      f"f64 min step: {new_steps.min():.6f} AWI = ${new_steps.min()*54.1*1000:.0f}; "
      f"max step: {new_steps.max():.4f} AWI = ${new_steps.max()*54.1/1000:.2f}M")
