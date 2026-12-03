"""Compare three Bakhvalov density-weighting choices at iw=1 AWI:
  v3-mid: ages 40-80 panel
  v4-45:  age 45 snapshot only
  v4-67:  age 67 (retirement) snapshot only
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
    hL = w_grid[1:-1] - w_grid[:-2]; hR = w_grid[2:] - w_grid[1:-1]
    return 2*((arr_4d[..., 2:] - arr_4d[..., 1:-1])/hR
               - (arr_4d[..., 1:-1] - arr_4d[..., :-2])/hL)/(hL+hR)


print("Simulating 100k at iw=1 AWI...", flush=True)
sim = simulate_lifecycle(C, S, B, pc, model, n_simulations=100_000,
                          initial_wealth=1.0, initial_z="stationary",
                          initial_state="median", seed=42, verbose=False)
sim_x = np.asarray(sim["x"]); sim_alive = np.asarray(sim["alive"])
ages = np.asarray(sim["ages"])
n_age, n_z, n_state, n_w = C.shape

d2C = np.abs(d2_along_w(C, w))
d2S = np.abs(d2_along_w(S, w))
d2B = np.abs(d2_along_w(B, w))
norm_C = float(np.median(np.abs(C[C > 0])))
norm_S = float(np.median(np.abs(S))); norm_B = float(np.median(np.abs(B)))


def build_grid(age_window):
    if isinstance(age_window, tuple):
        mask = (ages >= age_window[0]) & (ages <= age_window[1])
    else:
        mask = (ages == age_window)

    mu_w = np.zeros(n_w)
    for t in range(n_age):
        if not mask[t]: continue
        m = sim_alive[:, t]
        if not m.any(): continue
        wp = sim_x[m, t]
        idx = np.clip(np.searchsorted(w, wp, side="right") - 1, 0, n_w - 2)
        frac = np.clip((wp - w[idx]) / (w[idx + 1] - w[idx]), 0, 1)
        np.add.at(mu_w, idx, 1 - frac)
        np.add.at(mu_w, idx + 1, frac)

    # Curvature aggregation matches the density window
    mu_age_w = np.zeros((n_age, n_w))
    for t in range(n_age):
        m = sim_alive[:, t]
        if not m.any(): continue
        wp = sim_x[m, t]
        idx = np.clip(np.searchsorted(w, wp, side="right") - 1, 0, n_w - 2)
        frac = np.clip((wp - w[idx]) / (w[idx + 1] - w[idx]), 0, 1)
        np.add.at(mu_age_w[t], idx, 1 - frac)
        np.add.at(mu_age_w[t], idx + 1, frac)
    mu_age_w_int = mu_age_w[:, 1:-1].copy()
    mu_age_w_int[~mask, :] = 0.0

    d2C_a = d2C.mean(axis=(1, 2)); d2S_a = d2S.mean(axis=(1, 2)); d2B_a = d2B.mean(axis=(1, 2))
    d2_a = np.maximum.reduce([d2C_a/norm_C**2, d2S_a/norm_S**2, d2B_a/norm_B**2])
    mu_age_sum_w = mu_age_w_int.sum(axis=0)
    d2_avg_w = (d2_a * mu_age_w_int).sum(axis=0) / np.maximum(mu_age_sum_w, 1e-30)
    mu_w_int = mu_w[1:-1]

    d2_smooth = uniform_filter1d(d2_avg_w, size=9, mode="nearest")
    floor_value = 0.01 * mu_w_int.max()
    mu_floored = np.maximum(mu_w_int, floor_value)
    mu_floored = mu_floored / mu_floored.sum()
    M = np.sqrt(mu_floored * d2_smooth + 1e-30)

    w_int = w[1:-1]
    F = cumulative_trapezoid(M, w_int, initial=0.0)
    target = np.linspace(0, F[-1], 180)
    grid = np.interp(target, F, w_int)
    grid[0] = w[0]; grid[-1] = w[-1]
    return grid, mu_w


print("\nBuilding three grids...", flush=True)
grid_mid, mu_mid = build_grid((40, 80))
grid_45, mu_45 = build_grid(45)
grid_67, mu_67 = build_grid(67)

bands = [
    ("<$54k (kink)", 0, 1.0),
    ("$54-270k", 1.0, 5.0),
    ("$270k-$1.1M", 5.0, 20.0),
    ("$1.1-2.7M", 20.0, 50.0),
    ("$2.7-10.8M", 50.0, 200.0),
    ("$10.8-40.6M", 200.0, 750.0),
]

# Density distributions
print(f"\n=== Density mass per band by age window ===")
print(f"{'band':>20} | {'age 45':>10} {'age 67':>10} {'mid 40-80':>12}")
print("-" * 60)
for label, lo, hi in bands:
    mask = (w >= lo) & (w < hi)
    p45 = mu_45[mask].sum() / max(mu_45.sum(), 1e-30) * 100
    p67 = mu_67[mask].sum() / max(mu_67.sum(), 1e-30) * 100
    pmid = mu_mid[mask].sum() / max(mu_mid.sum(), 1e-30) * 100
    print(f"{label:>20} | {p45:>9.1f}% {p67:>9.1f}% {pmid:>11.1f}%")

# Node counts
print(f"\n=== Node counts (180 total) ===")
print(f"{'band':>20} | {'log':>5} {'age 45':>8} {'age 67':>8} {'mid 40-80':>10}")
print("-" * 60)
for label, lo, hi in bands:
    log_n = int(((w >= lo) & (w < hi)).sum())
    n45 = int(((grid_45 >= lo) & (grid_45 < hi)).sum())
    n67 = int(((grid_67 >= lo) & (grid_67 < hi)).sum())
    nmid = int(((grid_mid >= lo) & (grid_mid < hi)).sum())
    print(f"{label:>20} | {log_n:>5} {n45:>8} {n67:>8} {nmid:>10}")

# Sup-norm interp error proxy at each grid: compare h^2 * |V''| product
# under the FULL-PANEL (all-ages) density — this tells you how well each
# grid serves the lifetime population.
print(f"\n=== Lifetime sup-norm interp error proxy (full-panel weighted) ===")
print("(grid evaluated against full-panel mu; lower = better lifetime accuracy)")
mu_full = np.zeros(n_w)
for t in range(n_age):
    m = sim_alive[:, t]
    if not m.any(): continue
    wp = sim_x[m, t]
    idx = np.clip(np.searchsorted(w, wp, side="right") - 1, 0, n_w - 2)
    frac = np.clip((wp - w[idx]) / (w[idx + 1] - w[idx]), 0, 1)
    np.add.at(mu_full, idx, 1 - frac)
    np.add.at(mu_full, idx + 1, frac)
mu_full /= mu_full.sum()

# At each candidate grid, compute mass-weighted sum of h^2 * |V''|
# where |V''| is the FULL-PANEL density-weighted curvature
mu_age_w_full = np.zeros((n_age, n_w))
for t in range(n_age):
    m = sim_alive[:, t]
    if not m.any(): continue
    wp = sim_x[m, t]
    idx = np.clip(np.searchsorted(w, wp, side="right") - 1, 0, n_w - 2)
    frac = np.clip((wp - w[idx]) / (w[idx + 1] - w[idx]), 0, 1)
    np.add.at(mu_age_w_full[t], idx, 1 - frac)
    np.add.at(mu_age_w_full[t], idx + 1, frac)
mu_age_w_int_full = mu_age_w_full[:, 1:-1]
d2C_a = d2C.mean(axis=(1,2)); d2S_a = d2S.mean(axis=(1,2)); d2B_a = d2B.mean(axis=(1,2))
d2_a = np.maximum.reduce([d2C_a/norm_C**2, d2S_a/norm_S**2, d2B_a/norm_B**2])
mu_age_sum = mu_age_w_int_full.sum(axis=0)
d2_full = (d2_a * mu_age_w_int_full).sum(axis=0) / np.maximum(mu_age_sum, 1e-30)
d2_full_smooth = uniform_filter1d(d2_full, size=9, mode="nearest")

# For each candidate grid, evaluate effective h(W) at each interior wealth point.
def grid_h_at_w(grid, w_eval):
    # For each w in w_eval, find local h
    idx = np.clip(np.searchsorted(grid, w_eval, side="right") - 1, 0, grid.size - 2)
    return grid[idx + 1] - grid[idx]

w_int = w[1:-1]
err_log = np.diff(w)[1:-1]**2 * d2_full_smooth * mu_full[1:-1]
err_45 = grid_h_at_w(grid_45, w_int)**2 * d2_full_smooth * mu_full[1:-1]
err_67 = grid_h_at_w(grid_67, w_int)**2 * d2_full_smooth * mu_full[1:-1]
err_mid = grid_h_at_w(grid_mid, w_int)**2 * d2_full_smooth * mu_full[1:-1]
print(f"  grid              | full-panel mass-weighted sum h^2 * |V''|")
print(f"  log               | {err_log.sum():.3e}  (baseline = 1.00x)")
print(f"  age-45 snapshot   | {err_45.sum():.3e}  ({err_45.sum()/err_log.sum():.2f}x baseline)")
print(f"  age-67 snapshot   | {err_67.sum():.3e}  ({err_67.sum()/err_log.sum():.2f}x baseline)")
print(f"  mid 40-80 window  | {err_mid.sum():.3e}  ({err_mid.sum()/err_log.sum():.2f}x baseline)")
