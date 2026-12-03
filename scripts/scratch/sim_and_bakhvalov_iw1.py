"""100k-household sim at initial_wealth=1.0 AWI ($54.1k).

Reports wealth-by-age decomposition and re-runs the mid-age-weighted
Bakhvalov grid (v3) with the new starting wealth.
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

INITIAL_WEALTH = 1.0    # AWI = $54.1k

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


print(f"Simulating 100k households (initial_wealth = {INITIAL_WEALTH} AWI = "
      f"${INITIAL_WEALTH*54.1:.1f}k)...", flush=True)
sim = simulate_lifecycle(C, S, B, pc, model, n_simulations=100_000,
                          initial_wealth=INITIAL_WEALTH, initial_z="stationary",
                          initial_state="median", seed=42, verbose=False)
sim_x = np.asarray(sim["x"]); sim_alive = np.asarray(sim["alive"])
ages = np.asarray(sim["ages"])
n_age, n_z, n_state, n_w = C.shape

bands = [
    ("<$54k (kink)",        0.0,    1.0),
    ("$54-270k",            1.0,    5.0),
    ("$270k-$1.1M",         5.0,   20.0),
    ("$1.1-$2.7M",         20.0,   50.0),
    ("$2.7-$10.8M",        50.0,  200.0),
    ("$10.8-$40.6M",      200.0,  750.0),
    (">$40.6M (off-grid)",750.0, 1e9),
]

print(f"\n=== Wealth distribution by age (initial = ${INITIAL_WEALTH*54.1:.1f}k) ===")
print(f"{'age':>4} {'n_alive':>8} | "
      + " ".join([f'{lbl:>13}' for lbl,_,_ in bands]))
print("-" * (15 + 16 * len(bands)))
for t in range(n_age):
    a = ages[t]
    if int(a) not in (22, 25, 30, 35, 40, 45, 50, 55, 60, 65, 67, 70, 75, 80, 85, 90, 95, 99):
        continue
    m = sim_alive[:, t]
    n_alive = int(m.sum())
    if n_alive == 0: continue
    wp = sim_x[m, t]
    pcts = []
    for _, lo, hi in bands:
        frac = float(((wp >= lo) & (wp < hi)).sum() / n_alive)
        pcts.append(f"{frac*100:>12.2f}%")
    print(f"{int(a):>4} {n_alive:>8} | " + " ".join(pcts))

# Total mass
print(f"\n=== Total person-year mass per band ===")
total_alive = sim_alive.sum()
for lbl, lo, hi in bands:
    mass = float(((sim_x >= lo) & (sim_x < hi) & sim_alive).sum())
    print(f"  {lbl:>22}: {mass/total_alive*100:>6.2f}%")
max_w = sim_x[sim_alive].max()
print(f"\nMax wealth (any age): {max_w:.1f} AWI = ${max_w*54.1/1000:.2f}M")

# === Bakhvalov v3 (mid-age 40-80 weighted) ===
print(f"\n=== Mid-age (ages 40-80) Bakhvalov grid ===")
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

print(f"\n{'wealth band':>30} {'mid-age mass':>14}")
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
    print(f"{label:>30} {band_mass/total_mass*100:>13.2f}%")

# Curvature
d2C = np.abs(d2_along_w(C, w))
d2S = np.abs(d2_along_w(S, w))
d2B = np.abs(d2_along_w(B, w))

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
mu_age_w_int_mid = mu_age_w_int.copy()
mu_age_w_int_mid[~age_mask, :] = 0.0

d2C_a = d2C.mean(axis=(1, 2)); d2S_a = d2S.mean(axis=(1, 2)); d2B_a = d2B.mean(axis=(1, 2))
norm_C = float(np.median(np.abs(C[C > 0])))
norm_S = float(np.median(np.abs(S))); norm_B = float(np.median(np.abs(B)))
d2_a = np.maximum.reduce([d2C_a/norm_C**2, d2S_a/norm_S**2, d2B_a/norm_B**2])
mu_age_sum_w = mu_age_w_int_mid.sum(axis=0)
d2_avg_w = (d2_a * mu_age_w_int_mid).sum(axis=0) / np.maximum(mu_age_sum_w, 1e-30)
mu_w_mid_int = mu_w_mid[1:-1]

d2_smooth = uniform_filter1d(d2_avg_w, size=9, mode="nearest")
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

print("\nNode count by wealth band:")
print(f"{'band':>30} {'log':>5} {'Bakhv (iw=1)':>14} {'mid mass':>10}")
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
    print(f"{label:>30} {log_n:>5} {bak_n:>14} {mass_pct:>9.1f}%")

new_steps = np.diff(new_grid)
print(f"\nMin step: {new_steps.min():.4f} AWI = ${new_steps.min()*54.1*1000:.0f}; "
      f"max step: {new_steps.max():.2f} AWI = ${new_steps.max()*54.1/1000:.2f}M")
