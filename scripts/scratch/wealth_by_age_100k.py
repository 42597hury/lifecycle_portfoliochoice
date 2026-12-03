"""100k-household sim, with age x wealth-band decomposition."""
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lifecycle.policy_io import load_policy_bundle
from lifecycle.precompute import build_model, build_precompute
from lifecycle.var import build_iid_var_config
from lifecycle.model import DiscretizationConfig
from lifecycle.simulation import simulate_lifecycle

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

print("Simulating 100,000 households...", flush=True)
sim = simulate_lifecycle(C, S, B, pc, model, n_simulations=100_000,
                          initial_wealth=0.1, initial_z="stationary",
                          initial_state="median", seed=42, verbose=False)
sim_x = np.asarray(sim["x"])
sim_alive = np.asarray(sim["alive"])
ages = np.asarray(sim["ages"])
n_age = ages.size
print(f"  Sim panel: {sim_x.shape}", flush=True)

bands = [
    ("<$54k (kink)",        0.0,    1.0),
    ("$54-270k",            1.0,    5.0),
    ("$270k-$1.1M",         5.0,   20.0),
    ("$1.1-$2.7M",         20.0,   50.0),
    ("$2.7-$10.8M",        50.0,  200.0),
    ("$10.8-$40.6M",      200.0,  750.0),
    (">$40.6M (off-grid)",750.0, 1e9),
]

print(f"\n{'age':>4} {'n_alive':>8} | "
      + " ".join([f'{lbl:>13}' for lbl,_,_ in bands]))
print("-" * (15 + 16 * len(bands)))
for t in range(n_age):
    a = ages[t]
    if int(a) not in (22, 25, 30, 35, 40, 45, 50, 55, 60, 65, 67, 70, 75, 80, 85, 90, 95, 99):
        continue
    m = sim_alive[:, t]
    n_alive = int(m.sum())
    if n_alive == 0:
        continue
    w = sim_x[m, t]
    pcts = []
    for _, lo, hi in bands:
        frac = float(((w >= lo) & (w < hi)).sum() / n_alive)
        pcts.append(f"{frac*100:>12.2f}%")
    print(f"{int(a):>4} {n_alive:>8} | " + " ".join(pcts))

# Also: weighted total mass per band (summed over all alive person-years)
print(f"\n=== Total person-year mass per band (summed across all ages) ===")
total_alive = sim_alive.sum()
for lbl, lo, hi in bands:
    mass = float(((sim_x >= lo) & (sim_x < hi) & sim_alive).sum())
    print(f"  {lbl:>22}: {mass/total_alive*100:>6.2f}% of person-years")

# Check max simulated wealth and off-grid fraction
max_w = sim_x[sim_alive].max()
off_grid_frac = float(((sim_x >= 750.0) & sim_alive).sum() / total_alive)
print(f"\nMax simulated wealth (any age): {max_w:.1f} AWI = ${max_w*54.1/1000:.2f}M")
print(f"Off-grid (W >= 750): {off_grid_frac*100:.3f}% of person-years")
print(f"Total alive person-years: {int(total_alive):,}")
