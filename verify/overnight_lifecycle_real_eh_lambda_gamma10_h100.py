"""Full lifecycle solve — real_eh_lambda VAR, gamma=10 override.

Reads TERM_PREMIUM_THETA / TERM_PREMIUM_DATASET from configs/_canonical.py
but overrides gamma=10 (canonical is 5). No retire-bundle seeding — none
exists for gamma=10, so full backward induction runs from age 99 to 22.

Belts and suspenders match the other launch scripts:
  - SIGTERM handler -> KeyboardInterrupt for clean shutdown
  - checkpoint_every_n_ages=1, save_on_interrupt=True
  - ckpt_sync tmux sidecar on the instance handles continuous S3 push
  - End-of-run aws s3 sync of the final bundle
  - cell_vmap_chunks=64 (GH200 has 96GB HBM3, can afford fewer chunks)
"""
import os, signal, time, subprocess
import numpy as np

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from configs._canonical import (
    BASE_CONFIG, TERM_PREMIUM_THETA, TERM_PREMIUM_DATASET,
    prepare_canonical_predictability_system,
)
from lifecycle.model import DiscretizationConfig, SolverConfig, SolveControl
from lifecycle.precompute import build_model, build_precompute
from lifecycle.solver import run_lifecycle_solver, _default_checkpoint_path
import shutil
from lifecycle.policy_io import save_policy_bundle


def _sigterm_to_keyboardinterrupt(signum, frame):
    print(f"\n[SIGTERM received] raising KeyboardInterrupt to flush bundle...", flush=True)
    raise KeyboardInterrupt()


signal.signal(signal.SIGTERM, _sigterm_to_keyboardinterrupt)


# ---- gamma=10 override on BASE_CONFIG ----
GAMMA_OVERRIDE = 10.0
base_config = dict(BASE_CONFIG)
base_config["gamma"] = GAMMA_OVERRIDE

lam_str = str(float(TERM_PREMIUM_THETA)).replace(".", "p")

disc = DiscretizationConfig(
    n_wealth=100,
    wealth_min=0.01,
    wealth_max=500.0,
    n_savings=100,
    state_grid_sizes=(12, 12, 12),
    state_grid_mode="cholesky",
    state_n_stds=(3.0, 3.0, 3.0),
    n_z=20,
    n_stds=3.0,
    n_eps_nodes=4,
    n_eta_nodes=3,
    n_ret_nodes_1d=(4, 4),
    ret_lobatto_Z=None,
    n_state_quad_nodes=(4, 4, 4),
    state_lobatto_Z=None,
)

sc = SolverConfig(
    tol=1e-6,
    max_iter=15,
    max_backtrack_iter=5,
    init_alpha_s=0.85,
    init_alpha_b=0.44,
    use_line_search=True,
    delta_bequest=0.0,
    gather_precision="f32",
    cell_vmap_chunks=64,
    wealth_dynamics_spec="ccv_log",
    use_backward_age_warm_start=True,
    failure_seed_from_neighbor=True,
)

solve_control = SolveControl(
    youngest_age_to_solve=22,
    checkpoint_every_n_ages=1,
    save_on_interrupt=True,
    return_partial_on_interrupt=True,
)

print("=" * 70, flush=True)
print(f"OVERNIGHT LIFECYCLE — real_eh_lambda lambda={TERM_PREMIUM_THETA}  gamma={GAMMA_OVERRIDE}", flush=True)
print(f"  state=(12,12,12) n_z=20 n_wealth=100 n_savings=100 wmax=500", flush=True)
print(f"  Newton mi=15 chunks=32 gather=f32  youngest=22  (NO retire seed)", flush=True)
print("=" * 70, flush=True)

import jax
print(f"JAX devices: {jax.devices()}", flush=True)

t0 = time.time()
system = prepare_canonical_predictability_system()
var_config = system["var_config"]
csv_path = var_config.get("csv_path", "?")
print(f"\nVAR CSV: {csv_path}", flush=True)
print(f"VAR estimation: {var_config.get('estimation','?')}", flush=True)

model = build_model(base_config, var_config, verbose=False)
pc = build_precompute(model, disc, verbose=True)
print(f"Setup wall: {time.time() - t0:.1f}s", flush=True)
print(
    f"  n_age={pc.n_age}  n_z={pc.n_z}  N_state={pc.N_state}  n_w={pc.n_w}  "
    f"n_state_quad={pc.n_state_quad}  n_ret_quad={pc.n_ret_quad}  gamma={base_config['gamma']}",
    flush=True,
)

# CRITICAL: clear stale checkpoint dir (gamma not in discriminant hash, so a prior
# gamma=5 same-lambda run would have written to this same path and we'd silently
# resume it).
auto_ckpt = _default_checkpoint_path(model, disc, 22, sc)
if os.path.isdir(auto_ckpt):
    print(f"clearing stale checkpoint dir before launch: {auto_ckpt}", flush=True)
    shutil.rmtree(auto_ckpt)

print(f"\nSolving full lifecycle from scratch (ages 22..99, gamma={GAMMA_OVERRIDE})...", flush=True)
t0 = time.time()
C, S, B, diag = run_lifecycle_solver(model, pc, sc, verbose=1, solve_control=solve_control)
solve_wall = time.time() - t0
print(f"\nSolve wall: {solve_wall:.1f}s = {solve_wall / 60:.2f} min = {solve_wall / 3600:.2f} hr", flush=True)

print("\nSANITY", flush=True)
solved_mask = np.asarray(diag.get("solved_age_mask", []), dtype=bool)
print(f"  solved ages: {int(solved_mask.sum())}/{len(solved_mask)}", flush=True)
C_solved = np.asarray(C)[solved_mask]
S_solved = np.asarray(S)[solved_mask]
B_solved = np.asarray(B)[solved_mask]
print(f"  NaN: C={int(np.isnan(C_solved).sum())} S={int(np.isnan(S_solved).sum())} B={int(np.isnan(B_solved).sum())}", flush=True)
print(f"  alpha_s range: [{float(S_solved.min()):.3f}, {float(S_solved.max()):.3f}]", flush=True)
print(f"  alpha_b range: [{float(B_solved.min()):.3f}, {float(B_solved.max()):.3f}]", flush=True)
print(f"  C  range:      [{float(C_solved.min()):.4f}, {float(C_solved.max()):.4f}]", flush=True)
print(f"  Total Newton failures: {diag.get('total_newton_failures', '?')}", flush=True)

BUNDLE_NAME = f"lifecycle_real_eh_lambda_{lam_str}_gamma10"
BUNDLE_DIR = os.path.join("saved_runs", BUNDLE_NAME)
run_config_snapshot = {
    "base_config": dict(base_config),
    "discretization_config": disc._asdict(),
    "solver_config": sc._asdict(),
    "solve_control": solve_control._asdict(),
    "predictability_ablation": {
        "system_code": "full", "system_label": "full_system_real",
        "system_title": f"Full System (real_eh_lambda, lambda={TERM_PREMIUM_THETA}, gamma={GAMMA_OVERRIDE})",
        "state_names": ["cape", "spr", "y_1"],
    },
    "term_premium_dataset": TERM_PREMIUM_DATASET,
    "term_premium_theta": float(TERM_PREMIUM_THETA),
    "gamma_override": GAMMA_OVERRIDE,
    "var_csv_path": csv_path,
    "bundle_name": BUNDLE_NAME,
    "wall_time_seconds": float(solve_wall),
    "scope": "lifecycle_full_real_eh_lambda_gamma10",
}
print(f"\nSaving bundle to {BUNDLE_DIR}/ ...", flush=True)
save_policy_bundle(BUNDLE_DIR, C, S, B, diagnostics=diag, run_config=run_config_snapshot,
                   overwrite=True, wealth_grid=pc.wealth_grid)

print(f"\nSyncing bundle to S3 ...", flush=True)
subprocess.run([
    "aws", "s3", "sync", BUNDLE_DIR + "/",
    f"s3://hugo-thesis-runs/{BUNDLE_DIR}/",
    "--region", "eu-north-1",
], check=False)

print(f"\nDONE  wall={solve_wall / 3600:.2f} hr  bundle: {BUNDLE_DIR}/", flush=True)
