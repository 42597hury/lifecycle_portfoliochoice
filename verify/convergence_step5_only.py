"""Convergence sweep — STEP 5 ONLY: (11,11,11) nz=20, gamma=3, lambda=0.

Runs on H100 SXM5 80GB at chunks=32 (sweet spot for this grid). Replaces the
sequential step-5 run on GH200 #3 with parallel execution on a freed H100,
saving ~5-7 hr off the convergence sweep total wall time.

Bundle name matches what the main convergence script would have produced
(`convergence_lifecycle_real_eh_lambda_0p0_gamma3_g11_nz20/`) — the analysis
pipeline doesn't care which instance produced it.

Belts and suspenders:
  - SIGTERM handler -> KeyboardInterrupt for clean shutdown
  - checkpoint_every_n_ages=1, save_on_interrupt=True
  - ckpt_sync tmux sidecar on the instance handles continuous S3 push
  - End-of-run aws s3 sync of the final bundle
"""
import os, signal, time, subprocess, traceback
import numpy as np

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from configs._canonical import (
    BASE_CONFIG, TERM_PREMIUM_THETA, TERM_PREMIUM_DATASET,
    prepare_canonical_predictability_system,
)
from lifecycle.model import DiscretizationConfig, SolverConfig, SolveControl
from lifecycle.precompute import build_model, build_precompute
from lifecycle.solver import run_lifecycle_solver
from lifecycle.policy_io import save_policy_bundle


def _sigterm_to_keyboardinterrupt(signum, frame):
    print(f"\n[SIGTERM received] raising KeyboardInterrupt to flush bundle...", flush=True)
    raise KeyboardInterrupt()


signal.signal(signal.SIGTERM, _sigterm_to_keyboardinterrupt)


# ---- gamma=3 override on BASE_CONFIG (must match convergence sweep) ----
GAMMA_OVERRIDE = 3.0
base_config = dict(BASE_CONFIG)
base_config["gamma"] = GAMMA_OVERRIDE

# Step 5 grid (last step of the convergence ladder)
STATE_GRID_SIZES = (11, 11, 11)
N_Z = 20
CHUNKS = 32  # H100 80GB sweet spot for this cell count

lam_str = str(float(TERM_PREMIUM_THETA)).replace(".", "p")
grid_tag = f"g{STATE_GRID_SIZES[0]}_nz{N_Z}"
BUNDLE_NAME = f"convergence_lifecycle_real_eh_lambda_{lam_str}_gamma3_{grid_tag}"
BUNDLE_DIR = os.path.join("saved_runs", BUNDLE_NAME)

disc = DiscretizationConfig(
    n_wealth=100,
    wealth_min=0.01,
    wealth_max=500.0,
    n_savings=100,
    state_grid_sizes=STATE_GRID_SIZES,
    state_grid_mode="cholesky",
    state_n_stds=(3.0, 3.0, 3.0),
    n_z=N_Z,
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
    cell_vmap_chunks=CHUNKS,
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
print(f"CONVERGENCE STEP 5 ONLY — real_eh_lambda lambda={TERM_PREMIUM_THETA}  gamma={GAMMA_OVERRIDE}", flush=True)
print(f"  state={STATE_GRID_SIZES}  nz={N_Z}  chunks={CHUNKS}", flush=True)
print(f"  cells = {N_Z * STATE_GRID_SIZES[0] * STATE_GRID_SIZES[1] * STATE_GRID_SIZES[2] * 100:,}", flush=True)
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
pc = build_precompute(model, disc, verbose=False)
print(f"Setup wall: {time.time() - t0:.1f}s", flush=True)
print(
    f"  n_age={pc.n_age}  n_z={pc.n_z}  N_state={pc.N_state}  n_w={pc.n_w}  "
    f"n_state_quad={pc.n_state_quad}  n_ret_quad={pc.n_ret_quad}  gamma={base_config['gamma']}",
    flush=True,
)

print(f"\nSolving step 5 (ages 22..99)...", flush=True)
t0 = time.time()
C, S, B, diag = run_lifecycle_solver(model, pc, sc, verbose=1, solve_control=solve_control)
wall = time.time() - t0
print(f"\nSolve wall: {wall:.1f}s = {wall/60:.2f} min = {wall/3600:.2f} hr", flush=True)

solved_mask = np.asarray(diag.get("solved_age_mask", []), dtype=bool)
print(f"  solved ages: {int(solved_mask.sum())}/{len(solved_mask)}", flush=True)
if solved_mask.any():
    C_solved = np.asarray(C)[solved_mask]
    S_solved = np.asarray(S)[solved_mask]
    B_solved = np.asarray(B)[solved_mask]
    print(f"  alpha_s range: [{float(S_solved.min()):.3f}, {float(S_solved.max()):.3f}]", flush=True)
    print(f"  alpha_b range: [{float(B_solved.min()):.3f}, {float(B_solved.max()):.3f}]", flush=True)
    print(f"  C range:       [{float(C_solved.min()):.4f}, {float(C_solved.max()):.4f}]", flush=True)
print(f"  Total Newton failures: {diag.get('total_newton_failures', '?')}", flush=True)

run_config_snapshot = {
    "base_config": dict(base_config),
    "discretization_config": disc._asdict(),
    "solver_config": sc._asdict(),
    "solve_control": solve_control._asdict(),
    "predictability_ablation": {
        "system_code": "full", "system_label": "full_system_real",
        "system_title": f"Convergence step 5 ({grid_tag}) — real_eh_lambda, lambda={TERM_PREMIUM_THETA}, gamma={GAMMA_OVERRIDE}",
        "state_names": ["cape", "spr", "y_1"],
    },
    "term_premium_dataset": TERM_PREMIUM_DATASET,
    "term_premium_theta": float(TERM_PREMIUM_THETA),
    "gamma_override": GAMMA_OVERRIDE,
    "var_csv_path": csv_path,
    "bundle_name": BUNDLE_NAME,
    "wall_time_seconds": float(wall),
    "scope": "convergence_lifecycle_real_eh_lambda_gamma3_step5_only",
    "convergence_step": 5,
    "convergence_n_steps": 5,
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

print(f"\nDONE  wall={wall/3600:.2f} hr  bundle: {BUNDLE_DIR}/", flush=True)
