"""Convergence sweep — full lifecycle at increasing grid sizes.

Same VAR (real_eh_lambda), gamma=3 override, lambda from configs/_canonical.py.
Each grid produces its own self-contained bundle so they can be compared
post-hoc. Per-step S3 sync so a later-step crash doesn't lose earlier work.

Grids (state_grid_sizes, n_z):
  (7,7,7)   nz=16
  (8,8,8)   nz=17
  (9,9,9)   nz=18
  (10,10,10) nz=19
  (11,11,11) nz=20
Stops short of production (12,12,12 nz=20), which is the reference run on
instance 4.

Belts and suspenders:
  - SIGTERM handler -> KeyboardInterrupt for clean shutdown
  - checkpoint_every_n_ages=1, save_on_interrupt=True
  - ckpt_sync tmux sidecar on the instance handles continuous S3 push
  - Per-step aws s3 sync of bundle (so earlier steps survive later crashes)
  - try/except per step so one OOM doesn't kill the rest of the sweep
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


# ---- Convergence ladder ----
# cell_vmap_chunks scales with cell count: (12,12,12) nz=20 needs chunks=32 on GH200
# (~34560 cells, ~1080 cells/chunk). Smaller grids can use bigger batches per chunk
# without OOM risk on 96GB.
SWEEP_GRIDS = [
    {"state_grid_sizes": (7, 7, 7),    "n_z": 16, "cell_vmap_chunks": 8},
    {"state_grid_sizes": (8, 8, 8),    "n_z": 17, "cell_vmap_chunks": 8},
    {"state_grid_sizes": (9, 9, 9),    "n_z": 18, "cell_vmap_chunks": 16},
    {"state_grid_sizes": (10, 10, 10), "n_z": 19, "cell_vmap_chunks": 16},
    {"state_grid_sizes": (11, 11, 11), "n_z": 20, "cell_vmap_chunks": 32},
]

# ---- gamma=3 override ----
GAMMA_OVERRIDE = 3.0
base_config = dict(BASE_CONFIG)
base_config["gamma"] = GAMMA_OVERRIDE

lam_str = str(float(TERM_PREMIUM_THETA)).replace(".", "p")

print("=" * 70, flush=True)
print(f"CONVERGENCE SWEEP — real_eh_lambda lambda={TERM_PREMIUM_THETA}  gamma={GAMMA_OVERRIDE}", flush=True)
print(f"  {len(SWEEP_GRIDS)} grid steps from (7,7,7) nz=16 up to (11,11,11) nz=20", flush=True)
print("=" * 70, flush=True)
for i, g in enumerate(SWEEP_GRIDS):
    sgs = g["state_grid_sizes"]
    nc = g["n_z"] * sgs[0] * sgs[1] * sgs[2] * 100
    print(f"  step {i+1}: state={sgs}  nz={g['n_z']}  cells={nc:,}  chunks={g['cell_vmap_chunks']}", flush=True)
print("=" * 70, flush=True)

import jax
print(f"JAX devices: {jax.devices()}", flush=True)

# VAR config built once — same VAR for every grid step
t0 = time.time()
system = prepare_canonical_predictability_system()
var_config = system["var_config"]
csv_path = var_config.get("csv_path", "?")
print(f"\nVAR CSV: {csv_path}", flush=True)
print(f"VAR estimation: {var_config.get('estimation','?')}", flush=True)
print(f"VAR build wall: {time.time() - t0:.1f}s", flush=True)


def run_one_step(step_idx, sgs, n_z, chunks):
    """Run one convergence step. Returns (bundle_dir, status, wall_sec)."""
    print("\n" + "=" * 70, flush=True)
    print(f"STEP {step_idx+1}/{len(SWEEP_GRIDS)} — state={sgs}  nz={n_z}  chunks={chunks}", flush=True)
    print("=" * 70, flush=True)

    disc = DiscretizationConfig(
        n_wealth=100,
        wealth_min=0.01,
        wealth_max=500.0,
        n_savings=100,
        state_grid_sizes=tuple(sgs),
        state_grid_mode="cholesky",
        state_n_stds=(3.0, 3.0, 3.0),
        n_z=int(n_z),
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
        cell_vmap_chunks=int(chunks),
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

    grid_tag = f"g{sgs[0]}_nz{n_z}"
    BUNDLE_NAME = f"convergence_lifecycle_real_eh_lambda_{lam_str}_gamma3_{grid_tag}"
    BUNDLE_DIR = os.path.join("saved_runs", BUNDLE_NAME)

    model = build_model(base_config, var_config, verbose=False)
    pc = build_precompute(model, disc, verbose=False)
    print(
        f"  n_age={pc.n_age}  n_z={pc.n_z}  N_state={pc.N_state}  n_w={pc.n_w}  "
        f"n_state_quad={pc.n_state_quad}  n_ret_quad={pc.n_ret_quad}  gamma={base_config['gamma']}",
        flush=True,
    )

    t0 = time.time()
    C, S, B, diag = run_lifecycle_solver(model, pc, sc, verbose=1, solve_control=solve_control)
    wall = time.time() - t0
    print(f"\n  Solve wall: {wall:.1f}s = {wall/60:.2f} min", flush=True)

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
            "system_title": f"Convergence ({grid_tag}) — real_eh_lambda, lambda={TERM_PREMIUM_THETA}, gamma={GAMMA_OVERRIDE}",
            "state_names": ["cape", "spr", "y_1"],
        },
        "term_premium_dataset": TERM_PREMIUM_DATASET,
        "term_premium_theta": float(TERM_PREMIUM_THETA),
        "gamma_override": GAMMA_OVERRIDE,
        "var_csv_path": csv_path,
        "bundle_name": BUNDLE_NAME,
        "wall_time_seconds": float(wall),
        "scope": "convergence_lifecycle_real_eh_lambda_gamma3",
        "convergence_step": int(step_idx + 1),
        "convergence_n_steps": int(len(SWEEP_GRIDS)),
    }

    print(f"  Saving bundle to {BUNDLE_DIR}/ ...", flush=True)
    save_policy_bundle(BUNDLE_DIR, C, S, B, diagnostics=diag, run_config=run_config_snapshot,
                       overwrite=True, wealth_grid=pc.wealth_grid)

    print(f"  Syncing bundle to S3 ...", flush=True)
    subprocess.run([
        "aws", "s3", "sync", BUNDLE_DIR + "/",
        f"s3://hugo-thesis-runs/{BUNDLE_DIR}/",
        "--region", "eu-north-1",
    ], check=False)

    return BUNDLE_DIR, "OK", wall


total_t0 = time.time()
results = []
for i, g in enumerate(SWEEP_GRIDS):
    try:
        bundle_dir, status, wall = run_one_step(i, g["state_grid_sizes"], g["n_z"], g["cell_vmap_chunks"])
        results.append({"step": i + 1, "grid": g, "bundle": bundle_dir, "status": status, "wall_sec": wall})
    except KeyboardInterrupt:
        print(f"\n[KeyboardInterrupt] step {i+1} interrupted — stopping sweep", flush=True)
        results.append({"step": i + 1, "grid": g, "bundle": None, "status": "INTERRUPTED", "wall_sec": None})
        break
    except Exception as exc:
        print(f"\n[ERROR step {i+1}] {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        results.append({"step": i + 1, "grid": g, "bundle": None, "status": f"FAILED: {type(exc).__name__}", "wall_sec": None})
        # continue to next step

total_wall = time.time() - total_t0
print("\n" + "=" * 70, flush=True)
print(f"CONVERGENCE SWEEP DONE  total wall={total_wall/3600:.2f} hr", flush=True)
print("=" * 70, flush=True)
for r in results:
    g = r["grid"]
    w = f"{r['wall_sec']/60:.1f} min" if r["wall_sec"] else "—"
    print(f"  step {r['step']}: state={g['state_grid_sizes']} nz={g['n_z']}  {r['status']:>10}  wall={w}", flush=True)
print("=" * 70, flush=True)
