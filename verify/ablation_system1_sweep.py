"""Ablation sweep — System 1 (state = (y_1,) only), gamma=5, lambda in {0.0, 0.5, 1.0}.

System 1 drops cape (equity-yield predictability) AND spr (term-spread predictability).
The agent observes only the real bill yield y_1. The VAR is re-estimated on
columns (y_1, xr, xb) — fresh fit, not marginalization.

Bundle layout (per λ):
  saved_runs/lifecycle_system1_real_eh_lambda_{lam_str}/

Per-λ atomic save + per-λ aws s3 sync so a later-λ crash doesn't lose earlier
bundles. Try/except per step.
"""
import os, signal, time, subprocess, traceback, shutil
import numpy as np

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from configs._canonical import (
    BASE_CONFIG, TERM_PREMIUM_DATASET,
    prepare_canonical_predictability_system,
)
from lifecycle.model import DiscretizationConfig, SolverConfig, SolveControl
from lifecycle.precompute import build_model, build_precompute
from lifecycle.solver import run_lifecycle_solver, _default_checkpoint_path
from lifecycle.policy_io import save_policy_bundle


def _sigterm_to_keyboardinterrupt(signum, frame):
    print(f"\n[SIGTERM received] raising KeyboardInterrupt to flush bundle...", flush=True)
    raise KeyboardInterrupt()


signal.signal(signal.SIGTERM, _sigterm_to_keyboardinterrupt)

LAMBDAS = [0.0, 0.5, 1.0]
GAMMAS = [5.0, 3.0, 10.0]  # canonical first, then less-risk-averse, then more-risk-averse

# System 1: state = (y_1,) only — 1-axis
disc = DiscretizationConfig(
    n_wealth=100,
    wealth_min=0.01,
    wealth_max=500.0,
    n_savings=100,
    state_grid_sizes=(12,),
    state_grid_mode="cholesky",
    state_n_stds=(3.0,),
    n_z=20,
    n_stds=3.0,
    n_eps_nodes=4,
    n_eta_nodes=3,
    n_ret_nodes_1d=(4, 4),
    ret_lobatto_Z=None,
    n_state_quad_nodes=(4,),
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
    cell_vmap_chunks=8,  # small state space — minimal chunking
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
print(f"ABLATION SYSTEM 1 SWEEP — state=(y_1,) only, real_eh_lambda", flush=True)
print(f"  gammas:  {GAMMAS}", flush=True)
print(f"  lambdas: {LAMBDAS}", flush=True)
print(f"  total runs: {len(GAMMAS) * len(LAMBDAS)}", flush=True)
print(f"  state_grid=(12,)  nz=20  n_w=100  chunks=8", flush=True)
print("=" * 70, flush=True)

import jax
print(f"JAX devices: {jax.devices()}", flush=True)


def run_one(gamma: float, lam: float):
    lam_str = str(float(lam)).replace(".", "p")
    gamma_tag = f"gamma{int(gamma)}"
    BUNDLE_NAME = f"lifecycle_system1_real_eh_lambda_{lam_str}_{gamma_tag}"
    BUNDLE_DIR = os.path.join("saved_runs", BUNDLE_NAME)

    print("\n" + "=" * 70, flush=True)
    print(f"  gamma = {gamma}, lambda = {lam}  ({BUNDLE_NAME})", flush=True)
    print("=" * 70, flush=True)

    base_cfg = dict(BASE_CONFIG)
    base_cfg["gamma"] = float(gamma)

    t0 = time.time()
    system = prepare_canonical_predictability_system(
        term_premium_theta=lam, system="1",
    )
    var_config = system["var_config"]
    csv_path = var_config.get("csv_path", "?")
    print(f"VAR CSV: {csv_path}", flush=True)
    print(f"VAR estimation: {var_config.get('estimation','?')}", flush=True)

    model = build_model(base_cfg, var_config, verbose=False)
    pc = build_precompute(model, disc, verbose=False)

    # CRITICAL: clear the auto-derived checkpoint dir so this iteration starts fresh.
    # The discriminant hash does NOT include gamma — without clearing, a later iteration
    # with the same lambda+VAR would resume from the previous gamma's checkpoint and
    # save WRONG policies (e.g. gamma=5 policies under a gamma=3 bundle name).
    auto_ckpt = _default_checkpoint_path(model, disc, 22, sc)
    if os.path.isdir(auto_ckpt):
        print(f"  clearing stale checkpoint dir: {auto_ckpt}", flush=True)
        shutil.rmtree(auto_ckpt)
    print(f"Setup wall: {time.time()-t0:.1f}s", flush=True)
    print(
        f"  n_age={pc.n_age}  n_z={pc.n_z}  N_state={pc.N_state}  n_w={pc.n_w}  "
        f"n_state_quad={pc.n_state_quad}  n_ret_quad={pc.n_ret_quad}",
        flush=True,
    )

    t0 = time.time()
    C, S, B, diag = run_lifecycle_solver(model, pc, sc, verbose=1, solve_control=solve_control)
    wall = time.time() - t0
    print(f"\nSolve wall: {wall:.1f}s = {wall/60:.2f} min", flush=True)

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
        "base_config": dict(base_cfg),
        "discretization_config": disc._asdict(),
        "solver_config": sc._asdict(),
        "solve_control": solve_control._asdict(),
        "predictability_ablation": {
            "system_code": "1", "system_label": "system_1_real",
            "system_title": f"System 1 (real_eh_lambda, lambda={lam}, gamma={gamma})",
            "state_names": ["y_1"],
        },
        "term_premium_dataset": TERM_PREMIUM_DATASET,
        "term_premium_theta": float(lam),
        "gamma_override": float(gamma),
        "var_csv_path": csv_path,
        "bundle_name": BUNDLE_NAME,
        "wall_time_seconds": float(wall),
        "scope": "ablation_system1_real_eh_lambda",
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

    return BUNDLE_DIR, wall


total_t0 = time.time()
results = []
stop = False
for gamma in GAMMAS:
    if stop:
        break
    for lam in LAMBDAS:
        try:
            bundle_dir, wall = run_one(gamma, lam)
            results.append({"gamma": gamma, "lambda": lam, "bundle": bundle_dir, "status": "OK", "wall_sec": wall})
        except KeyboardInterrupt:
            print(f"\n[KeyboardInterrupt] gamma={gamma}, lambda={lam} interrupted", flush=True)
            results.append({"gamma": gamma, "lambda": lam, "bundle": None, "status": "INTERRUPTED", "wall_sec": None})
            stop = True
            break
        except Exception as exc:
            print(f"\n[ERROR gamma={gamma}, lambda={lam}] {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
            results.append({"gamma": gamma, "lambda": lam, "bundle": None, "status": f"FAILED: {type(exc).__name__}", "wall_sec": None})

total_wall = time.time() - total_t0
print("\n" + "=" * 70, flush=True)
print(f"SYSTEM 1 SWEEP DONE  total wall={total_wall/60:.1f} min", flush=True)
print("=" * 70, flush=True)
for r in results:
    w = f"{r['wall_sec']/60:.1f} min" if r["wall_sec"] else "—"
    print(f"  gamma={r['gamma']:.0f} lambda={r['lambda']:.1f}: {r['status']:>10}  wall={w}", flush=True)
