"""Infinite-horizon sweep — Full system, real_eh_lambda, gamma x lambda cross-product.

Skips γ=5 cells (already in S3 as `inf_horizon/test_ih_g12_real_eh_lambda_{lam}`).
Runs γ ∈ {3, 10} × λ ∈ {0, 0.5, 1.0} = 6 missing cells.

Per-iteration atomic save + per-iteration S3 sync. Try/except per run.
Each IH solve is independent — no checkpoint resume between iterations.
"""
import os, signal, time, subprocess, traceback
import numpy as np

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from configs._canonical import (
    BASE_CONFIG, TERM_PREMIUM_DATASET,
    prepare_canonical_predictability_system,
)
from lifecycle.model import DiscretizationConfig, SolverConfig
from lifecycle.precompute import build_model, build_precompute
from lifecycle.inf_horizon_solver import run_infinite_horizon_solver
from lifecycle.policy_io import save_policy_bundle


def _sigterm_to_keyboardinterrupt(signum, frame):
    print(f"\n[SIGTERM received] raising KeyboardInterrupt to flush bundle...", flush=True)
    raise KeyboardInterrupt()


signal.signal(signal.SIGTERM, _sigterm_to_keyboardinterrupt)

# ---- Sweep grid ----
LAMBDAS = [0.0, 0.5, 1.0]
GAMMAS = [3.0, 10.0]  # γ=5 already done; skip

# ---- IH config (matches the γ=5 production IH bundles in S3) ----
disc = DiscretizationConfig(
    n_wealth=100,
    wealth_min=0.10,      # IH bandaid for lift-kink instability
    wealth_max=500.0,
    n_savings=100,
    state_grid_sizes=(12, 12, 12),
    state_grid_mode="cholesky",
    state_n_stds=(3.0, 3.0, 3.0),
    n_z=1,                # IH convention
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
    max_iter=50,          # IH Newton inner cap (50, not 15 — see project_ih_newton_maxiter_50)
    max_backtrack_iter=5,
    init_alpha_s=0.85,
    init_alpha_b=0.44,
    use_line_search=True,
    delta_bequest=0.0,
    gather_precision="f32",
    cell_vmap_chunks=64,
    wealth_dynamics_spec="ccv_log",
)

IH_TOL = 1e-5
IH_MAX_ITER = 200
IH_DAMPING = 1.0
IH_PROGRESS_EVERY = 1

print("=" * 70, flush=True)
print(f"IH SWEEP — real_eh_lambda, Full system, g12, gamma x lambda", flush=True)
print(f"  gammas:  {GAMMAS}", flush=True)
print(f"  lambdas: {LAMBDAS}", flush=True)
print(f"  total runs: {len(GAMMAS) * len(LAMBDAS)}", flush=True)
print(f"  state=(12,12,12) n_z=1 n_wealth=100  Newton mi=50  chunks=64", flush=True)
print("=" * 70, flush=True)

import jax
print(f"JAX devices: {jax.devices()}", flush=True)


def run_one(gamma: float, lam: float):
    lam_str = str(float(lam)).replace(".", "p")
    gamma_tag = f"gamma{int(gamma)}"
    BUNDLE_NAME = f"ih_real_eh_lambda_{lam_str}_{gamma_tag}"
    BUNDLE_DIR = os.path.join("saved_runs", "inf_horizon", BUNDLE_NAME)

    print("\n" + "=" * 70, flush=True)
    print(f"  gamma = {gamma}, lambda = {lam}  ({BUNDLE_NAME})", flush=True)
    print("=" * 70, flush=True)

    base_cfg = dict(BASE_CONFIG)
    base_cfg["gamma"] = float(gamma)

    t0 = time.time()
    system = prepare_canonical_predictability_system(term_premium_theta=lam)
    var_config = system["var_config"]
    csv_path = var_config.get("csv_path", "?")
    print(f"VAR CSV: {csv_path}", flush=True)
    print(f"VAR estimation: {var_config.get('estimation','?')}", flush=True)

    model = build_model(base_cfg, var_config, verbose=False)
    pc = build_precompute(model, disc, verbose=False)
    print(f"Setup wall: {time.time() - t0:.1f}s", flush=True)
    print(f"  N_state={pc.N_state}  n_w={pc.n_w}  gamma={base_cfg['gamma']}", flush=True)

    print(f"\nRunning IH (tol={IH_TOL}, max_iter={IH_MAX_ITER}, damping={IH_DAMPING})...", flush=True)
    t0 = time.time()
    C, S, B, diag = run_infinite_horizon_solver(
        model, pc,
        solver_config=sc,
        max_iter=IH_MAX_ITER,
        tol=IH_TOL,
        damping=IH_DAMPING,
        progress_every=IH_PROGRESS_EVERY,
        show_progress=True,
        verbose=True,
    )
    wall = time.time() - t0
    print(f"\nSolve wall: {wall:.1f}s = {wall/60:.2f} min", flush=True)

    print(f"  Converged       : {diag.get('converged', '?')}", flush=True)
    print(f"  Iterations done : {diag.get('n_iter', '?')}", flush=True)
    fss = diag.get("final_stopping_supnorm", None)
    if fss is not None:
        print(f"  Final stop sup-norm : {fss:.3e}", flush=True)
    print(f"  NaN : C={int(np.isnan(C).sum())}  S={int(np.isnan(S).sum())}  B={int(np.isnan(B).sum())}", flush=True)
    print(f"  alpha_s range : [{float(S.min()):.3f}, {float(S.max()):.3f}]", flush=True)
    print(f"  alpha_b range : [{float(B.min()):.3f}, {float(B.max()):.3f}]", flush=True)
    print(f"  C range       : [{float(C.min()):.4f}, {float(C.max()):.4f}]", flush=True)
    print(f"  Total Newton failures: {diag.get('total_newton_failures', '?')}", flush=True)

    run_config_snapshot = {
        "base_config": dict(base_cfg),
        "discretization_config": disc._asdict(),
        "solver_config": sc._asdict(),
        "inf_horizon_params": {
            "tol": IH_TOL, "max_iter": IH_MAX_ITER, "damping": IH_DAMPING,
        },
        "predictability_ablation": {
            "system_code": "full", "system_label": "full_system_real",
            "system_title": f"IH Full (real_eh_lambda, lambda={lam}, gamma={gamma})",
            "state_names": ["cape", "spr", "y_1"],
        },
        "term_premium_dataset": TERM_PREMIUM_DATASET,
        "term_premium_theta": float(lam),
        "gamma_override": float(gamma),
        "var_csv_path": csv_path,
        "bundle_name": BUNDLE_NAME,
        "wall_time_seconds": float(wall),
        "solver_kind": "infinite_horizon",
        "scope": "ih_sweep_real_eh_lambda",
    }
    os.makedirs(BUNDLE_DIR, exist_ok=True)
    save_policy_bundle(BUNDLE_DIR, C, S, B,
                       diagnostics=diag, run_config=run_config_snapshot,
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
print(f"IH SWEEP DONE  total wall={total_wall/3600:.2f} hr", flush=True)
print("=" * 70, flush=True)
for r in results:
    w = f"{r['wall_sec']/60:.1f} min" if r["wall_sec"] else "—"
    print(f"  gamma={r['gamma']:.0f} lambda={r['lambda']:.1f}: {r['status']:>10}  wall={w}", flush=True)
