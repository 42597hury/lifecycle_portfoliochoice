"""Infinite-horizon benchmark: Full System VAR, gamma x lambda cross product.

The infinite-horizon investor has no labour income, retirement, mortality or
bequest motive; it is the benchmark in the thesis's life-cycle-vs-infinite-
horizon comparison. Each cell is an independent solve on the production grid:

    saved_runs/inf_horizon/ih_real_eh_lambda_{lam}_gamma{g}/

Usage (GPU):
    python runs/ih_sweep.py                       # gamma in {3, 10} x lambda in {0, 0.5, 1}
    python runs/ih_sweep.py --gammas 5 --lambdas 1.0

A failing cell is logged and the sweep continues; Ctrl-C stops it.
"""
import argparse
import os
import signal
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs._canonical import (  # noqa: E402
    BASE_CONFIG, TERM_PREMIUM_DATASET, prepare_canonical_predictability_system,
)
from lifecycle.model import DiscretizationConfig, SolverConfig  # noqa: E402
from lifecycle.precompute import build_model, build_precompute  # noqa: E402
from lifecycle.inf_horizon_solver import run_infinite_horizon_solver  # noqa: E402
from lifecycle.policy_io import save_policy_bundle  # noqa: E402

IH_TOL = 1e-5
IH_MAX_ITER = 200
IH_DAMPING = 1.0
IH_PROGRESS_EVERY = 1


def _sigterm_to_keyboardinterrupt(signum, frame):
    print("\n[SIGTERM received] raising KeyboardInterrupt to flush bundle...", flush=True)
    raise KeyboardInterrupt()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lambdas", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    p.add_argument("--gammas", type=float, nargs="+", default=[3.0, 10.0])
    p.add_argument("--chunks", type=int, default=64)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def build_configs(chunks):
    disc = DiscretizationConfig(
        n_wealth=100,
        wealth_min=0.10,      # lifted floor for the infinite-horizon outer loop
        wealth_max=500.0,
        n_savings=100,
        state_grid_sizes=(12, 12, 12),
        state_grid_mode="cholesky",
        state_n_stds=(3.0, 3.0, 3.0),
        n_z=1,                # no persistent income state without labour income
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
        max_iter=50,          # inner Newton cap for the infinite-horizon fixed point
        max_backtrack_iter=5,
        init_alpha_s=0.85,
        init_alpha_b=0.44,
        use_line_search=True,
        delta_bequest=0.0,
        gather_precision="f32",
        cell_vmap_chunks=int(chunks),
        wealth_dynamics_spec="ccv_log",
    )
    return disc, sc


def run_one(gamma, lam, disc, sc):
    lam_str = str(float(lam)).replace(".", "p")
    gamma_tag = f"gamma{int(gamma)}"
    bundle_name = f"ih_real_eh_lambda_{lam_str}_{gamma_tag}"
    bundle_dir = os.path.join("saved_runs", "inf_horizon", bundle_name)

    print("\n" + "=" * 70, flush=True)
    print(f"  gamma = {gamma}, lambda = {lam}  ({bundle_name})", flush=True)
    print("=" * 70, flush=True)

    base_cfg = dict(BASE_CONFIG)
    base_cfg["gamma"] = float(gamma)

    t0 = time.time()
    system = prepare_canonical_predictability_system(term_premium_theta=lam)
    var_config = system["var_config"]
    csv_path = var_config.get("csv_path", "?")
    print(f"VAR CSV: {csv_path}", flush=True)
    print(f"VAR estimation: {var_config.get('estimation', '?')}", flush=True)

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
    print(f"\nSolve wall: {wall:.1f}s = {wall / 60:.2f} min", flush=True)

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
        "inf_horizon_params": {"tol": IH_TOL, "max_iter": IH_MAX_ITER, "damping": IH_DAMPING},
        "predictability_ablation": {
            "system_code": "full", "system_label": "full_system_real",
            "system_title": f"IH Full (real_eh_lambda, lambda={lam}, gamma={gamma})",
            "state_names": ["cape", "spr", "y_1"],
        },
        "term_premium_dataset": TERM_PREMIUM_DATASET,
        "term_premium_theta": float(lam),
        "gamma_override": float(gamma),
        "var_csv_path": csv_path,
        "bundle_name": bundle_name,
        "wall_time_seconds": float(wall),
        "solver_kind": "infinite_horizon",
        "scope": "ih_sweep_real_eh_lambda",
    }
    os.makedirs(bundle_dir, exist_ok=True)
    save_policy_bundle(bundle_dir, C, S, B, diagnostics=diag, run_config=run_config_snapshot,
                       overwrite=True, wealth_grid=pc.wealth_grid)
    return bundle_dir, wall


def main():
    args = parse_args()
    signal.signal(signal.SIGTERM, _sigterm_to_keyboardinterrupt)
    disc, sc = build_configs(args.chunks)

    print("=" * 70, flush=True)
    print("IH SWEEP — real_eh_lambda, Full system, gamma x lambda", flush=True)
    print(f"  gammas:  {args.gammas}", flush=True)
    print(f"  lambdas: {args.lambdas}", flush=True)
    print(f"  total runs: {len(args.gammas) * len(args.lambdas)}", flush=True)
    print(f"  state=(12,12,12) n_z=1 n_wealth=100  Newton max_iter=50  chunks={args.chunks}", flush=True)
    print("=" * 70, flush=True)
    if args.dry_run:
        print("dry run: stopping before model build", flush=True)
        return

    import jax
    print(f"JAX devices: {jax.devices()}", flush=True)

    total_t0 = time.time()
    results = []
    stop = False
    for gamma in args.gammas:
        if stop:
            break
        for lam in args.lambdas:
            try:
                bundle_dir, wall = run_one(gamma, lam, disc, sc)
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
    print(f"IH SWEEP DONE  total wall={total_wall / 3600:.2f} hr", flush=True)
    print("=" * 70, flush=True)
    for r in results:
        w = f"{r['wall_sec'] / 60:.1f} min" if r["wall_sec"] else "—"
        print(f"  gamma={r['gamma']:.0f} lambda={r['lambda']:.1f}: {r['status']:>10}  wall={w}", flush=True)


if __name__ == "__main__":
    main()
