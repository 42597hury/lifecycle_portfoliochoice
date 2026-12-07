"""Predictability-ablation sweep: restricted-predictor life-cycle solves.

System 1 keeps only the real bill yield y_1 as a state variable; System 2 keeps
the term spread and y_1 (the equity-valuation predictor cape is dropped). The
VAR is re-estimated on the reduced column set for every lambda. Bundles:

    saved_runs/lifecycle_system{1,2}_real_eh_lambda_{lam}_gamma{g}/

Usage (GPU):
    python runs/ablation_sweep.py --system 1
    python runs/ablation_sweep.py --system 2 --gammas 5 --lambdas 1.0

A failing cell is logged and the sweep continues; Ctrl-C stops it.
"""
import argparse
import os
import shutil
import signal
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs._canonical import (  # noqa: E402
    BASE_CONFIG, TERM_PREMIUM_DATASET, prepare_canonical_predictability_system,
)
from lifecycle.model import DiscretizationConfig, SolverConfig, SolveControl  # noqa: E402
from lifecycle.precompute import build_model, build_precompute  # noqa: E402
from lifecycle.solver import run_lifecycle_solver, _default_checkpoint_path  # noqa: E402
from lifecycle.policy_io import save_policy_bundle  # noqa: E402

SYSTEMS = {
    "1": {"state_names": ["y_1"],        "n_axes": 1, "label": "system_1_real", "title": "System 1"},
    "2": {"state_names": ["spr", "y_1"], "n_axes": 2, "label": "system_2_real", "title": "System 2"},
}


def _sigterm_to_keyboardinterrupt(signum, frame):
    print("\n[SIGTERM received] raising KeyboardInterrupt to flush bundle...", flush=True)
    raise KeyboardInterrupt()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system", required=True, choices=sorted(SYSTEMS))
    p.add_argument("--lambdas", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    p.add_argument("--gammas", type=float, nargs="+", default=[5.0, 3.0, 10.0])
    p.add_argument("--chunks", type=int, default=8)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def build_configs(n_axes, chunks):
    disc = DiscretizationConfig(
        n_wealth=100,
        wealth_min=0.01,
        wealth_max=500.0,
        n_savings=100,
        state_grid_sizes=(12,) * n_axes,
        state_grid_mode="cholesky",
        state_n_stds=(3.0,) * n_axes,
        n_z=20,
        n_stds=3.0,
        n_eps_nodes=4,
        n_eta_nodes=3,
        n_ret_nodes_1d=(4, 4),
        ret_lobatto_Z=None,
        n_state_quad_nodes=(4,) * n_axes,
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
    return disc, sc, solve_control


def run_one(system_code, gamma, lam, disc, sc, solve_control):
    spec = SYSTEMS[system_code]
    lam_str = str(float(lam)).replace(".", "p")
    gamma_tag = f"gamma{int(gamma)}"
    bundle_name = f"lifecycle_system{system_code}_real_eh_lambda_{lam_str}_{gamma_tag}"
    bundle_dir = os.path.join("saved_runs", bundle_name)

    print("\n" + "=" * 70, flush=True)
    print(f"  gamma = {gamma}, lambda = {lam}  ({bundle_name})", flush=True)
    print("=" * 70, flush=True)

    base_cfg = dict(BASE_CONFIG)
    base_cfg["gamma"] = float(gamma)

    t0 = time.time()
    system = prepare_canonical_predictability_system(term_premium_theta=lam, system=system_code)
    var_config = system["var_config"]
    csv_path = var_config.get("csv_path", "?")
    print(f"VAR CSV: {csv_path}", flush=True)
    print(f"VAR estimation: {var_config.get('estimation', '?')}", flush=True)

    model = build_model(base_cfg, var_config, verbose=False)
    pc = build_precompute(model, disc, verbose=False)

    # The checkpoint hash does not include gamma: clear any checkpoint left by a
    # previous gamma at the same lambda so this cell starts from scratch.
    auto_ckpt = _default_checkpoint_path(model, disc, 22, sc)
    if os.path.isdir(auto_ckpt):
        print(f"  clearing stale checkpoint dir: {auto_ckpt}", flush=True)
        shutil.rmtree(auto_ckpt)
    print(f"Setup wall: {time.time() - t0:.1f}s", flush=True)
    print(
        f"  n_age={pc.n_age}  n_z={pc.n_z}  N_state={pc.N_state}  n_w={pc.n_w}  "
        f"n_state_quad={pc.n_state_quad}  n_ret_quad={pc.n_ret_quad}",
        flush=True,
    )

    t0 = time.time()
    C, S, B, diag = run_lifecycle_solver(model, pc, sc, verbose=1, solve_control=solve_control)
    wall = time.time() - t0
    print(f"\nSolve wall: {wall:.1f}s = {wall / 60:.2f} min", flush=True)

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
            "system_code": system_code, "system_label": spec["label"],
            "system_title": f"{spec['title']} (real_eh_lambda, lambda={lam}, gamma={gamma})",
            "state_names": list(spec["state_names"]),
        },
        "term_premium_dataset": TERM_PREMIUM_DATASET,
        "term_premium_theta": float(lam),
        "gamma_override": float(gamma),
        "var_csv_path": csv_path,
        "bundle_name": bundle_name,
        "wall_time_seconds": float(wall),
        "scope": f"ablation_system{system_code}_real_eh_lambda",
    }

    print(f"  Saving bundle to {bundle_dir}/ ...", flush=True)
    save_policy_bundle(bundle_dir, C, S, B, diagnostics=diag, run_config=run_config_snapshot,
                       overwrite=True, wealth_grid=pc.wealth_grid)
    return bundle_dir, wall


def main():
    args = parse_args()
    signal.signal(signal.SIGTERM, _sigterm_to_keyboardinterrupt)
    spec = SYSTEMS[args.system]
    disc, sc, solve_control = build_configs(spec["n_axes"], args.chunks)

    print("=" * 70, flush=True)
    print(f"ABLATION {spec['title'].upper()} SWEEP — state={tuple(spec['state_names'])}, real_eh_lambda", flush=True)
    print(f"  gammas:  {args.gammas}", flush=True)
    print(f"  lambdas: {args.lambdas}", flush=True)
    print(f"  total runs: {len(args.gammas) * len(args.lambdas)}", flush=True)
    print(f"  state_grid={disc.state_grid_sizes}  nz=20  n_w=100  chunks={args.chunks}", flush=True)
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
                bundle_dir, wall = run_one(args.system, gamma, lam, disc, sc, solve_control)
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
    print(f"{spec['title'].upper()} SWEEP DONE  total wall={total_wall / 60:.1f} min", flush=True)
    print("=" * 70, flush=True)
    for r in results:
        w = f"{r['wall_sec'] / 60:.1f} min" if r["wall_sec"] else "—"
        print(f"  gamma={r['gamma']:.0f} lambda={r['lambda']:.1f}: {r['status']:>10}  wall={w}", flush=True)


if __name__ == "__main__":
    main()
