"""Grid-convergence sweep for the thesis appendix (gamma = 3, lambda = 0).

Re-solves the full life cycle on a ladder of state grids. Each step writes its
own bundle so the policies can be compared post hoc:

    saved_runs/convergence_lifecycle_real_eh_lambda_{lam}_gamma3_g{n}_nz{nz}/

Ladder (state_grid_sizes, n_z):  (7,7,7) 16  |  (8,8,8) 17  |  (9,9,9) 18
                                  (10,10,10) 19  |  (11,11,11) 20
The (12,12,12) n_z=20 reference is the production bundle from runs/lifecycle_full.py.

Usage (GPU):
    python runs/convergence_sweep.py                  # all five steps
    python runs/convergence_sweep.py --steps 4 5      # only the two largest grids
    python runs/convergence_sweep.py --steps 4 --chunks 32   # smaller chunks if OOM

A failing step is logged and the sweep continues with the next one.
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
from lifecycle.model import DiscretizationConfig, SolverConfig, SolveControl  # noqa: E402
from lifecycle.precompute import build_model, build_precompute  # noqa: E402
from lifecycle.solver import run_lifecycle_solver  # noqa: E402
from lifecycle.policy_io import save_policy_bundle  # noqa: E402

# cell_vmap_chunks scales with cell count; the defaults fit a 96 GB GPU.
SWEEP_GRIDS = [
    {"state_grid_sizes": (7, 7, 7),    "n_z": 16, "cell_vmap_chunks": 8},
    {"state_grid_sizes": (8, 8, 8),    "n_z": 17, "cell_vmap_chunks": 8},
    {"state_grid_sizes": (9, 9, 9),    "n_z": 18, "cell_vmap_chunks": 16},
    {"state_grid_sizes": (10, 10, 10), "n_z": 19, "cell_vmap_chunks": 16},
    {"state_grid_sizes": (11, 11, 11), "n_z": 20, "cell_vmap_chunks": 32},
]


def _sigterm_to_keyboardinterrupt(signum, frame):
    print("\n[SIGTERM received] raising KeyboardInterrupt to flush bundle...", flush=True)
    raise KeyboardInterrupt()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lam", type=float, default=0.0, choices=[0.0, 0.5, 1.0])
    p.add_argument("--gamma", type=float, default=3.0)
    p.add_argument("--steps", type=int, nargs="+", default=[1, 2, 3, 4, 5], metavar="N")
    p.add_argument("--chunks", type=int, default=None, help="override cell_vmap_chunks for every step")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def run_one_step(step_idx, grid, base_config, var_config, csv_path, lam, gamma, chunks_override):
    sgs = tuple(grid["state_grid_sizes"])
    n_z = int(grid["n_z"])
    chunks = int(chunks_override or grid["cell_vmap_chunks"])
    lam_str = str(lam).replace(".", "p")

    print("\n" + "=" * 70, flush=True)
    print(f"STEP {step_idx + 1}/{len(SWEEP_GRIDS)} — state={sgs}  nz={n_z}  chunks={chunks}", flush=True)
    print("=" * 70, flush=True)

    disc = DiscretizationConfig(
        n_wealth=100,
        wealth_min=0.01,
        wealth_max=500.0,
        n_savings=100,
        state_grid_sizes=sgs,
        state_grid_mode="cholesky",
        state_n_stds=(3.0, 3.0, 3.0),
        n_z=n_z,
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
        cell_vmap_chunks=chunks,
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
    bundle_name = f"convergence_lifecycle_real_eh_lambda_{lam_str}_gamma{int(gamma)}_{grid_tag}"
    bundle_dir = os.path.join("saved_runs", bundle_name)

    model = build_model(base_config, var_config, verbose=False)
    pc = build_precompute(model, disc, verbose=False)
    print(
        f"  n_age={pc.n_age}  n_z={pc.n_z}  N_state={pc.N_state}  n_w={pc.n_w}  "
        f"n_state_quad={pc.n_state_quad}  n_ret_quad={pc.n_ret_quad}  gamma={gamma}",
        flush=True,
    )

    t0 = time.time()
    C, S, B, diag = run_lifecycle_solver(model, pc, sc, verbose=1, solve_control=solve_control)
    wall = time.time() - t0
    print(f"\n  Solve wall: {wall:.1f}s = {wall / 60:.2f} min", flush=True)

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
            "system_title": f"Convergence ({grid_tag}) — real_eh_lambda, lambda={lam}, gamma={gamma}",
            "state_names": ["cape", "spr", "y_1"],
        },
        "term_premium_dataset": TERM_PREMIUM_DATASET,
        "term_premium_theta": lam,
        "gamma_override": gamma,
        "var_csv_path": csv_path,
        "bundle_name": bundle_name,
        "wall_time_seconds": float(wall),
        "scope": f"convergence_lifecycle_real_eh_lambda_gamma{int(gamma)}",
        "convergence_step": int(step_idx + 1),
        "convergence_n_steps": int(len(SWEEP_GRIDS)),
    }

    print(f"  Saving bundle to {bundle_dir}/ ...", flush=True)
    save_policy_bundle(bundle_dir, C, S, B, diagnostics=diag, run_config=run_config_snapshot,
                       overwrite=True, wealth_grid=pc.wealth_grid)
    return bundle_dir, "OK", wall


def main():
    args = parse_args()
    signal.signal(signal.SIGTERM, _sigterm_to_keyboardinterrupt)
    lam, gamma = float(args.lam), float(args.gamma)
    steps = sorted(set(args.steps))
    if any(s < 1 or s > len(SWEEP_GRIDS) for s in steps):
        raise SystemExit(f"--steps must be within 1..{len(SWEEP_GRIDS)}")

    base_config = dict(BASE_CONFIG)
    base_config["gamma"] = gamma

    print("=" * 70, flush=True)
    print(f"CONVERGENCE SWEEP — real_eh_lambda lambda={lam}  gamma={gamma}", flush=True)
    for s in steps:
        g = SWEEP_GRIDS[s - 1]
        sgs = g["state_grid_sizes"]
        nc = g["n_z"] * sgs[0] * sgs[1] * sgs[2] * 100
        print(f"  step {s}: state={sgs}  nz={g['n_z']}  cells={nc:,}  "
              f"chunks={args.chunks or g['cell_vmap_chunks']}", flush=True)
    print("=" * 70, flush=True)
    if args.dry_run:
        print("dry run: stopping before model build", flush=True)
        return

    import jax
    print(f"JAX devices: {jax.devices()}", flush=True)

    # The VAR is built once and shared by every grid step.
    t0 = time.time()
    system = prepare_canonical_predictability_system(term_premium_theta=lam)
    var_config = system["var_config"]
    csv_path = var_config.get("csv_path", "?")
    print(f"\nVAR CSV: {csv_path}", flush=True)
    print(f"VAR estimation: {var_config.get('estimation', '?')}", flush=True)
    print(f"VAR build wall: {time.time() - t0:.1f}s", flush=True)

    total_t0 = time.time()
    results = []
    for s in steps:
        g = SWEEP_GRIDS[s - 1]
        try:
            bundle_dir, status, wall = run_one_step(s - 1, g, base_config, var_config, csv_path, lam, gamma, args.chunks)
            results.append({"step": s, "grid": g, "bundle": bundle_dir, "status": status, "wall_sec": wall})
        except KeyboardInterrupt:
            print(f"\n[KeyboardInterrupt] step {s} interrupted — stopping sweep", flush=True)
            results.append({"step": s, "grid": g, "bundle": None, "status": "INTERRUPTED", "wall_sec": None})
            break
        except Exception as exc:
            print(f"\n[ERROR step {s}] {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
            results.append({"step": s, "grid": g, "bundle": None, "status": f"FAILED: {type(exc).__name__}", "wall_sec": None})

    total_wall = time.time() - total_t0
    print("\n" + "=" * 70, flush=True)
    print(f"CONVERGENCE SWEEP DONE  total wall={total_wall / 3600:.2f} hr", flush=True)
    print("=" * 70, flush=True)
    for r in results:
        g = r["grid"]
        w = f"{r['wall_sec'] / 60:.1f} min" if r["wall_sec"] else "—"
        print(f"  step {r['step']}: state={g['state_grid_sizes']} nz={g['n_z']}  {r['status']:>10}  wall={w}", flush=True)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    main()
