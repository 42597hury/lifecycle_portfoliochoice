"""Full life-cycle solve on the thesis production grid (Full System VAR).

Produces the policy bundles behind the main life-cycle figures:

    saved_runs/lifecycle_real_eh_lambda_{lam}/            gamma = 5 (canonical)
    saved_runs/lifecycle_real_eh_lambda_{lam}_gamma{g}/   gamma != 5

Usage (GPU strongly recommended; one solve is several hours on 4x H100):

    python runs/lifecycle_full.py --lam 1.0
    python runs/lifecycle_full.py --lam 0.0 --gamma 3
    python runs/lifecycle_full.py --lam 0.5 --seed-from saved_runs/retire_only_lambda_0p5

Options:
    --lam         term-premium intensity lambda in {0, 0.5, 1}
    --gamma       risk aversion (default 5)
    --chunks      cell_vmap_chunks; lower it if the GPU runs out of memory
    --seed-from   a retirement-only bundle whose solved ages (67-99) seed the
                  checkpoint so only the working years are computed
    --resume      keep an existing checkpoint for this configuration instead of
                  clearing it (the checkpoint hash does not include gamma, so a
                  stale checkpoint from another gamma would otherwise be reused)
    --dry-run     print the resolved configuration and exit before building

The run is interrupt-safe: a SIGTERM/Ctrl-C flushes a partial bundle, and the
solver checkpoints after every age.
"""
import argparse
import hashlib
import os
import pickle
import shutil
import signal
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs._canonical import (  # noqa: E402
    BASE_CONFIG, TERM_PREMIUM_DATASET, prepare_canonical_predictability_system,
)
from lifecycle.model import DiscretizationConfig, SolverConfig, SolveControl  # noqa: E402
from lifecycle.precompute import build_model, build_precompute  # noqa: E402
from lifecycle.solver import run_lifecycle_solver, _default_checkpoint_path  # noqa: E402
from lifecycle.policy_io import save_policy_bundle  # noqa: E402


def _sigterm_to_keyboardinterrupt(signum, frame):
    print("\n[SIGTERM received] raising KeyboardInterrupt to flush bundle...", flush=True)
    raise KeyboardInterrupt()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lam", type=float, required=True, choices=[0.0, 0.5, 1.0])
    p.add_argument("--gamma", type=float, default=5.0)
    p.add_argument("--chunks", type=int, default=64)
    p.add_argument("--seed-from", default=None, metavar="BUNDLE_DIR")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def seed_checkpoint_from_bundle(production_ckpt, retire_bundle, disc):
    """Copy a retirement-only bundle into the checkpoint dir so the solver
    resumes from age 66 instead of solving ages 67-99 again."""
    os.makedirs(production_ckpt, exist_ok=True)
    for fn in ("policy_arrays.npz", "metadata.json", "wealth_grid.npy"):
        src = os.path.join(retire_bundle, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(production_ckpt, fn))
    # Rebuild a minimal diagnostics.pkl from the policy arrays themselves so the
    # resume path does not depend on the source bundle's pickle being loadable.
    arrs = np.load(os.path.join(production_ckpt, "policy_arrays.npz"))
    C_arr = arrs["C"] if "C" in arrs.files else arrs[arrs.files[0]]
    nan_per_age = np.isnan(C_arr).reshape(C_arr.shape[0], -1).any(axis=1)
    solved_age_mask = (~nan_per_age).astype(bool)
    wealth_grid = np.load(os.path.join(production_ckpt, "wealth_grid.npy"))
    wealth_grid_hash = hashlib.sha256(
        np.ascontiguousarray(wealth_grid, dtype=np.float64).tobytes()
    ).hexdigest()
    diag_synth = {
        "solved_age_mask": solved_age_mask,
        "wealth_grid_hash": wealth_grid_hash,
        "disc_config": disc._asdict(),
    }
    with open(os.path.join(production_ckpt, "diagnostics.pkl"), "wb") as f:
        pickle.dump(diag_synth, f, protocol=4)
    print(f"[seed] copied {retire_bundle} -> {production_ckpt}/", flush=True)
    print(f"[seed] solved {int(solved_age_mask.sum())}/{len(solved_age_mask)} ages", flush=True)


def main():
    args = parse_args()
    signal.signal(signal.SIGTERM, _sigterm_to_keyboardinterrupt)

    lam = float(args.lam)
    gamma = float(args.gamma)
    lam_str = str(lam).replace(".", "p")           # 1.0 -> "1p0"
    gamma_tag = "" if gamma == 5.0 else f"_gamma{int(gamma)}"

    base_config = dict(BASE_CONFIG)
    base_config["gamma"] = gamma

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
        cell_vmap_chunks=int(args.chunks),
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

    bundle_name = f"lifecycle_real_eh_lambda_{lam_str}{gamma_tag}"
    bundle_dir = os.path.join("saved_runs", bundle_name)

    print("=" * 70, flush=True)
    print(f"FULL LIFECYCLE — real_eh_lambda  lambda={lam}  gamma={gamma}", flush=True)
    print("  state=(12,12,12) n_z=20 n_wealth=100 n_savings=100 wmax=500", flush=True)
    print(f"  Newton max_iter=15 chunks={args.chunks} gather=f32  youngest=22", flush=True)
    print(f"  bundle: {bundle_dir}/", flush=True)
    print("=" * 70, flush=True)
    if args.dry_run:
        print("dry run: stopping before model build", flush=True)
        return

    import jax
    print(f"JAX devices: {jax.devices()}", flush=True)

    t0 = time.time()
    system = prepare_canonical_predictability_system(term_premium_theta=lam)
    var_config = system["var_config"]
    csv_path = var_config.get("csv_path", "?")
    print(f"\nVAR CSV: {csv_path}", flush=True)
    print(f"VAR estimation: {var_config.get('estimation', '?')}", flush=True)

    model = build_model(base_config, var_config, verbose=False)
    pc = build_precompute(model, disc, verbose=True)
    print(f"Setup wall: {time.time() - t0:.1f}s", flush=True)
    print(
        f"  n_age={pc.n_age}  n_z={pc.n_z}  N_state={pc.N_state}  n_w={pc.n_w}  "
        f"n_state_quad={pc.n_state_quad}  n_ret_quad={pc.n_ret_quad}  gamma={gamma}",
        flush=True,
    )

    # ----- Checkpoint handling -----
    production_ckpt = _default_checkpoint_path(model, disc, 22, sc)
    ckpt_npz = os.path.join(production_ckpt, "policy_arrays.npz")
    if args.seed_from:
        if os.path.exists(ckpt_npz):
            print(f"[seed] checkpoint already present at {production_ckpt}/, not reseeding", flush=True)
        elif os.path.exists(os.path.join(args.seed_from, "policy_arrays.npz")):
            seed_checkpoint_from_bundle(production_ckpt, args.seed_from, disc)
        else:
            print(f"[seed] WARN: no bundle at {args.seed_from}; full backward induction will run", flush=True)
    elif args.resume:
        print(f"[resume] keeping any existing checkpoint at {production_ckpt}/", flush=True)
    elif os.path.isdir(production_ckpt):
        print(f"clearing stale checkpoint dir before launch: {production_ckpt}", flush=True)
        shutil.rmtree(production_ckpt)

    print("\nSolving full lifecycle (ages 22..99)...", flush=True)
    t0 = time.time()
    C, S, B, diag = run_lifecycle_solver(model, pc, sc, verbose=1, solve_control=solve_control)
    solve_wall = time.time() - t0
    print(f"\nSolve wall: {solve_wall:.1f}s = {solve_wall / 60:.2f} min = {solve_wall / 3600:.2f} hr", flush=True)

    print("\nSANITY", flush=True)
    solved_mask = np.asarray(diag.get("solved_age_mask", []), dtype=bool)
    print(f"  solved ages: {int(solved_mask.sum())}/{len(solved_mask)}", flush=True)
    if solved_mask.any():
        C_solved = np.asarray(C)[solved_mask]
        S_solved = np.asarray(S)[solved_mask]
        B_solved = np.asarray(B)[solved_mask]
        print(f"  NaN: C={int(np.isnan(C_solved).sum())} S={int(np.isnan(S_solved).sum())} B={int(np.isnan(B_solved).sum())}", flush=True)
        print(f"  Inf: C={int(np.isinf(C_solved).sum())} S={int(np.isinf(S_solved).sum())} B={int(np.isinf(B_solved).sum())}", flush=True)
        print(f"  alpha_s range: [{float(S_solved.min()):.3f}, {float(S_solved.max()):.3f}]", flush=True)
        print(f"  alpha_b range: [{float(B_solved.min()):.3f}, {float(B_solved.max()):.3f}]", flush=True)
        print(f"  C  range:      [{float(C_solved.min()):.4f}, {float(C_solved.max()):.4f}]", flush=True)
    nih = diag.get("newton_iter_histogram")
    if nih is not None:
        print(f"  Newton iters: p50={nih['p50']:.0f} p95={nih['p95']:.0f} p99={nih['p99']:.0f} max={nih['max']}  (cap=15)", flush=True)
    bth = diag.get("backtrack_iter_histogram")
    if bth is not None:
        print(f"  Backtrack:    p50={bth['p50']:.1f} p95={bth['p95']:.1f} p99={bth['p99']:.1f} max={bth['max']}  (cap=5)", flush=True)
    print(f"  Total Newton failures: {diag.get('total_newton_failures', '?')}", flush=True)

    run_config_snapshot = {
        "base_config": dict(base_config),
        "discretization_config": disc._asdict(),
        "solver_config": sc._asdict(),
        "solve_control": solve_control._asdict(),
        "predictability_ablation": {
            "system_code": "full", "system_label": "full_system_real",
            "system_title": f"Full System (real_eh_lambda, lambda={lam}, gamma={gamma})",
            "state_names": ["cape", "spr", "y_1"],
        },
        "term_premium_dataset": TERM_PREMIUM_DATASET,
        "term_premium_theta": lam,
        "gamma_override": gamma,
        "var_csv_path": csv_path,
        "bundle_name": bundle_name,
        "wall_time_seconds": float(solve_wall),
        "scope": f"lifecycle_full_real_eh_lambda{gamma_tag}",
    }
    print(f"\nSaving bundle to {bundle_dir}/ ...", flush=True)
    save_policy_bundle(bundle_dir, C, S, B, diagnostics=diag, run_config=run_config_snapshot,
                       overwrite=True, wealth_grid=pc.wealth_grid)
    print(f"\nDONE  wall={solve_wall / 3600:.2f} hr  bundle: {bundle_dir}/", flush=True)


if __name__ == "__main__":
    main()
