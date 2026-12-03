"""Overnight full lifecycle solve — real_eh_lambda VAR.

Reads TERM_PREMIUM_THETA and TERM_PREMIUM_DATASET from configs/_canonical.py
so per-instance lambda selection (set via sed on canonical.py) works.

Seeds the production checkpoint dir from saved_runs/test_retire_real_eh_lambda_{lam_str}/
so ages 67-99 (already solved) are picked up via the resume path; the solver
then computes ages 66-22 only.

Belts and suspenders:
  - SIGTERM handler -> KeyboardInterrupt so cloud shutdowns flush partial bundle
  - checkpoint_every_n_ages=1, save_on_interrupt=True (already in SolveControl)
  - ckpt_sync tmux sidecar on the instance handles continuous S3 push
  - End-of-run aws s3 sync of the final bundle

Spec matches the retire bundles exactly (so the discriminant hash matches and
the seeded retire checkpoint is consumed by the resume path).
"""
import os, signal, time, shutil, subprocess, sys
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
from lifecycle.policy_io import save_policy_bundle


def _sigterm_to_keyboardinterrupt(signum, frame):
    print(f"\n[SIGTERM received] raising KeyboardInterrupt to flush bundle...", flush=True)
    raise KeyboardInterrupt()


signal.signal(signal.SIGTERM, _sigterm_to_keyboardinterrupt)


lam_str = str(float(TERM_PREMIUM_THETA)).replace(".", "p")  # 1.0 -> "1p0", 0.5 -> "0p5", 0.0 -> "0p0"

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
    cell_vmap_chunks=64,  # H100 80GB sweet spot (A100 used 256)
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
print(f"OVERNIGHT LIFECYCLE — real_eh_lambda lambda={TERM_PREMIUM_THETA}", flush=True)
print(f"  state=(12,12,12) n_z=20 n_wealth=100 n_savings=100 wmax=500", flush=True)
print(f"  Newton mi=15 chunks=64 gather=f32  youngest=22", flush=True)
print("=" * 70, flush=True)

import jax
print(f"JAX devices: {jax.devices()}", flush=True)

t0 = time.time()
system = prepare_canonical_predictability_system()
var_config = system["var_config"]
csv_path = var_config.get("csv_path", "?")
print(f"\nVAR CSV: {csv_path}", flush=True)
print(f"VAR estimation: {var_config.get('estimation','?')}", flush=True)

model = build_model(BASE_CONFIG, var_config, verbose=False)
pc = build_precompute(model, disc, verbose=True)
print(f"Setup wall: {time.time() - t0:.1f}s", flush=True)
print(
    f"  n_age={pc.n_age}  n_z={pc.n_z}  N_state={pc.N_state}  n_w={pc.n_w}  "
    f"n_state_quad={pc.n_state_quad}  n_ret_quad={pc.n_ret_quad}",
    flush=True,
)

# ----- Seed checkpoint from retire bundle (ages 67-99 already solved) -----
production_ckpt = _default_checkpoint_path(model, disc, 22, sc)
retire_bundle = os.path.join("saved_runs", f"test_retire_real_eh_lambda_{lam_str}")
ckpt_npz = os.path.join(production_ckpt, "policy_arrays.npz")

if not os.path.exists(ckpt_npz):
    if os.path.exists(os.path.join(retire_bundle, "policy_arrays.npz")):
        os.makedirs(production_ckpt, exist_ok=True)
        for fn in ("policy_arrays.npz", "metadata.json", "wealth_grid.npy"):
            src = os.path.join(retire_bundle, fn)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(production_ckpt, fn))
        # Rebuild a minimal diagnostics.pkl from the policy arrays themselves
        # (the source retire diagnostics.pkl may have a numpy ABI mismatch on
        # the instance — np._core present in numpy>=2.0 may be absent here).
        import pickle
        arrs = np.load(os.path.join(production_ckpt, "policy_arrays.npz"))
        C_arr = arrs["C"] if "C" in arrs.files else arrs[arrs.files[0]]
        nan_per_age = np.isnan(C_arr).reshape(C_arr.shape[0], -1).any(axis=1)
        solved_age_mask = (~nan_per_age).astype(bool)
        wealth_grid = np.load(os.path.join(production_ckpt, "wealth_grid.npy"))
        import hashlib
        wealth_grid_hash = hashlib.sha256(np.ascontiguousarray(wealth_grid, dtype=np.float64).tobytes()).hexdigest()
        diag_synth = {
            "solved_age_mask": solved_age_mask,
            "wealth_grid_hash": wealth_grid_hash,
            "disc_config": disc._asdict(),
        }
        with open(os.path.join(production_ckpt, "diagnostics.pkl"), "wb") as f:
            pickle.dump(diag_synth, f, protocol=4)
        print(f"\n[seed] copied retire bundle -> {production_ckpt}/", flush=True)
        print(f"[seed] synthetic diagnostics.pkl: solved {int(solved_age_mask.sum())}/{len(solved_age_mask)} ages", flush=True)
    else:
        print(f"\n[seed] WARN: retire bundle not found at {retire_bundle}, full backward induction will run", flush=True)
else:
    print(f"\n[seed] production checkpoint already present at {production_ckpt}/", flush=True)

print(f"\nSolving full lifecycle (ages 22..99)...", flush=True)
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

BUNDLE_NAME = f"lifecycle_real_eh_lambda_{lam_str}"
BUNDLE_DIR = os.path.join("saved_runs", BUNDLE_NAME)
run_config_snapshot = {
    "base_config": dict(BASE_CONFIG),
    "discretization_config": disc._asdict(),
    "solver_config": sc._asdict(),
    "solve_control": solve_control._asdict(),
    "predictability_ablation": {
        "system_code": "full", "system_label": "full_system_real",
        "system_title": f"Full System (real_eh_lambda, lambda={TERM_PREMIUM_THETA})",
        "state_names": ["cape", "spr", "y_1"],
    },
    "term_premium_dataset": TERM_PREMIUM_DATASET,
    "term_premium_theta": float(TERM_PREMIUM_THETA),
    "var_csv_path": csv_path,
    "bundle_name": BUNDLE_NAME,
    "wall_time_seconds": float(solve_wall),
    "scope": "lifecycle_full_real_eh_lambda",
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
