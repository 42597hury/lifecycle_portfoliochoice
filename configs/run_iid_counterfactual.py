"""iid (Merton / CCV-Constant) counterfactual lifecycle solve — local laptop.

Solves the no-predictability counterfactual against which hedging demand in
the Full System headline is measured. Built on the System 1 backbone with
Phi=0 everywhere and Omega[ret,ret] = sample unconditional Cov(xr, xb);
state is collapsed to a single cell at z_bar[y_1] so log_R_bill is constant
at the historical mean real bill yield.

Modes:
  --smoke : ages 67-99, tiny grids (n_wealth=40, n_z=5). ~1-3 min on laptop.
            Verifies the construction asserts and the precompute single-cell
            state grid before committing to the full solve.
  (default): ages 22-99 at production grid (n_wealth=100, n_savings=100,
             n_z=20, n_eps=4, n_eta=3, n_ret_nodes_1d=(4,4)). Expected ~1-3 h
             on a Windows laptop CPU; state collapse makes this ~110,000x
             cheaper than the production Full System solve on the state side.

VAR data: reads TERM_PREMIUM_THETA and TERM_PREMIUM_DATASET from
configs/_canonical.py so the iid bundle pairs cleanly with the headline
Full bundle on the same theta dataset.
"""
import argparse
import os
import sys
import time

import numpy as np

# Make `configs` importable when run via `python configs/run_iid_counterfactual.py`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs._canonical import (
    BASE_CONFIG,
    TERM_PREMIUM_THETA,
    TERM_PREMIUM_DATASET,
    prepare_canonical_predictability_system,
)
from lifecycle.model import DiscretizationConfig, SolverConfig, SolveControl
from lifecycle.precompute import build_model, build_precompute
from lifecycle.solver import run_lifecycle_solver
from lifecycle.policy_io import save_policy_bundle


def _build_disc(smoke: bool) -> DiscretizationConfig:
    """Build the 3-axis (cape, spr, y_1) template; iid axes collapsed downstream.

    The projector in `lifecycle.predictability_ablation` requires the template
    to carry all 3 canonical axes (cape, spr, y_1) and projects per name onto
    the target system's state. The `spec.code == "iid"` branch then overrides
    the projected axes to (1,) for state_grid_sizes and n_state_quad_nodes.
    Template values for the to-be-collapsed axes are therefore inert.
    """
    if smoke:
        return DiscretizationConfig(
            n_wealth=40,
            wealth_min=0.01,
            wealth_max=500.0,
            n_savings=40,
            state_grid_sizes=(1, 1, 1),     # inert; iid override -> (1,)
            state_grid_mode="cholesky",
            state_n_stds=(3.0, 3.0, 3.0),
            n_z=5,
            n_stds=3.0,
            n_eps_nodes=4,
            n_eta_nodes=3,
            n_ret_nodes_1d=(4, 4),
            ret_lobatto_Z=None,
            n_state_quad_nodes=(1, 1, 1),   # inert; iid override -> (1,)
            state_lobatto_Z=None,
        )
    # Production-matched disc (state axes collapsed for iid).
    return DiscretizationConfig(
        n_wealth=100,
        wealth_min=0.01,
        wealth_max=500.0,
        n_savings=100,
        state_grid_sizes=(1, 1, 1),         # inert; iid override -> (1,)
        state_grid_mode="cholesky",
        state_n_stds=(3.0, 3.0, 3.0),
        n_z=20,
        n_stds=3.0,
        n_eps_nodes=4,
        n_eta_nodes=3,
        n_ret_nodes_1d=(4, 4),
        ret_lobatto_Z=None,
        n_state_quad_nodes=(1, 1, 1),       # inert; iid override -> (1,)
        state_lobatto_Z=None,
    )


def _verify_iid_construction(var_config, pc, data):
    """Independent re-check of the spec asserts on the assembled artefacts.

    `_make_iid_returns_var_config` already runs construction-time asserts,
    but we re-verify here against the in-memory `pc` so any downstream
    propagation issue (e.g. an unexpected state-grid value) is caught at
    the script boundary, not deep in the solver.
    """
    state_idx = list(var_config["state_indices"])
    ret_idx = list(var_config["return_indices"])

    # 1. Phi is fully zero (including Phi[ret, state] / Phi_21).
    assert np.allclose(var_config["Phi"], 0.0), \
        "Phi must be zero everywhere — including Phi[ret, state]"

    # 2. Intercepts equal sample means.
    assert np.allclose(var_config["const"], var_config["z_bar"]), \
        "const must equal z_bar under Phi = 0"

    # 3. Omega[ret, ret] == sample unconditional covariance of (xr, xb).
    ret_names = [var_config["variable_names"][i] for i in ret_idx]
    sample_cov = np.cov(data[ret_names].to_numpy().T, ddof=1)
    Omega_ret = var_config["Omega"][np.ix_(ret_idx, ret_idx)]
    assert np.allclose(Omega_ret, sample_cov, atol=1e-10), \
        "Omega[ret,ret] must be sample unconditional covariance, not VAR residual"

    # 4. Cross-blocks zero.
    assert np.allclose(var_config["Omega"][np.ix_(state_idx, ret_idx)], 0.0)
    assert np.allclose(var_config["Omega"][np.ix_(ret_idx, state_idx)], 0.0)

    # 5. Bill is deterministic in the precompute: single state cell, value =
    # z_bar[y_1].
    assert pc.state_grid.shape[0] == 1, \
        f"iid state grid must have exactly 1 cell, got {pc.state_grid.shape[0]}"
    y_1_idx_state = var_config["y_1_index_in_state"]
    y_1_idx_full = var_config["state_indices"][y_1_idx_state]
    assert np.isclose(pc.state_grid[0, y_1_idx_state],
                      var_config["z_bar"][y_1_idx_full]), \
        "iid state-cell y_1 must equal z_bar[y_1]"

    print("iid construction asserts: OK", flush=True)
    print(f"  z_bar[y_1] = {float(var_config['z_bar'][y_1_idx_full]):.6f}", flush=True)
    print(f"  E[xr]      = {float(var_config['z_bar'][ret_idx[0]]):.6f}", flush=True)
    print(f"  E[xb]      = {float(var_config['z_bar'][ret_idx[1]]):.6f}", flush=True)
    print(f"  Cov(xr,xb) sample matrix (annual log):", flush=True)
    print(f"    {sample_cov[0,0]: .6e}  {sample_cov[0,1]: .6e}", flush=True)
    print(f"    {sample_cov[1,0]: .6e}  {sample_cov[1,1]: .6e}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true",
                        help="Ages 67-99, tiny grids; ~1-3 min. Default: full lifecycle.")
    args = parser.parse_args()

    smoke = bool(args.smoke)
    youngest_age = 67 if smoke else 22
    tag = "smoke" if smoke else "lifecycle"

    lam_str = str(float(TERM_PREMIUM_THETA)).replace(".", "p")  # 1.0 -> "1p0"
    disc = _build_disc(smoke=smoke)

    # Initial alphas seeded at the closed-form Merton optimum for the iid
    # sample-cov calibration (gamma=5, E[xr]=0.048, E[xb]=0.006,
    # Var(xr)=0.0374, Var(xb)=0.0040). Far enough from the Full System's
    # warm-start (0.85, 0.44) that the production max_iter=15 plus
    # max_backtrack=5 line search struggles to converge from cold start.
    sc = SolverConfig(
        tol=1e-6,
        max_iter=50,                      # cold-start needs more Newton room
        max_backtrack_iter=8,             # and a wider line-search budget
        init_alpha_s=0.35,                # Merton α_s @ γ=5 from sample cov
        init_alpha_b=0.40,                # Merton α_b @ γ=5 from sample cov
        use_line_search=True,
        delta_bequest=0.0,
        gather_precision="f32",
        cell_vmap_chunks=1,               # state collapsed -> no chunking needed
        wealth_dynamics_spec="ccv_log",
        use_backward_age_warm_start=True,
        failure_seed_from_neighbor=True,
    )

    solve_control = SolveControl(
        youngest_age_to_solve=youngest_age,
        checkpoint_every_n_ages=1,
        save_on_interrupt=True,
        return_partial_on_interrupt=True,
    )

    print("=" * 70, flush=True)
    print(f"iid COUNTERFACTUAL ({tag}) — {TERM_PREMIUM_DATASET} lambda={TERM_PREMIUM_THETA}", flush=True)
    print(f"  n_wealth={disc.n_wealth}  n_savings={disc.n_savings}  n_z={disc.n_z}", flush=True)
    print(f"  state_grid_sizes={disc.state_grid_sizes}  n_state_quad_nodes={disc.n_state_quad_nodes}", flush=True)
    print(f"  Newton mi=15 cell_vmap_chunks=1 gather=f32 youngest_age={youngest_age}", flush=True)
    print("=" * 70, flush=True)

    import jax
    print(f"JAX devices: {jax.devices()}", flush=True)

    t0 = time.time()
    system = prepare_canonical_predictability_system(
        system="iid",
        disc_config_template=disc,
    )
    var_config = system["var_config"]
    data = system["var_data"]
    csv_path = var_config.get("csv_path", "?")
    print(f"\nVAR CSV: {csv_path}", flush=True)
    print(f"VAR estimation tag: {var_config.get('estimation','?')}", flush=True)

    # The "iid" branch in prepare_predictability_system overrode the state
    # axes; the actual disc handed to precompute is in system["disc_config"].
    disc_for_solve = system["disc_config"]
    model = build_model(BASE_CONFIG, var_config, verbose=False)
    pc = build_precompute(model, disc_for_solve, verbose=True)
    print(f"Setup wall: {time.time() - t0:.1f}s", flush=True)
    print(
        f"  n_age={pc.n_age}  n_z={pc.n_z}  N_state={pc.N_state}  n_w={pc.n_w}  "
        f"n_state_quad={pc.n_state_quad}  n_ret_quad={pc.n_ret_quad}",
        flush=True,
    )

    _verify_iid_construction(var_config, pc, data)

    print(f"\nSolving (ages {youngest_age}..99) ...", flush=True)
    t0 = time.time()
    C, S, B, diag = run_lifecycle_solver(
        model, pc, sc, verbose=1, solve_control=solve_control,
    )
    solve_wall = time.time() - t0
    print(f"\nSolve wall: {solve_wall:.1f}s = {solve_wall/60:.2f} min = {solve_wall/3600:.2f} hr", flush=True)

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

    nih = diag.get("newton_iter_histogram")
    if nih is not None:
        print(f"  Newton iters: p50={nih['p50']:.0f} p95={nih['p95']:.0f} p99={nih['p99']:.0f} max={nih['max']}  (cap=15)", flush=True)
    bth = diag.get("backtrack_iter_histogram")
    if bth is not None:
        print(f"  Backtrack:    p50={bth['p50']:.1f} p95={bth['p95']:.1f} p99={bth['p99']:.1f} max={bth['max']}  (cap=5)", flush=True)
    print(f"  Total Newton failures: {diag.get('total_newton_failures', '?')}", flush=True)

    bundle_name = f"{tag}_iid_{TERM_PREMIUM_DATASET}_{lam_str}"
    bundle_dir = os.path.join("saved_runs", bundle_name)
    run_config_snapshot = {
        "base_config": dict(BASE_CONFIG),
        "discretization_config": disc_for_solve._asdict(),
        "solver_config": sc._asdict(),
        "solve_control": solve_control._asdict(),
        "predictability_ablation": {
            "system_code": "iid",
            "system_label": "iid_real",
            "system_title": "iid (Merton / CCV-Constant) counterfactual",
            "state_names": ["y_1"],
        },
        "term_premium_dataset": TERM_PREMIUM_DATASET,
        "term_premium_theta": float(TERM_PREMIUM_THETA),
        "var_csv_path": csv_path,
        "bundle_name": bundle_name,
        "wall_time_seconds": float(solve_wall),
        "scope": f"{tag}_iid_counterfactual",
    }
    print(f"\nSaving bundle to {bundle_dir}/ ...", flush=True)
    save_policy_bundle(
        bundle_dir, C, S, B,
        diagnostics=diag, run_config=run_config_snapshot,
        overwrite=True, wealth_grid=pc.wealth_grid,
    )

    print(f"\nDONE  wall={solve_wall/60:.2f} min  bundle: {bundle_dir}/", flush=True)


if __name__ == "__main__":
    main()
