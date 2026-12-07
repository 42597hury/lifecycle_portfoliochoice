"""
diagnostics.py -- terminal-age portfolio diagnostics for a solved policy.

  - diagnose_terminal_portfolio_states(...)  -- re-evaluates the terminal-age
    portfolio first-order conditions at the stored policy, state by state, and
    classifies each cell (interior solution / Newton failure / corner) so that
    failures can be traced to the economic region that produced them.

Used by the bundle verification tools in verify/.
"""

import numpy as np
from collections import namedtuple

from lifecycle.model import SolverConfig
from lifecycle.solver import (
    terminal_foc_jac_ccv,
    EC_INTERIOR, EC_NEWTON_FAIL,
)


DiagnosticResult = namedtuple('DiagnosticResult', ['status', 'title', 'detail'])

_W = 76  # output width


_TERMINAL_EXIT_LABELS = {
    EC_INTERIOR: "interior",
    EC_NEWTON_FAIL: "fail",
}


def _terminal_push_hint(foc_s, foc_b, tol):
    """Interpret terminal FOC signs as directions that still improve the objective."""
    scores = {
        "more_stock": foc_s,
        "more_bond": foc_b,
        "more_risky_both": foc_s + foc_b,
        "rotate_to_stock": foc_s - foc_b,
        "rotate_to_bond": foc_b - foc_s,
    }
    label, score = max(scores.items(), key=lambda kv: kv[1])
    if score <= tol:
        return "near_stationary", float(score)
    return label, float(score)


def _probe_terminal_directions(alpha_s, alpha_b, base_moment,
                               R_bill, scenario_weights, R_stock, R_bond, gamma,
                               probe_steps):
    """Check whether the exact terminal objective still improves along simple directions."""
    if not np.isfinite(base_moment):
        return "none", 0.0, 0.0, float("nan")

    directions = [
        ("more_stock", np.array([1.0, 0.0], dtype=float)),
        ("more_bond", np.array([0.0, 1.0], dtype=float)),
        ("more_risky_both", np.array([1.0, 1.0], dtype=float)),
        ("rotate_to_stock", np.array([1.0, -1.0], dtype=float)),
        ("rotate_to_bond", np.array([-1.0, 1.0], dtype=float)),
    ]

    best_label = "none"
    best_step = 0.0
    best_delta = 0.0

    for label, direction in directions:
        for step in probe_steps:
            test_s = alpha_s + step * direction[0]
            test_b = alpha_b + step * direction[1]
            alpha_bill = 1.0 - test_s - test_b
            R_port_test = test_s * R_stock + test_b * R_bond + alpha_bill * R_bill
            if np.any((scenario_weights > 0.0) & (R_port_test <= 0.0)):
                test_moment = np.inf
            else:
                test_moment = float(np.sum(scenario_weights * np.power(R_port_test, 1.0 - gamma)))
            if not np.isfinite(test_moment):
                continue
            delta = float(test_moment - base_moment)
            if delta < best_delta:
                best_label = label
                best_step = float(step)
                best_delta = delta

    rel_delta = float(best_delta / base_moment) if base_moment > 0.0 else float("nan")
    return best_label, best_step, best_delta, rel_delta


def _build_arithmetic_returns_at_i_s(i_s, pc):
    """Reconstruct ``(scenario_weights, R_bill, R_stock, R_bond)`` for state ``i_s``
    in arithmetic form. Used by ``_probe_terminal_directions`` to evaluate the
    exact terminal objective ``E[R_port^{1-gamma}]`` under the simulated economy
    (the solver itself uses CCV log-returns internally).

    Builds the same (state-quadrature x return-quadrature) scenario set the
    solver integrates over, but exponentiated to gross arithmetic returns.
    """
    state_grid = np.asarray(pc.state_grid, dtype=float)
    const_r = np.asarray(pc.const_r, dtype=float)
    A_r = np.asarray(pc.A_r, dtype=float)
    M_v_nodes = np.asarray(pc.M_v_nodes, dtype=float)
    ret_nodes = np.asarray(pc.ret_nodes, dtype=float)
    v_weights = np.asarray(pc.v_weights, dtype=float)
    ret_weights = np.asarray(pc.ret_weights, dtype=float)

    model = pc.model
    if model.y_1_index_in_state is None:
        raise ValueError(
            "diagnostics scenario builder requires y_1_index_in_state on "
            "the state grid (real-yields bill anchor)."
        )
    y_1_idx = int(model.y_1_index_in_state)
    xr_pos = int(model.ret_names.index("xr"))
    xb_pos = int(model.ret_names.index("xb"))

    base_mu_r = const_r + A_r @ state_grid[i_s]            # (n_ret,)
    mu_r_per = base_mu_r[None, :] + M_v_nodes              # (n_state_quad, n_ret)
    # Real-yields bill: log_R_bill_{t+1} = state_t[y_1_idx] (deterministic).
    log_R_bill = np.broadcast_to(
        state_grid[i_s, y_1_idx],
        (M_v_nodes.shape[0], ret_nodes.shape[0]),
    )
    log_x_s    = mu_r_per[:, xr_pos:xr_pos+1] + ret_nodes[None, :, xr_pos]
    log_x_b    = mu_r_per[:, xb_pos:xb_pos+1] + ret_nodes[None, :, xb_pos]

    R_bill = np.exp(log_R_bill)
    R_stock = R_bill * np.exp(log_x_s)
    R_bond = R_bill * np.exp(log_x_b)

    scenario_weights = v_weights[:, None] * ret_weights[None, :]   # (n_state_quad, n_ret_quad)
    return scenario_weights, R_bill, R_stock, R_bond


def _evaluate_terminal_foc_at_policy(i_s, alpha_s, alpha_b, s_val,
                                      pcj, model, delta):
    """Evaluate ``terminal_foc_jac_ccv`` at the solved policy iterate.

    Uses the same machinery the JAX solver used to compute the FOC, so the
    residual reported here is interpretable in the same units as the solver's
    internal convergence check. Under the shifted (luxury) bequest the FOC
    depends on ``s_val`` through the bequest argument — caller passes the
    savings level corresponding to the sampled (alpha_s, alpha_b) iterate.
    """
    import jax.numpy as jnp
    state_grid_i = pcj.state_grid[i_s]
    base_mu_r = pcj.const_r + pcj.A_r @ state_grid_i
    mu_r_per = base_mu_r[None, :] + pcj.M_v_nodes
    # Real-yields bill: log_R_bill_{t+1} = state_t[y_1_idx] (deterministic).
    n_state_quad = pcj.M_v_nodes.shape[0]
    n_ret_quad = pcj.ret_nodes.shape[0]
    log_R_bill = jnp.broadcast_to(
        state_grid_i[pcj.y_1_idx], (n_state_quad, n_ret_quad)
    )
    log_x_s    = mu_r_per[:, pcj.xr_pos, None] + pcj.ret_nodes[None, :, pcj.xr_pos]
    log_x_b    = mu_r_per[:, pcj.xb_pos, None] + pcj.ret_nodes[None, :, pcj.xb_pos]

    A_is = pcj.annuity_factors[i_s]
    fs, fb, J_ss, J_bb, J_sb, V_dot = terminal_foc_jac_ccv(
        jnp.float64(alpha_s), jnp.float64(alpha_b),
        jnp.float64(s_val), A_is,
        log_R_bill, log_x_s, log_x_b, pcj.weight_kv_kr,
        pcj.sigma2_xr, pcj.sigma2_xb, pcj.sigma_xrxb,
        jnp.float64(model.gamma),
        jnp.float64(model.b_bar),
        jnp.float64(delta),
    )
    return float(fs), float(fb), float(J_ss), float(J_bb), float(J_sb), float(V_dot)


def diagnose_terminal_portfolio_states(model, pc, C_mat, S_mat, B_mat,
                                       solver_config=None,
                                       max_fail_rows=12,
                                       probe_steps=(0.25, 0.5, 1.0, 2.0, 5.0),
                                       print_report=True):
    """Re-evaluate the terminal-age FOC at the solved JAX policy.

    The terminal policy returned by the JAX solver is z- and W-invariant
    (the bequest depends on (s, A_is) only), so any (z, w) slot is
    representative — we sample at ``[-1, 0, i_s, 0]`` per state.

    Parameters
    ----------
    C_mat, S_mat, B_mat : (n_age, n_z, N_state, n_w) arrays from
        ``run_lifecycle_solver``. Only the terminal slice is used.

    Returns
    -------
    results : dict
        Keys: 'summary', 'rows', 'fail_rows'
    """
    if solver_config is None:
        solver_config = SolverConfig()

    from lifecycle.solver import _pc_to_jnp
    from lifecycle.model import DELTA_BEQUEST
    delta = solver_config.delta_bequest if solver_config.delta_bequest >= 0.0 else DELTA_BEQUEST
    pcj = _pc_to_jnp(pc, delta)

    mode = "UNCONSTRAINED"
    rows = []

    # Sample at a mid-grid wealth point so the implied savings level is in
    # interior territory (not the EGM anchor floor at i_w=0).
    w_slot = int(pc.n_w // 2)
    wealth_at_slot = float(pc.wealth_grid[w_slot])

    for i_s in range(pc.N_state):
        opt_s = float(S_mat[-1, 0, i_s, w_slot])
        opt_b = float(B_mat[-1, 0, i_s, w_slot])
        opt_c = float(C_mat[-1, 0, i_s, w_slot])
        s_val = max(wealth_at_slot - opt_c, 1e-12)

        foc_s, foc_b, J_ss, J_bb, J_sb, V_dot = _evaluate_terminal_foc_at_policy(
            i_s, opt_s, opt_b, s_val, pcj, model, delta,
        )
        moment = V_dot
        foc_norm = float(np.hypot(foc_s, foc_b))
        jac = np.array([[J_ss, J_sb], [J_sb, J_bb]], dtype=float)
        eigvals = np.linalg.eigvalsh(jac)
        abs_eigs = np.abs(eigvals)
        cond_proxy = (float(abs_eigs.max() / abs_eigs.min())
                      if abs_eigs.min() > 1e-14 else float("inf"))
        det_jac = float(J_ss * J_bb - J_sb * J_sb)

        # Reconstruct arithmetic returns for the exact-objective probe.
        scenario_weights, R_bill_arr, R_stock, R_bond = _build_arithmetic_returns_at_i_s(i_s, pc)

        a_bill = 1.0 - opt_s - opt_b
        R_port = opt_s * R_stock + opt_b * R_bond + a_bill * R_bill_arr
        positive_mask = scenario_weights > 0.0
        min_r_port = float(np.min(R_port[positive_mask])) if np.any(positive_mask) else float("nan")
        max_r_port = float(np.max(R_port[positive_mask])) if np.any(positive_mask) else float("nan")

        # Exact terminal moment under arithmetic returns: E[R_port^{1-gamma}]
        # — used as the baseline for _probe_terminal_directions.
        if np.any((scenario_weights > 0.0) & (R_port <= 0.0)):
            base_moment = float("nan")
        else:
            base_moment = float(np.sum(scenario_weights * np.power(R_port, 1.0 - model.gamma)))

        push_hint, push_score = _terminal_push_hint(foc_s, foc_b, tol=solver_config.tol)
        probe_label, probe_step, probe_delta, probe_rel = _probe_terminal_directions(
            opt_s, opt_b, base_moment,
            R_bill_arr, scenario_weights, R_stock, R_bond, model.gamma, probe_steps,
        )

        # Exit code is now derived from the residual at the policy iterate.
        # ``foc_norm`` should be near zero (~tol*scale) for a converged solver.
        exit_code = EC_INTERIOR if foc_norm <= max(solver_config.tol, 1e-6) else EC_NEWTON_FAIL

        row = {
            "i_s": int(i_s),
            "state_values": np.asarray(pc.state_grid[i_s], dtype=float).copy(),
            "alpha_s": float(opt_s),
            "alpha_b": float(opt_b),
            "alpha_bill": float(a_bill),
            "moment": float(moment),
            "exit_code": int(exit_code),
            "exit_label": _TERMINAL_EXIT_LABELS.get(int(exit_code), f"ec_{int(exit_code)}"),
            "solver_resid": foc_norm,
            "foc_s": float(foc_s),
            "foc_b": float(foc_b),
            "foc_norm": foc_norm,
            "jac_det": det_jac,
            "jac_eig_minabs": float(abs_eigs.min()),
            "jac_eig_maxabs": float(abs_eigs.max()),
            "jac_cond_proxy": cond_proxy,
            "min_r_port": min_r_port,
            "max_r_port": max_r_port,
            "push_hint": push_hint,
            "push_score": push_score,
            "probe_label": probe_label,
            "probe_step": float(probe_step),
            "probe_delta": float(probe_delta),
            "probe_rel_delta": float(probe_rel),
        }
        rows.append(row)

    fail_rows = [row for row in rows if row["exit_code"] == EC_NEWTON_FAIL]
    solver_resids = np.array([row["solver_resid"] for row in rows], dtype=float)
    fail_resids = np.array([row["solver_resid"] for row in fail_rows], dtype=float)

    summary = {
        "mode": mode,
        "n_states": int(pc.N_state),
        "n_interior": int(sum(row["exit_code"] == EC_INTERIOR for row in rows)),
        "n_fail": int(len(fail_rows)),
        "resid_min": float(np.min(solver_resids)) if len(rows) else float("nan"),
        "resid_median": float(np.median(solver_resids)) if len(rows) else float("nan"),
        "resid_max": float(np.max(solver_resids)) if len(rows) else float("nan"),
        "fail_resid_min": float(np.min(fail_resids)) if len(fail_rows) else float("nan"),
        "fail_resid_median": float(np.median(fail_resids)) if len(fail_rows) else float("nan"),
        "fail_resid_max": float(np.max(fail_resids)) if len(fail_rows) else float("nan"),
    }

    if print_report:
        width = 108
        print("\n" + "=" * width)
        print("TERMINAL PORTFOLIO DIAGNOSTIC")
        print("=" * width)
        print(f"Mode: {mode}")
        print(f"States: {summary['n_states']}  interior={summary['n_interior']}  "
              f"fail={summary['n_fail']}")
        print(f"FOC residuals at policy: min={summary['resid_min']:.3e}  "
              f"median={summary['resid_median']:.3e}  max={summary['resid_max']:.3e}")

        if summary["n_fail"] == 0:
            print("No terminal failures detected.")
        else:
            print(f"Fail residuals: min={summary['fail_resid_min']:.3e}  "
                  f"median={summary['fail_resid_median']:.3e}  max={summary['fail_resid_max']:.3e}")
            print("Interpretation guide: positive FOC_s / FOC_b means the terminal objective still")
            print("wants more stock / more bond at the reported iterate.")

            print()
            print(f"{'i_s':>4} {'alpha_s':>9} {'alpha_b':>9} {'a_bill':>9} "
                  f"{'||FOC||':>10} {'FOC_s':>10} {'FOC_b':>10} {'det(J)':>11} "
                  f"{'min R_p':>9} {'hint':>16} {'probe':>18}")

            ranked_fails = sorted(fail_rows, key=lambda row: row["solver_resid"], reverse=True)
            for row in ranked_fails[:max_fail_rows]:
                probe = row["probe_label"]
                if probe != "none":
                    probe = f"{probe}@{row['probe_step']:.2g} ({100.0 * row['probe_rel_delta']:.1f}%)"
                print(f"{row['i_s']:4d} {row['alpha_s']:9.4f} {row['alpha_b']:9.4f} "
                      f"{row['alpha_bill']:9.4f} {row['solver_resid']:10.3e} "
                      f"{row['foc_s']:10.3e} {row['foc_b']:10.3e} {row['jac_det']:11.3e} "
                      f"{row['min_r_port']:9.4f} {row['push_hint']:>16} {probe:>18}")

        print("=" * width)

    return {
        "summary": summary,
        "rows": rows,
        "fail_rows": fail_rows,
    }
