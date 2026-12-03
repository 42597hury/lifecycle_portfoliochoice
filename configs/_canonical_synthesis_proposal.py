"""Synthesis-proposal canonical (2026-05-08): pre-solve arbitrage check target.

Imports BASE_CONFIG from the live canonical and overrides only the discretization
fields the synthesis report's recommendation (plus user edits) chose. Used by
verify/arbitrage.py for the pre-solve discrete-cloud arbitrage gate.

This file is a scratch artefact; do NOT import from runners. The production
canonical in `_canonical.py` should be edited to match this once arbitrage,
calibration, and any other gates have cleared.
"""

from configs._canonical import BASE_CONFIG  # noqa: F401
from lifecycle.model import DiscretizationConfig, SolverConfig

disc_config = DiscretizationConfig(
    n_wealth=120,
    wealth_min=0.13,
    wealth_max=750.0,
    n_savings=120,
    state_grid_sizes=(5, 5, 4, 6),
    state_grid_mode="cholesky",
    state_n_stds=(2.0, 2.25, 2.0, 2.25),
    n_z=15,
    n_stds=3.0,
    n_eps_nodes=4,
    n_eta_nodes=3,
    n_ret_nodes_1d=(4, 4),
    ret_lobatto_Z=None,
    n_state_quad_nodes=(3, 3, 3, 5),
    state_lobatto_Z=None,
)

solver_config = SolverConfig(
    tol=1e-7,
    max_iter=60,
    max_backtrack_iter=5,
    init_alpha_s=0.85,
    init_alpha_b=0.44,
    use_line_search=True,
    delta_bequest=0.0,
)
