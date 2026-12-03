"""Pre-solve arbitrage diagnostic config: g9 retire/IH discretization.

Mirrors verify/test_retire_g9.py and verify/test_inf_horizon_g9.py overrides
verbatim (state_grid=(9,9,9), state_n_stds=(3,3,3), n_state_quad=(4,4,4),
no Lobatto on either ret or state). Used by verify/arbitrage.py to test
whether the g9 discrete cloud admits spurious arbitrage at state corners.

Per-state-corner diagnostics depend only on (model + state grid + return
quadrature + state quadrature). n_z is irrelevant for this gate, so we set
n_z=1 to keep precompute cheap.
"""

from configs._canonical import BASE_CONFIG  # noqa: F401
from lifecycle.model import DiscretizationConfig

disc_config_template = DiscretizationConfig(
    n_wealth=100,
    wealth_min=0.01,
    wealth_max=750.0,
    n_savings=100,
    state_grid_sizes=(9, 9, 9),
    state_grid_mode="cholesky",
    state_n_stds=(3.0, 3.0, 3.0),
    n_z=1,
    n_stds=3.0,
    n_eps_nodes=4,
    n_eta_nodes=3,
    n_ret_nodes_1d=(4, 4),
    ret_lobatto_Z=None,
    n_state_quad_nodes=(4, 4, 4),
    state_lobatto_Z=None,
)
