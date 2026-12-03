"""Pre-solve arbitrage diagnostic config: benchmark_inf_horizon discretization.

Mirrors verify/benchmark_inf_horizon.py: state_grid=(8,8,8),
state_n_stds=(2.0,2.25,2.25), n_state_quad=(3,3,5), state_lobatto_Z on y_1
axis at z=2.93, ret quadrature 3x3 with no Lobatto. Used as the comparison
point against the g9 cloud.
"""

from configs._canonical import BASE_CONFIG  # noqa: F401
from lifecycle.model import DiscretizationConfig

disc_config_template = DiscretizationConfig(
    n_wealth=180,
    wealth_min=0.05,
    wealth_max=750.0,
    n_savings=180,
    state_grid_sizes=(8, 8, 8),
    state_grid_mode="cholesky",
    state_n_stds=(2.0, 2.25, 2.25),
    n_z=1,
    n_stds=2.25,
    n_eps_nodes=4,
    n_eta_nodes=3,
    n_ret_nodes_1d=(3, 3),
    ret_lobatto_Z=None,
    n_state_quad_nodes=(3, 3, 5),
    state_lobatto_Z=(None, None, 2.93),
)
