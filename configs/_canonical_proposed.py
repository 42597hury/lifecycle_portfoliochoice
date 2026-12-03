"""Production-config proposal v2 (2026-05-09) — user-specified high-resolution.

Untracked scratch artefact. The user's chosen knobs (relative to v1):

  - max_iter:            30   -> 100   (back to operational default)
  - max_backtrack_iter:   5   -> 10    (back to solver default)
  - state_grid_sizes: (5,5,5) -> (12,12,12)   (~13.8x N_state)
  - n_state_quad_nodes: (3,3,5) -> (4,4,4)    (drops y_1 K-bump for uniform K=4)
  - n_ret_nodes_1d:    (4, 4) -> (4, 4)        (unchanged)
  - n_savings:           180  -> 100  (n_wealth matched per EGM convention)
  - n_wealth:            180  -> 100
  - n_z:                  11  -> 30   (System I GREEN-on-both-readings)

Everything else carries over from `configs/_canonical.py`.

Wall projection on 1x A100 SXM4 (per COMPLEXITY_WALL_TIME_2026-05-06.md
formula): see PRODUCTION_CONFIG_SYNTHESIS_2026-05-09.md addendum or the
inline calculation in this file's commit message. Headline: ~17 days fp64
/ ~14 days with gather_precision='f32', well over the 18 h budget on 1x
A100. Stronger hardware (B200 / multi-GPU) reduces this proportionally.

HBM check: per-cell working set ~1.5 MB at the proposed shape; total
vmap working set ~80 GB at n_z*N_state = 30*1728 = 51,840 cells -- right
at the 1x A100 80 GB HBM ceiling. cell_vmap_chunks=2 is set below to
provide a 2x safety margin (target 40 GB working set per chunk).

Do NOT import from runners. The production canonical in `_canonical.py`
should be edited to match this once user has reviewed and any pre-flight
gates have cleared.
"""

from configs._canonical import BASE_CONFIG, PREDICTABILITY_SYSTEM  # noqa: F401
from lifecycle.model import DiscretizationConfig, SolveControl, SolverConfig

PROPOSED_DISC = DiscretizationConfig(
    n_wealth=100,
    wealth_min=0.01,
    wealth_max=750.0,
    n_savings=100,
    state_grid_sizes=(12, 12, 12),
    state_grid_mode="cholesky",
    state_n_stds=(2.0, 2.25, 2.25),
    n_z=30,
    n_stds=3.0,
    n_eps_nodes=4,
    n_eta_nodes=3,
    n_ret_nodes_1d=(4, 4),
    ret_lobatto_Z=None,
    n_state_quad_nodes=(4, 4, 4),
    state_lobatto_Z=None,
)

PROPOSED_SOLVER = SolverConfig(
    tol=1e-6,
    max_iter=100,
    max_backtrack_iter=5,
    init_alpha_s=0.85,
    init_alpha_b=0.44,
    use_line_search=True,
    delta_bequest=0.0,
    gather_precision="f32",
    cell_vmap_chunks=2,
)

PROPOSED_SOLVE_CONTROL = SolveControl(
    checkpoint_every_n_ages=1,
    save_on_interrupt=True,
    return_partial_on_interrupt=True,
)
