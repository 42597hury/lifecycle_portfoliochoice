"""Canonical production config — single source of truth.

Every other config and script imports the exports below and overrides only
the fields it intentionally varies, so a change here propagates to every
downstream solve.

Exports:
  - PREDICTABILITY_SYSTEM
  - TERM_PREMIUM_THETA / VAR_CSV_PATH
  - BASE_CONFIG          (dict — economics)
  - CANONICAL_DISC       (DiscretizationConfig — discretization)
  - CANONICAL_SOLVER     (SolverConfig — numerical solver)

Model summary:
  The headline ("Full System") model has a 3-axis financial state vector
  (cape, spr, y_1) and a 2-element excess-return block (xr, xb). The real
  bill is conditionally risk-free with log return y_1. System 1 / System 2
  ablations select a subset of the state axes via
  lifecycle.predictability_ablation.

The rationale for each value is given in the comments next to it; see
docs/DESIGN.md and docs/STATE_SPACE.md for the surrounding methodology.
"""

from lifecycle.model import DiscretizationConfig, SolverConfig, SolveControl

PREDICTABILITY_SYSTEM = "full"


# --- Financial VAR data source ------------------------------------------------
# TERM_PREMIUM_THETA selects a yield-stage term-premium scaling dataset:
#   None -> active empirical baseline, data/var_dataset.csv
#   0.0  -> no estimated long-yield residual (expectations hypothesis holds)
#   1.0  -> full selected long-yield residual
#
# TERM_PREMIUM_DATASET names the dataset family. The shipped family is
# "real_eh_lambda" (data/real_eh_lambda_scaling/, built by
# data/build_var_dataset_real_eh_lambda.py; see docs/RETURNS.md). The
# "ar1_real" and "ccv_nominal" branches in resolve_var_csv_path() point at
# earlier dataset families whose builders are not part of this repository.
TERM_PREMIUM_THETA = 1.0
TERM_PREMIUM_DATASET = "real_eh_lambda"


def term_premium_theta_label(theta: float) -> str:
    """File-safe theta label, e.g. 1.0 -> "1p00", -0.5 -> "m0p50" (matches the dataset builders)."""
    return f"{float(theta):.2f}".replace("-", "m").replace(".", "p")


def resolve_var_csv_path(
    term_premium_theta: float | None = TERM_PREMIUM_THETA,
    *,
    term_premium_dataset: str = TERM_PREMIUM_DATASET,
) -> str:
    """Return the VAR CSV path implied by a term-premium theta selection."""
    if term_premium_theta is None:
        return "data/var_dataset.csv"
    label = term_premium_theta_label(float(term_premium_theta))
    if term_premium_dataset == "real_eh_lambda":
        return f"data/real_eh_lambda_scaling/var_dataset_lambda_{label}.csv"
    if term_premium_dataset == "ar1_real":
        return f"data/term_premium_scaling/var_dataset_theta_{label}.csv"
    if term_premium_dataset == "ccv_nominal":
        return f"data/ccv_nominal_yield_scaling/var_dataset_theta_{label}.csv"
    raise ValueError(f"Unknown term_premium_dataset: {term_premium_dataset!r}")


VAR_CSV_PATH = resolve_var_csv_path(
    TERM_PREMIUM_THETA,
    term_premium_dataset=TERM_PREMIUM_DATASET,
)


def prepare_canonical_predictability_system(
    *,
    term_premium_theta: float | None = TERM_PREMIUM_THETA,
    term_premium_dataset: str = TERM_PREMIUM_DATASET,
    system: str | int = PREDICTABILITY_SYSTEM,
    disc_config_template: DiscretizationConfig | None = None,
    builder_kwargs: dict | None = None,
):
    """Build the VAR/discretization bundle for the configured theta dataset."""
    from lifecycle.predictability_ablation import prepare_predictability_system

    # EH coherence: a theta=0 (lambda=0) dataset is constructed so that
    # E_t[xb]=0 in population, so the final VAR must impose Phi[xb,:]=0 and
    # z_bar[xb]=0.
    # Inject estimation="restricted_eh" unless the caller has already set it.
    resolved_kwargs = dict(builder_kwargs or {})
    if (
        term_premium_dataset in ("ccv_nominal", "real_eh_lambda")
        and term_premium_theta is not None
        and float(term_premium_theta) == 0.0
        and "estimation" not in resolved_kwargs
    ):
        resolved_kwargs["estimation"] = "restricted_eh"

    return prepare_predictability_system(
        system,
        csv_path=resolve_var_csv_path(
            term_premium_theta,
            term_premium_dataset=term_premium_dataset,
        ),
        disc_config_template=(
            CANONICAL_DISC if disc_config_template is None else disc_config_template
        ),
        builder_kwargs=resolved_kwargs or None,
    )


# ── Economics ───────────────────────────────────────────────────────────────
# NOTE: bequest spec is the shifted (luxury) form b̄·(W/A + δ)^{1-γ}/(1-γ);
# the shift parameter δ now lives entirely on CANONICAL_SOLVER.delta_bequest.
gamma, beta, b_bar = 5.0, 0.96, 10
start_age, retire_age, terminal_age = 22, 67, 99
b0, b1, b2, b3 = -6.142, 0.3040, -0.051, 0.002586
rho, pz = 0.991, 0.176
mu_eta1, sigma_eta1 = -0.524, 0.113
sigma_eta2 = 0.046
mu_eps1, sigma_eps1 = 0.134, 0.762
sigma_eps2 = 0.055
pe = 0.044

# NOTE: mu_eta2 and mu_eps2 are NOT free parameters; they are pinned by the
# zero-mean constraint E[eta] = E[eps] = 0:
#   mu_eta2 = -(pz / (1 - pz)) * mu_eta1
#   mu_eps2 = -(pe / (1 - pe)) * mu_eps1
# Both are derived inside `lifecycle.precompute.build_model` and stored on the
# resulting `LifecyclePortfolioModel` as the authoritative source of truth.
# They are intentionally absent from BASE_CONFIG so callers cannot
# accidentally pin a value that would silently violate the zero-mean
# constraint.
BASE_CONFIG = {
    "beta": beta, "gamma": gamma, "b_bar": b_bar,
    "start_age": start_age, "retire_age": retire_age, "terminal_age": terminal_age,
    "b0": b0, "b1": b1, "b2": b2, "b3": b3,
    "rho": rho, "pz": pz,
    "mu_eta1": mu_eta1, "sigma_eta1": sigma_eta1, "sigma_eta2": sigma_eta2,
    "pe": pe,
    "mu_eps1": mu_eps1, "sigma_eps1": sigma_eps1, "sigma_eps2": sigma_eps2,
}


# ── Discretization ──────────────────────────────────────────────────────────
# State vector is (cape, spr, y_1) for the Full System; System 1 / System 2
# slice this template via project_predictability_disc_config (cape and/or
# spr dropped, the same ordering preserved).
#
#   Axis 0 = cape  (slow equity-yield predictor)
#   Axis 1 = spr   (term spread)
#   Axis 2 = y_1   (real bill yield; bond-return refinement target, K-bump)
#
# wealth_min knobs: lifecycle and infinite-horizon paths use different floors.
#   The lifecycle solver keeps wealth_min=0.01 (canonical; see the wealth_min
#   comment further below for why this is load-bearing for the
#   constrained-corner clamp and for simulator coverage of SCF wealth mass).
#   The infinite-horizon fixed-point iteration is unstable at that floor: the
#   EGM lift-to-wealth-grid step produces a kink near the bottom of the grid
#   that the outer loop amplifies into non-monotone bond policies in
#   stationary equilibrium. IH scripts therefore call ih_disc_template() to
#   lift the floor to 0.10, which keeps the kink region off the grid.
LIFECYCLE_WEALTH_MIN = 0.01   # canonical, exposes the constrained-corner clamp
IH_WEALTH_MIN = 0.10          # keeps the IH outer loop clear of the lift-kink
                              # instability near the bottom of the wealth grid
#
# state_grid_sizes / state_n_stds: a stationary-mass audit of the discretized
#   VAR showed that a (2.0, 2.25, 2.25) bracket excluded ~9.16% of the VAR's
#   stationary mass onto the truncation corners (per-axis tails 2.4-4.6%).
#   Widening to (3.0, 3.0, 3.0) drops joint excluded mass to ~0.81%
#   (per-axis 0.27%) at zero compute cost (same number of cells, just wider
#   bracketing).
#
# n_state_quad_nodes=(3, 3, 5): K-bump preserved on the y_1 axis (last),
#   the long-standing bond-return refinement convention (M[xb, y_1] is the
#   dominant entry of M = Sigma_rs Sigma_ss^-1).
#
# state_lobatto_Z / ret_lobatto_Z = None: prescribed-tails Lobatto removed
#   on every axis; standard Gauss-Hermite throughout.
#
# n_ret_nodes_1d=(4, 4): bumped from (3, 3) following a per-axis quadrature
#   sensitivity sweep on the infinite-horizon benchmark.
#
# n_z=11, n_eps_nodes=4, n_eta_nodes=3: validated by n_z and eta/eps node
#   sensitivity sweeps on the income process (which is unchanged across
#   financial-state specifications).
#
# wealth_min: 0.01 AWI (~$540 2019). Lower bound of the wealth grid;
#   below the smallest real interior W_implied, the constrained-corner
#   clamp in _lift_to_wealth_grid sets c=W, alpha_s=alpha_b=0 — the
#   standard borrowing-constrained corner per Carroll (2006) / Druedahl &
#   Jorgensen (2017). Earlier values (0.13, 0.05) predate that clamp: the
#   constrained branch was not implemented, jnp.interp blended the
#   artificial anchor with the smallest interior solution, so wealth_min
#   had to stay above the kink to avoid the meaningless blend region. With
#   the clamp in place, wealth_min can drop below typical
#   first-real-W_implied, exposing the corner to downstream consumers
#   (simulator, EE residuals, arbitrage diagnostics). f32 spacing safety:
#   180 log1p-spaced points
#   0.01..750 give min_rel_diff32 = 3.77e-2 (~40,000x above the
#   8*eps_f32 ~= 9.5e-7 floor); enforced at runtime by
#   validate_wealth_grid() in precompute.py.
#   Initial-wealth defaults across notebooks/tests/scripts are 0.1..10.0
#   AWI — all >=10x above the floor.
CANONICAL_DISC = DiscretizationConfig(
    n_wealth=180,
    wealth_min=LIFECYCLE_WEALTH_MIN,
    wealth_max=750.0,
    n_savings=180,
    state_grid_sizes=(5, 5, 5),
    state_grid_mode="cholesky",
    state_n_stds=(3.0, 3.0, 3.0),
    n_z=11,
    n_stds=3.0,
    n_eps_nodes=4,
    n_eta_nodes=3,
    n_ret_nodes_1d=(4, 4),
    ret_lobatto_Z=None,
    n_state_quad_nodes=(3, 3, 5),
    state_lobatto_Z=None,
)


def ih_disc_template() -> DiscretizationConfig:
    """Return CANONICAL_DISC with wealth_min lifted to IH_WEALTH_MIN.

    The infinite-horizon fixed-point iteration is unstable at the lifecycle
    floor (see the wealth_min comments above); inf-horizon scripts should use
    this template rather than CANONICAL_DISC directly.
    """
    return CANONICAL_DISC._replace(wealth_min=IH_WEALTH_MIN)


# ── Numerical solver ────────────────────────────────────────────────────────
# tol=1e-6: tol=1e-7 was unreachable at high-savings cells, where the FOC
#   residual scale falls below fp64 precision relative to tol*scale.
#   Loosening to 1e-6 declares those cells converged without changing
#   actual policy precision.
# init_alpha_s=0.85, init_alpha_b=0.44: cold-start seeds at the long-run
#   mean portfolio of the Full System (used at the terminal age and wherever
#   the backward-age warm start is unavailable).
# delta_bequest=0.0: no luxury-bequest shifter; the baseline is the
#   un-shifted bequest. The shifter can be dialled back per-run if the
#   cliff at zero wealth is binding.
# gather_precision="f32": fp32 c_corners gather + interpolation; cast back
#   to fp64 BEFORE FOC / Newton arithmetic. Captures memory-bandwidth
#   savings without touching policy precision (verified to ~1e-4 relative
#   agreement vs f64 on prior canonicals).
CANONICAL_SOLVER = SolverConfig(
    tol=1e-6,
    max_iter=8000,
    init_alpha_s=0.85,
    init_alpha_b=0.44,
    use_line_search=True,
    delta_bequest=0.0,
    gather_precision="f32",
)


# ── Solve control ───────────────────────────────────────────────────────────
# Canonical defaults for partial solves and crash recovery. Configs that need
# to set youngest_age_to_solve should _replace() this rather than instantiate
# SolveControl directly, so checkpointing stays on by default.
CANONICAL_SOLVE_CONTROL = SolveControl(
    checkpoint_every_n_ages=1,
    save_on_interrupt=True,
    return_partial_on_interrupt=True,
)
