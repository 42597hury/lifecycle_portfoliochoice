"""Experiment config: no estimated real term premium (theta = 0).

Build the theta datasets first:

    python data/build_var_dataset_term_premium_scale.py

This config selects data/term_premium_scaling/var_dataset_theta_0p00.csv for
the financial VAR. The yield, spread, and bond-return series are all built from
the same expectations-hypothesis 10-year real yield.
"""

from configs._canonical import (
    BASE_CONFIG,
    CANONICAL_DISC,
    CANONICAL_SOLVER,
    CANONICAL_SOLVE_CONTROL,
    PREDICTABILITY_SYSTEM,
    prepare_canonical_predictability_system,
    resolve_var_csv_path,
)

TERM_PREMIUM_THETA = 0.0
VAR_CSV_PATH = resolve_var_csv_path(TERM_PREMIUM_THETA)
BUNDLE_SUFFIX = "_term_premium_theta0"

base_config = BASE_CONFIG
system_setup = prepare_canonical_predictability_system(
    term_premium_theta=TERM_PREMIUM_THETA,
    system=PREDICTABILITY_SYSTEM,
    disc_config_template=CANONICAL_DISC,
)
var_config = system_setup["var_config"]
disc_config_template = system_setup["disc_config"]
solver_config = CANONICAL_SOLVER
SOLVE_CONTROL = CANONICAL_SOLVE_CONTROL

