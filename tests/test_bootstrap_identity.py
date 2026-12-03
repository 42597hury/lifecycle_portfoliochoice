"""Identity test for the bootstrap pipeline.

When the bootstrap is run with identity resampling and the production AR(1)
held fixed (`inflation_mode="conditional"`), every downstream output must
reproduce the production pipeline to floating-point precision. Bootstrap donor
rows carry their original predecessor inputs, including the 1919 context for
the 1920 row, so the identity path must retain all 92 production observations.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DATA = REPO / "data"
if str(DATA) not in sys.path:
    sys.path.insert(0, str(DATA))

from lifecycle.bootstrap.donor_panel import build_donor_panel  # noqa: E402
from lifecycle.bootstrap.pipeline import (  # noqa: E402
    STATE_INDICES,
    XB_INDEX_IN_FINAL,
    _per_lambda_block,
    clm_return_from_yield_pairs_arr,
    compute_eh_real_long_yield_arr,
    estimate_construction_var,
    estimate_final_var,
    expected_average_inflation_arr,
    run_iteration,
)
from lifecycle.bootstrap.stationary_block import identity_indices  # noqa: E402

PROD_CSV_DIR = REPO / "data" / "real_eh_lambda_scaling"
LAMBDAS = (0.0, 0.5, 1.0)
ATOL = 1e-12


def _load_prod_csv(lam: float) -> pd.DataFrame:
    lam_str = f"{lam:.2f}".replace(".", "p")
    path = PROD_CSV_DIR / f"var_dataset_lambda_{lam_str}.csv"
    if not path.exists():
        pytest.skip(f"production CSV not found at {path}; run build_var_dataset_real_eh_lambda.py first")
    return pd.read_csv(path).set_index("year")


@pytest.fixture(scope="module")
def donor():
    return build_donor_panel()


@pytest.fixture(scope="module")
def identity_results(donor):
    donor_arrays = donor.as_arrays()
    id_idx = identity_indices(donor.T)[0]
    return run_iteration(
        donor_arrays=donor_arrays,
        idx=id_idx,
        lambdas=LAMBDAS,
        inflation_mode="conditional",
        production_ar1=donor.production_ar1,
        draw_id=-1,
    )


def _per_lambda_Z(donor, lam: float) -> pd.DataFrame:
    """Re-run the per-lambda block under identity + conditional, return (cape, spr, y_1, xr, xb)."""
    from lifecycle.bootstrap.pipeline import N_BOND

    arrs = donor.as_arrays()
    ar1 = donor.production_ar1
    pi_info = arrs["pi_info"]
    pi_info_lag = arrs["pi_info_lag"]
    R = arrs["R"]
    RLONG = arrs["RLONG"]
    R_lag = arrs["R_lag"]
    RLONG_lag = arrs["RLONG_lag"]
    CAPE = arrs["CAPE"]
    log_stock_gross = arrs["log_stock_gross"]

    E_pi_1 = expected_average_inflation_arr(pi_info, ar1, 1)
    E_pi_n = expected_average_inflation_arr(pi_info, ar1, N_BOND)
    E_pi_1_lag = expected_average_inflation_arr(pi_info_lag, ar1, 1)
    E_pi_n_lag = expected_average_inflation_arr(pi_info_lag, ar1, N_BOND)

    y_1 = np.log1p(R / 100.0) - E_pi_1
    y_n_real = np.log1p(RLONG / 100.0) - E_pi_n
    spr_obs = y_n_real - y_1
    y_1_lag = np.log1p(R_lag / 100.0) - E_pi_1_lag
    y_n_real_lag = np.log1p(RLONG_lag / 100.0) - E_pi_n_lag
    spr_obs_lag = y_n_real_lag - y_1_lag

    cvar = estimate_construction_var(y_1, spr_obs)
    y_10_EH = compute_eh_real_long_yield_arr(y_1, spr_obs, cvar)
    TP_R = y_n_real - y_10_EH
    y_10_EH_lag = compute_eh_real_long_yield_arr(y_1_lag, spr_obs_lag, cvar)
    TP_R_lag = y_n_real_lag - y_10_EH_lag

    Z, _ = _per_lambda_block(
        lam, y_1, y_10_EH, TP_R, y_1_lag, y_10_EH_lag, TP_R_lag,
        pi_info, log_stock_gross, CAPE,
    )
    years = donor.table.index.to_numpy()
    assert Z.shape[0] == len(years)
    return pd.DataFrame(Z, index=years, columns=["cape", "spr", "y_1", "xr", "xb"])


def test_identity_matches_production_csv_rows(donor):
    """For each lambda: bootstrap Z matrix == all production CSV rows 1920-2011."""
    for lam in LAMBDAS:
        boot_Z = _per_lambda_Z(donor, lam)
        prod = _load_prod_csv(lam)
        assert boot_Z.index.equals(prod.index), f"identity row index mismatch for lambda={lam}"
        assert len(boot_Z) == 92, f"identity path should retain 92 rows for lambda={lam}"
        for col in ["cape", "spr", "y_1", "xr", "xb"]:
            diff = (boot_Z[col] - prod[col]).abs().max()
            assert diff < ATOL, (
                f"lambda={lam}, col={col}: max abs diff = {diff:.3e} > {ATOL:.0e}"
            )


def test_identity_final_var_matches_production(donor):
    """For each lambda: final-VAR Phi and z_bar match what the production estimator would produce."""
    # Production estimator path: build_var_config_from_dataset on the production CSV.
    from lifecycle.var import build_var_config_from_dataset

    for lam in LAMBDAS:
        boot_Z = _per_lambda_Z(donor, lam)
        # Estimate final VAR on the bootstrap Z directly.
        boot_fvar = estimate_final_var(boot_Z.to_numpy(), lam=lam)

        # Compare against the production estimator on the same Z rows (sliced from the prod CSV).
        prod = _load_prod_csv(lam)
        assert boot_Z.index.equals(prod.index)
        prod_sliced = prod.loc[boot_Z.index, ["cape", "spr", "y_1", "xr", "xb"]]

        # Write to a temp CSV (production estimator expects a CSV path) and re-estimate.
        import tempfile
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as tf:
            prod_sliced.to_csv(tf.name)
            tmp_path = tf.name

        estimation = "restricted_eh" if lam == 0.0 else "restricted"
        cfg, _, _ = build_var_config_from_dataset(
            csv_path=tmp_path,
            columns=["cape", "spr", "y_1", "xr", "xb"],
            state_indices=(0, 1, 2),
            return_indices=(3, 4),
            y_1_index_in_state=2,
            spr_index_in_state=1,
            rtb_index_in_state=None,
            estimation=estimation,
        )

        prod_Phi = np.asarray(cfg["Phi"], dtype=float)
        prod_z_bar = np.asarray(cfg["z_bar"], dtype=float)
        prod_Omega = np.asarray(cfg["Omega"], dtype=float)

        assert np.allclose(boot_fvar["Phi"], prod_Phi, atol=ATOL), (
            f"lambda={lam}: Phi mismatch, max diff = {np.abs(boot_fvar['Phi'] - prod_Phi).max():.3e}"
        )
        assert np.allclose(boot_fvar["z_bar"], prod_z_bar, atol=ATOL), (
            f"lambda={lam}: z_bar mismatch, max diff = {np.abs(boot_fvar['z_bar'] - prod_z_bar).max():.3e}"
        )
        assert np.allclose(boot_fvar["Omega"], prod_Omega, atol=ATOL), (
            f"lambda={lam}: Omega mismatch, max diff = {np.abs(boot_fvar['Omega'] - prod_Omega).max():.3e}"
        )


def test_identity_run_iteration_no_failures(identity_results):
    """run_iteration() at identity+conditional should produce all-lambda success."""
    assert not identity_results.final_var_failed, identity_results.error
    for lam in LAMBDAS:
        assert identity_results.final_results[lam] is not None, f"lambda={lam} failed"


def test_identity_restricted_eh_zero_at_lambda0(identity_results):
    """At lambda=0 the EH restriction must hold exactly in identity output."""
    fr = identity_results.final_results[0.0]
    assert fr is not None
    assert abs(fr["Phi_xb_cape"]) < ATOL
    assert abs(fr["Phi_xb_spr"]) < ATOL
    assert abs(fr["Phi_xb_y1"]) < ATOL


def test_construction_var_stable_at_identity(identity_results):
    assert identity_results.construction_max_eig < 1.0


def test_return_construction_uses_attached_predecessor_at_block_start():
    """A row's bond return must use its donor predecessor, not its pseudo neighbor."""
    lam = 0.5
    y_1 = np.array([0.010, 0.020])
    y_10_eh = np.array([0.025, 0.040])
    tp_r = np.array([0.005, 0.008])
    y_1_lag = np.array([0.002, 0.003])
    y_10_eh_lag = np.array([0.018, 0.019])
    tp_r_lag = np.array([0.004, 0.004])

    Z, y_10_lam = _per_lambda_block(
        lam, y_1, y_10_eh, tp_r, y_1_lag, y_10_eh_lag, tp_r_lag,
        np.zeros(2), np.zeros(2), np.full(2, 20.0),
    )
    y_10_lam_lag = y_10_eh_lag + lam * tp_r_lag
    r_bond, _ = clm_return_from_yield_pairs_arr(y_10_lam, y_10_lam_lag)

    assert Z.shape[0] == 2
    assert np.allclose(Z[:, XB_INDEX_IN_FINAL], r_bond - y_1_lag, atol=ATOL)
