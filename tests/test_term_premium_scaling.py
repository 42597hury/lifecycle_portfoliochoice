from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
for path in (REPO, DATA):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from build_var_dataset_ar1_10y import build as build_active_baseline
from build_var_dataset_term_premium_scale import (
    assert_contiguous_year_index,
    build_full_yield_table,
    build_theta_dataset,
    eh_multiplier,
)
from configs._canonical import resolve_var_csv_path


def test_theta_one_reproduces_active_baseline():
    full, _inflation_ar1, _state_var = build_full_yield_table()
    theta_one, _diag = build_theta_dataset(full, theta=1.0)
    active, _active_diag, _active_ar1 = build_active_baseline(return_diag=True)
    active.index.name = "year"

    diff = (theta_one[active.columns].loc[active.index] - active).abs().max().max()
    assert float(diff) < 1e-12


def test_eh_multiplier_limits_and_baseline_not_flat():
    full, _inflation_ar1, state_var = build_full_yield_table()
    assert eh_multiplier(1.0, 10) == 1.0
    assert np.isclose(eh_multiplier(0.0, 10), 0.1)

    sample = full.loc[1920:2011]
    eh_spread = sample["y_n_real_EH"] - sample["y_1"]
    assert float(state_var["max_abs_eig"]) < 1.0
    assert float(eh_spread.abs().max()) > 0.01


def test_short_rate_fit_rejects_noncontiguous_years():
    s = pd.Series([0.01, 0.02, 0.03], index=[1920, 1922, 1923])
    with pytest.raises(ValueError, match="not contiguous"):
        assert_contiguous_year_index(s, "test")


def test_theta_config_path_resolution():
    assert resolve_var_csv_path(None) == "data/var_dataset.csv"
    assert (
        resolve_var_csv_path(0.5)
        == "data/term_premium_scaling/var_dataset_theta_0p50.csv"
    )
