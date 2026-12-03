"""
Build the active AR(1)-matched 10-year real-yield VAR dataset.

Baseline as of 2026-05-09:

  Short leg:  Shiller R, deflated by a static AR(1) one-year inflation forecast.
  Long leg:   Shiller RLONG, deflated by the same AR(1)'s average 10-year
              inflation forecast.
  Bond:       10-year constant-duration real return from the deflated RLONG.

Timing:

  - Fit the AR(1) on Shiller December-over-December log CPI inflation.
  - January year t yields use information through December t-1.
  - Row t returns are realized over [t-1, t].
  - xb_t subtracts y_1,{t-1}, so the real bill anchor is lagged correctly.

The AR(1) parameters are static full-sample estimates. This is a modelling
choice, not a recursive out-of-sample forecast exercise.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
THESIS = HERE / "Thesisdata"
CHAP26_XLSX = THESIS / "chapt26 (2).xlsx"
IE_DATA_XLS = THESIS / "ie_data.xls"

OUT_VARIANT_CSV = HERE / "var_dataset_ar1_10y.csv"
OUT_BASELINE_CSV = HERE / "var_dataset.csv"

SAMPLE_START = 1920
SAMPLE_END = 2011
N_BOND = 10


# ============================================================================
# Loaders
# ============================================================================

def load_chap26() -> pd.DataFrame:
    raw = pd.read_excel(CHAP26_XLSX, sheet_name="Data", header=None, skiprows=8)
    raw.columns = ["year", "P", "D", "E", "R", "RLONG", "CPI"] + [
        f"col{i}" for i in range(7, raw.shape[1])
    ]
    df = raw[["year", "P", "D", "R", "RLONG", "CPI"]].dropna(subset=["year"])
    df["year"] = df["year"].astype(int)
    for col in ["P", "D", "R", "RLONG", "CPI"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.set_index("year")


def load_shiller_monthly() -> pd.DataFrame:
    shiller = pd.read_excel(IE_DATA_XLS, sheet_name="Data", header=7)
    shiller = shiller.rename(columns={shiller.columns[0]: "date_raw"})
    shiller = shiller.dropna(subset=["date_raw"])
    shiller = shiller[shiller["date_raw"].apply(lambda x: isinstance(x, (int, float)))]
    shiller["date_raw"] = shiller["date_raw"].astype(float)
    shiller["year"] = shiller["date_raw"].astype(int)
    shiller["month"] = ((shiller["date_raw"] - shiller["year"]) * 100).round().astype(int)
    shiller = shiller[(shiller["month"] >= 1) & (shiller["month"] <= 12)].copy()
    shiller["date"] = pd.to_datetime(
        {"year": shiller["year"], "month": shiller["month"], "day": 1}
    )
    for col in ["CPI", "CAPE"]:
        shiller[col] = pd.to_numeric(shiller[col], errors="coerce")
    return shiller.set_index("date").sort_index()


def load_cape_january(shiller_monthly: pd.DataFrame) -> pd.Series:
    cape = shiller_monthly.loc[shiller_monthly.index.month == 1, "CAPE"].copy()
    cape.index = cape.index.year
    return cape.rename("CAPE")


# ============================================================================
# Inflation expectations
# ============================================================================

def december_log_inflation(shiller_monthly: pd.DataFrame) -> pd.Series:
    cpi_dec = shiller_monthly.loc[shiller_monthly.index.month == 12, "CPI"].copy()
    cpi_dec.index = cpi_dec.index.year
    return np.log(cpi_dec / cpi_dec.shift(1)).dropna().rename("pi_dec")


def fit_ar1(pi: pd.Series) -> dict[str, float]:
    pi = pi.dropna().astype(float)
    x = pi.iloc[:-1].to_numpy()
    y = pi.iloc[1:].to_numpy()
    phi = float(np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1))
    intercept = float(y.mean() - phi * x.mean())
    mu = intercept / (1.0 - phi)
    fitted = intercept + phi * x
    resid = pd.Series(np.nan, index=pi.index, name="ar1_resid")
    resid.iloc[1:] = y - fitted
    return {
        "intercept": intercept,
        "phi": phi,
        "mu": mu,
        "nobs": len(pi),
        "resid": resid,
    }


def expected_average_inflation(pi_state: pd.Series, ar1: dict[str, float], n: int) -> pd.Series:
    """Average expected inflation over the next n years under AR(1).

    If pi_{t+h} - mu = phi^h (pi_t - mu), then the expected average over
    h=1..n is mu + [phi(1-phi^n)/(1-phi)/n] * (pi_t - mu).
    """
    phi = float(ar1["phi"])
    mu = float(ar1["mu"])
    if abs(1.0 - phi) < 1e-12:
        multiplier = 1.0
    else:
        multiplier = phi * (1.0 - phi**n) / (1.0 - phi) / n
    return (mu + multiplier * (pi_state - mu)).rename(f"E_pi_{n}")


def january_information_series(pi_dec: pd.Series, years: pd.Index) -> pd.Series:
    """Inflation state known for January year t: December t-1 inflation."""
    return pd.Series(
        {int(year): pi_dec.get(int(year) - 1, np.nan) for year in years},
        dtype=float,
        name="pi_info_dec_lag",
    )


# ============================================================================
# Return construction
# ============================================================================

def clm_bond_return_real(y_n_real_pct: pd.Series, n: int = N_BOND) -> tuple[pd.Series, pd.Series]:
    g = 1.0 + y_n_real_pct / 100.0
    duration = (1.0 - g**(-n)) / (1.0 - g**(-1))
    y_n_log = np.log1p(y_n_real_pct / 100.0)
    r_n_next = duration * y_n_log - (duration - 1.0) * y_n_log.shift(-1)
    return r_n_next.shift(1).rename("r_n_real"), duration.rename("duration")


def build_full_table() -> tuple[pd.DataFrame, dict[str, float]]:
    """Build the full annual table before slicing to the active VAR sample.

    The active VAR sample is 1920-2011, but row-1920 bond returns require the
    1919 long yield. Robustness builders should use this function rather than
    reimplementing the timing and return construction.
    """
    chap = load_chap26()
    shiller = load_shiller_monthly()
    cape_jan = load_cape_january(shiller)
    pi_dec = december_log_inflation(shiller)
    ar1 = fit_ar1(pi_dec)

    df = chap.copy()
    df["CAPE"] = cape_jan.reindex(df.index)
    df["pi_info"] = january_information_series(pi_dec, df.index).reindex(df.index)
    df["E_pi_1"] = expected_average_inflation(df["pi_info"], ar1, 1)
    df["E_pi_n"] = expected_average_inflation(df["pi_info"], ar1, N_BOND)

    df["y_1_nom"] = np.log1p(df["R"] / 100.0)
    df["y_n_nom"] = np.log1p(df["RLONG"] / 100.0)
    df["y_1"] = df["y_1_nom"] - df["E_pi_1"]
    df["y_n_real"] = df["y_n_nom"] - df["E_pi_n"]

    df["cape"] = -np.log(df["CAPE"])
    df["spr"] = df["y_n_real"] - df["y_1"]

    # Stock return runs Jan t-1 → Jan t; matching inflation is Dec t-2 → Dec t-1 = pi_dec(t-1) = pi_info[t].
    stock_gross = (df["P"] + df["D"]) / df["P"].shift(1)
    df["xr"] = np.log(stock_gross) - df["pi_info"] - df["y_1"].shift(1)

    y_n_real_pct = (np.exp(df["y_n_real"]) - 1.0) * 100.0
    df["r_n_real"], df["duration"] = clm_bond_return_real(y_n_real_pct, n=N_BOND)
    df["xb"] = df["r_n_real"] - df["y_1"].shift(1)

    return df, ar1


def build(return_diag: bool = False, return_full: bool = False):
    df, ar1 = build_full_table()

    out_cols = ["cape", "spr", "y_1", "xr", "xb"]
    out = df.loc[SAMPLE_START:SAMPLE_END, out_cols].dropna()
    diag_cols = [
        "pi_info", "E_pi_1", "E_pi_n", "R", "RLONG", "y_1_nom", "y_n_nom",
        "y_1", "y_n_real", "r_n_real", "duration",
    ]
    diag = df.loc[out.index, diag_cols].copy()
    diag["ar1_intercept"] = float(ar1["intercept"])
    diag["ar1_phi"] = float(ar1["phi"])
    diag["ar1_mu"] = float(ar1["mu"])
    diag.attrs["ar1"] = ar1
    if return_full:
        return (out, diag, ar1, df.copy()) if return_diag else (out, diag, df.copy())
    return (out, diag, ar1) if return_diag else (out, diag)


def sharpe_jensen(series: pd.Series) -> tuple[float, float, float]:
    s = series.dropna().astype(float)
    mean = float(s.mean())
    std = float(s.std(ddof=1))
    mean_jensen = mean + 0.5 * std * std
    return mean_jensen, std, mean_jensen / std if std > 0 else float("nan")


def verify(out: pd.DataFrame, diag: pd.DataFrame) -> list[tuple[str, bool, str]]:
    results = []

    def add(name: str, ok: bool, msg: str) -> None:
        results.append((name, ok, msg))

    add("T", len(out) == 92, f"T={len(out)} expected 92 for 1920-2011")
    add("columns", list(out.columns) == ["cape", "spr", "y_1", "xr", "xb"], str(list(out.columns)))
    add("no_nan", not out.isna().any().any(), "output has no NaN")

    y1_identity = out["y_1"] - (diag["y_1_nom"] - diag["E_pi_1"])
    spr_identity = out["spr"] - (diag["y_n_real"] - out["y_1"])
    add("y1_identity", float(y1_identity.abs().max()) < 1e-14,
        f"max abs={float(y1_identity.abs().max()):.3e}")
    add("spr_identity", float(spr_identity.abs().max()) < 1e-14,
        f"max abs={float(spr_identity.abs().max()):.3e}")

    # Timing sentinels: January 1920 uses December 1919 inflation information.
    shiller = load_shiller_monthly()
    pi_dec = december_log_inflation(shiller)
    pi_1920 = float(diag.loc[1920, "pi_info"])
    add("jan_1920_uses_dec_1919", abs(pi_1920 - float(pi_dec.loc[1919])) < 1e-14,
        f"pi_info[1920]={pi_1920:.8f}, pi_dec[1919]={float(pi_dec.loc[1919]):.8f}")

    # Row t excess returns subtract the lagged ex ante real bill y_1_{t-1}.
    xb_identity = out["xb"].iloc[1:] - (diag["r_n_real"].iloc[1:] - out["y_1"].shift(1).iloc[1:])
    add("xb_lagged_bill", float(xb_identity.abs().max()) < 1e-14,
        f"max abs={float(xb_identity.abs().max()):.3e}")

    return results


def main() -> None:
    print("=" * 78)
    print("AR(1)-MATCHED 10-YEAR REAL-YIELD BUILD  (active baseline)")
    print("=" * 78)
    out, diag, ar1 = build(return_diag=True)

    out.index.name = "year"
    out.to_csv(OUT_VARIANT_CSV)
    out.to_csv(OUT_BASELINE_CSV)

    print()
    print("Inflation model:")
    print(
        f"  pi[t+1] = {ar1['intercept'] * 100:+.3f}pp "
        f"+ {ar1['phi']:+.4f} * pi[t]"
    )
    print(f"  long-run mean = {ar1['mu'] * 100:+.3f}pp, nobs = {ar1['nobs']}")
    print("  January t uses December t-1 inflation as pi[t].")
    print()

    print(f"Output sample: {int(out.index.min())}-{int(out.index.max())}, T={len(out)}")
    print("Sample stats:")
    for col in out.columns:
        s = out[col]
        scale = 1.0 if col == "cape" else 100.0
        suffix = "" if col == "cape" else "pp"
        print(f"  {col:5s}: mean={s.mean() * scale:+8.3f}{suffix}, sd={s.std(ddof=1) * scale:7.3f}{suffix}")
    print()

    print("Inflation/yield diagnostics:")
    for col in ["E_pi_1", "E_pi_n", "y_n_real", "duration"]:
        s = diag[col].dropna()
        scale = 1.0 if col == "duration" else 100.0
        suffix = "yr" if col == "duration" else "pp"
        print(f"  {col:10s}: mean={s.mean() * scale:+8.3f}{suffix}, sd={s.std(ddof=1) * scale:7.3f}{suffix}")
    print()

    print("Excess-return Sharpe, Jensen-adjusted for log returns:")
    for col in ["xr", "xb"]:
        mean_j, sd, sh = sharpe_jensen(out[col])
        print(f"  {col:3s}: E+J={mean_j * 100:+7.3f}pp, sd={sd * 100:7.3f}pp, Sharpe={sh:+.3f}")
    print()

    print("Timing/identity audit:")
    failures = 0
    for name, ok, msg in verify(out, diag):
        print(f"  {name:24s} {'PASS' if ok else 'FAIL'}  {msg}")
        failures += 0 if ok else 1
    if failures:
        raise SystemExit(f"{failures} verification checks failed; dataset not valid")

    print()
    print("Wrote:")
    print(f"  {OUT_VARIANT_CSV}")
    print(f"  {OUT_BASELINE_CSV}  (active baseline)")


if __name__ == "__main__":
    main()
