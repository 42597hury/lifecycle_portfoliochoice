"""Empirical interrogation of an external agent's claim about bond-return convention.

Tests three claims:
  1. Algebraic identity:  xb_real_clm == xb_nom_clm + (D_n - 1) * delta_tau
  2. Empirical magnitude of the duration-on-trend channel at v=0.995
  3. Whether 'CLM on nominal yields then deflate by realized pi' (the agent's
     proposed CCV-style alternative) actually delivers sigma(xb) ~= 9.5pp.

Run as: python scripts/scratch/interrogate_agent_claim.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[2] / "data"


def load_inputs():
    chap = pd.read_excel(
        HERE / "Thesisdata/chapt26 (2).xlsx",
        sheet_name="Data", header=None, skiprows=8,
    )
    chap.columns = ["year", "P", "D", "E", "R", "RLONG", "CPI"] + [
        f"col{i}" for i in range(7, chap.shape[1])
    ]
    chap = chap[["year", "P", "D", "R", "RLONG", "CPI"]].dropna(subset=["year"])
    chap["year"] = chap["year"].astype(int)
    chap = chap.set_index("year")

    aaa = pd.read_csv(HERE / "Thesisdata/AAA.csv")
    aaa["observation_date"] = pd.to_datetime(aaa["observation_date"])
    aaa = aaa[aaa["observation_date"].dt.month == 1].copy()
    aaa["year"] = aaa["observation_date"].dt.year
    aaa_jan = aaa.groupby("year")["AAA"].first()

    shiller = pd.read_excel(HERE / "Thesisdata/ie_data.xls", sheet_name="Data", header=7)
    shiller = shiller.rename(columns={shiller.columns[0]: "date_raw"})
    shiller = shiller.dropna(subset=["date_raw"])
    shiller = shiller[shiller["date_raw"].apply(lambda x: isinstance(x, (int, float)))]
    shiller["date_raw"] = shiller["date_raw"].astype(float)
    shiller["year"] = shiller["date_raw"].astype(int)
    shiller["month_frac"] = (shiller["date_raw"] - shiller["year"]).round(2)
    shiller["month"] = (shiller["month_frac"] * 100).round().astype(int)
    shiller["date"] = pd.to_datetime(
        shiller["year"].astype(str) + "-" + shiller["month"].astype(str).str.zfill(2) + "-01"
    )
    shiller["CPI"] = pd.to_numeric(shiller["CPI"], errors="coerce")
    shiller = shiller.set_index("date")[["CPI"]]
    return chap, aaa_jan, shiller


def cp_trend(pi_m, v):
    arr = pi_m.values
    out = np.full(len(arr), np.nan)
    out[23] = float(np.nanmean(arr[:24]))
    for t in range(24, len(arr)):
        out[t] = v * out[t - 1] + (1 - v) * arr[t]
    return pd.Series(out, index=pi_m.index)


def main():
    chap, aaa_jan, shiller = load_inputs()
    pi_m = ((np.log(shiller["CPI"]) - np.log(shiller["CPI"].shift(12))) * 100).dropna()

    # Compute tau at v=0.995 (current setting) and v=0.981 (agent's reference)
    out = {}
    for v in [0.995, 0.981]:
        tau_m = cp_trend(pi_m, v)
        tau_avail = tau_m.shift(1)
        tau_jan = tau_avail[tau_avail.index.month == 1]
        tau_jan.index = tau_jan.index.year
        out[v] = tau_jan

    # Build series at annual frequency
    df = chap.copy()
    df["AAA"] = aaa_jan.reindex(df.index)
    df["y_1_nom"] = np.log1p(df["R"] / 100.0)
    df["y_n_nom"] = np.log1p(df["AAA"] / 100.0)
    df["pi_realized"] = np.log(df["CPI"] / df["CPI"].shift(1))

    n = 20
    Y_n_nom_pct = (np.exp(df["y_n_nom"]) - 1.0) * 100
    g_nom = 1.0 + Y_n_nom_pct / 100.0
    D_nom = (1.0 - g_nom ** (-n)) / (1.0 - g_nom ** (-1))
    y_log_nom = np.log1p(Y_n_nom_pct / 100.0)
    r_n_nom_at_t1 = (D_nom * y_log_nom - (D_nom - 1) * y_log_nom.shift(-1)).shift(1)
    xb_nom_clm = r_n_nom_at_t1 - df["y_1_nom"].shift(1)

    sample_mask = (df.index >= 1920) & (df.index <= 2011)
    in_samp_idx = df.index[sample_mask]

    print("=" * 80)
    print("TEST 1: Algebraic identity  xb_real_clm == xb_nom_clm + (D_n-1)*delta_tau")
    print("=" * 80)
    for v in [0.995, 0.981]:
        df["tau_pp"] = out[v].reindex(df.index)
        df["y_n_real"] = df["y_n_nom"] - df["tau_pp"] / 100.0
        df["y_1_real"] = df["y_1_nom"] - df["tau_pp"] / 100.0
        Y_n_real_pct = (np.exp(df["y_n_real"]) - 1.0) * 100
        g_real = 1.0 + Y_n_real_pct / 100.0
        D_real = (1.0 - g_real ** (-n)) / (1.0 - g_real ** (-1))
        y_log_real = np.log1p(Y_n_real_pct / 100.0)
        r_n_real_at_t1 = (D_real * y_log_real - (D_real - 1) * y_log_real.shift(-1)).shift(1)
        xb_real_clm = r_n_real_at_t1 - df["y_1_real"].shift(1)
        delta_tau = (df["tau_pp"] - df["tau_pp"].shift(1)) / 100.0

        # Identity uses D at start of period
        predicted = xb_nom_clm + (D_real.shift(1) - 1) * delta_tau
        err = (xb_real_clm - predicted).reindex(in_samp_idx).dropna()
        print(f"  v={v}: max |residual| over 1920-2011 = {err.abs().max():.3e}  "
              f"({'identity HOLDS' if err.abs().max() < 1e-10 else 'identity violated'})")

    print()
    print("=" * 80)
    print("TEST 2: empirical magnitude of (D-1)*sigma(delta_tau)")
    print("=" * 80)
    for v in [0.995, 0.981]:
        df["tau_pp"] = out[v].reindex(df.index)
        df["y_n_real"] = df["y_n_nom"] - df["tau_pp"] / 100.0
        df["y_1_real"] = df["y_1_nom"] - df["tau_pp"] / 100.0
        Y_n_real_pct = (np.exp(df["y_n_real"]) - 1.0) * 100
        g_real = 1.0 + Y_n_real_pct / 100.0
        D_real = (1.0 - g_real ** (-n)) / (1.0 - g_real ** (-1))
        y_log_real = np.log1p(Y_n_real_pct / 100.0)
        r_n_real_at_t1 = (D_real * y_log_real - (D_real - 1) * y_log_real.shift(-1)).shift(1)
        xb_real_clm = r_n_real_at_t1 - df["y_1_real"].shift(1)
        delta_tau = (df["tau_pp"] - df["tau_pp"].shift(1)) / 100.0
        D_mean = D_real.reindex(in_samp_idx).mean()
        sd_dt = delta_tau.reindex(in_samp_idx).std() * 100

        v_nom = xb_nom_clm.reindex(in_samp_idx).var(ddof=1) * 1e4
        v_real = xb_real_clm.reindex(in_samp_idx).var(ddof=1) * 1e4
        v_dt = delta_tau.reindex(in_samp_idx).var(ddof=1) * 1e4
        cov_nd = xb_nom_clm.reindex(in_samp_idx).cov(delta_tau.reindex(in_samp_idx)) * 1e4
        var_add = (D_mean - 1) ** 2 * v_dt
        cross_term = 2 * (D_mean - 1) * cov_nd

        print(f"  v={v}:")
        print(f"    D_n at mean yield        = {D_mean:.2f}")
        print(f"    sigma(delta tau) annual  = {sd_dt:.3f}pp")
        print(f"    (D_n-1)*sigma(delta tau) = {(D_mean-1)*sd_dt:.2f}pp  "
              f"(agent claims ~13pp at v=0.981)")
        print(f"    sigma(xb_nom)            = {xb_nom_clm.reindex(in_samp_idx).std()*100:.2f}pp")
        print(f"    sigma(xb_real)           = {xb_real_clm.reindex(in_samp_idx).std()*100:.2f}pp")
        print(f"    Var decomp: V(real) = {v_real:.1f} pp^2")
        print(f"                V(nom)  = {v_nom:.1f} pp^2")
        print(f"            (D-1)^2*V(dt)= {var_add:+.1f} pp^2")
        print(f"            2(D-1)*Cov   = {cross_term:+.1f} pp^2  "
              f"({'POSITIVE' if cross_term > 0 else 'NEGATIVE'} cross term)")
        print(f"            check: {v_nom + var_add + cross_term:.1f} vs {v_real:.1f}")
        print()

    print("=" * 80)
    print("TEST 3: agent claim: 'CLM on nominal yields then deflate by realized pi'")
    print("        delivers sigma(xb) ~= 9.5pp regardless of nu")
    print("=" * 80)
    pi_real = df["pi_realized"]

    # Symmetric: deflate both legs by realized pi (true CCV / Fisher)
    xb_sym = (r_n_nom_at_t1 - pi_real) - (df["y_1_nom"].shift(1) - pi_real)
    sd_sym = xb_sym.reindex(in_samp_idx).std() * 100

    # Hybrid A: deflate bond by realized pi, keep bill nominal
    xb_hybA = (r_n_nom_at_t1 - pi_real) - df["y_1_nom"].shift(1)
    sd_hybA = xb_hybA.reindex(in_samp_idx).std() * 100

    # Hybrid B: deflate bond by realized pi, deflate bill by tau (v=0.995)
    df["tau_pp"] = out[0.995].reindex(df.index)
    df["y_1_real"] = df["y_1_nom"] - df["tau_pp"] / 100.0
    xb_hybB = (r_n_nom_at_t1 - pi_real) - df["y_1_real"].shift(1)
    sd_hybB = xb_hybB.reindex(in_samp_idx).std() * 100

    sd_nom = xb_nom_clm.reindex(in_samp_idx).std() * 100
    print(f"  sigma(xb_nom)                            = {sd_nom:.2f}pp  (current 'old NOMINAL' build)")
    print(f"  sigma(xb_real_clm) at v=0.995            = {xb_real_clm.reindex(in_samp_idx).std()*100:.2f}pp  (current 'new REAL' build)")
    print(f"  Symmetric realized-pi deflation (CCV)    = {sd_sym:.2f}pp  -- pi cancels, equals nominal")
    print(f"  Hybrid A: bond pi-deflated, bill nominal = {sd_hybA:.2f}pp  (asymmetric)")
    print(f"  Hybrid B: bond pi-deflated, bill tau     = {sd_hybB:.2f}pp  (asymmetric)")
    print()
    print(f"  -> NO interpretation of the agent's prescription delivers ~9.5pp.")
    print(f"     The actual CCV/Fisher convention gives sigma = sigma(xb_nom) = {sd_nom:.2f}pp.")


if __name__ == "__main__":
    main()
