"""
Stress test: WHY does the Fisher-decomposition real bond have lower R^2(xb)
than the nominal bond?

Hypothesis: a mechanical bond return -duration*Delta_y argument predicts
that real-yield bond returns should have similar R^2(xb) to nominal-yield
bond returns, because:
  - E_t[pi_bar_n] under AR(1)(b=0.33) is essentially constant for n=20
  - Therefore y_n_real ~~ y_n_nom - constant in time
  - Therefore the dynamics (persistence, spread predictability) should be
    nearly identical
  - Therefore R^2(xb_real) should be close to R^2(xb_nom)

The reported numbers (R^2 0.41 -> 0.17) contradict this. This script
checks every step:

  1. y_n_real vs y_n_nom: how different are they really?
  2. Phi[y_n_real, y_n_real] vs Phi[y_n_nom, y_n_nom]: is persistence preserved?
  3. spr_real vs spr_nom: same?
  4. xb_real vs xb_nom: how correlated are they?
  5. Phi[xb, spr] in each: is the spread coefficient preserved?
  6. The CLM formula: is the duration applied correctly when yields are
     low (real) vs high (nominal)?
  7. A controlled experiment: rebuild xb using nominal yields and the
     y_1_real bill leg, then compare to the full real construction.
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

DATA = REPO / "data"


def restricted_var(df, columns, state_cols, ret_cols):
    Z = df[columns].to_numpy(dtype=float)
    z_bar = Z.mean(0)
    Zd = Z - z_bar
    Y = Zd[1:]
    state_idx = [columns.index(c) for c in state_cols]
    ret_idx = [columns.index(c) for c in ret_cols]
    X = Zd[:-1, state_idx]
    coeffs, *_ = np.linalg.lstsq(X, Y, rcond=None)
    Y_hat = X @ coeffs
    resid = Y - Y_hat
    n = len(columns)
    Phi = np.zeros((n, n))
    for k, j in enumerate(state_idx):
        Phi[:, j] = coeffs[k]
    Omega = (resid.T @ resid) / (Y.shape[0] - X.shape[1])
    sst = (Y ** 2).sum(0)
    sse = (resid ** 2).sum(0)
    R2 = 1.0 - sse / np.maximum(sst, 1e-14)
    return Phi, Omega, R2, z_bar


def main():
    df_nom = pd.read_csv(DATA / "var_dataset.csv").set_index("year")
    df_real = pd.read_csv(DATA / "var_dataset_real.csv").set_index("year")

    # The real CSV has dropped rtb so the columns are different. We need to
    # also reload the diagnostic columns from the build script
    print("=" * 78)
    print("STRESS TEST 1 — y_n_real vs y_n_nom magnitudes and dynamics")
    print("=" * 78)

    # Reload the diagnostic columns by re-running the build with diag returned
    sys.path.insert(0, str(DATA))
    from build_var_dataset_real import build
    out_ar1, diag_ar1 = build(method="fisher_ar1", lambda_bp=0.0, verbose=False)

    y_n_nom = diag_ar1["y_n_nom"]
    y_n_real = diag_ar1["y_n_real"]
    y_1_nom = diag_ar1["y_1_nom"]
    y_1_real = out_ar1["y_1"]
    pi = diag_ar1["pi"]
    E_pi_n = diag_ar1["E_pi_n"]
    E_pi_1 = diag_ar1["E_pi_1"]
    spr_nom = y_n_nom - y_1_nom
    spr_real = y_n_real - y_1_real

    diff_yn = (y_n_real - y_n_nom).dropna()
    print(f"y_n_real - y_n_nom = -E[pi_bar_n] (should be nearly constant ~ -mu_pi):")
    print(f"  mean: {diff_yn.mean()*100:+.3f}pp,  std: {diff_yn.std()*100:.4f}pp,  range: [{diff_yn.min()*100:+.3f}, {diff_yn.max()*100:+.3f}]pp")
    print(f"  -> if std is tiny, y_n_real and y_n_nom move together")
    print()

    diff_y1 = (y_1_real - y_1_nom).dropna()
    print(f"y_1_real - y_1_nom = -E[pi_1] (should be more variable, ~ -mu_pi - b*pi_dev):")
    print(f"  mean: {diff_y1.mean()*100:+.3f}pp,  std: {diff_y1.std()*100:.4f}pp,  range: [{diff_y1.min()*100:+.3f}, {diff_y1.max()*100:+.3f}]pp")
    print()

    # Persistence comparisons (univariate AR(1))
    def ar1(s):
        s = s.dropna()
        x = s.values[:-1]; y = s.values[1:]
        b = np.cov(y, x)[0,1] / np.var(x)
        return float(b)
    print(f"Univariate persistence (AR(1) coefficient):")
    print(f"  Phi[y_1_nom, y_1_nom]    = {ar1(y_1_nom):.4f}")
    print(f"  Phi[y_1_real, y_1_real]  = {ar1(y_1_real):.4f}")
    print(f"  Phi[y_n_nom, y_n_nom]    = {ar1(y_n_nom):.4f}")
    print(f"  Phi[y_n_real, y_n_real]  = {ar1(y_n_real):.4f}")
    print(f"  Phi[spr_nom, spr_nom]    = {ar1(spr_nom):.4f}")
    print(f"  Phi[spr_real, spr_real]  = {ar1(spr_real):.4f}")
    print(f"  -> if the real and nominal versions are similar, dynamics are preserved")
    print()

    print("=" * 78)
    print("STRESS TEST 2 — bond return mechanics: xb_real vs xb_nom")
    print("=" * 78)

    xb_nom = df_nom["xb"]
    xb_real_built = out_ar1["xb"]

    # Align indices
    common = xb_nom.index.intersection(xb_real_built.index)
    xn = xb_nom.loc[common]
    xr = xb_real_built.loc[common]

    print(f"xb_nom  : mean={xn.mean()*100:+.3f}%, std={xn.std()*100:.3f}pp")
    print(f"xb_real : mean={xr.mean()*100:+.3f}%, std={xr.std()*100:.3f}pp")
    print(f"corr(xb_nom, xb_real) = {np.corrcoef(xn, xr)[0,1]:+.4f}")
    print(f"  -> if << 1, the real bond is a DIFFERENT asset; if ~ 1, ~ same asset deflated")
    print()

    # Compute the duration in nominal vs real
    Y_n_nom_pct = (np.exp(y_n_nom) - 1) * 100
    Y_n_real_pct = (np.exp(y_n_real) - 1) * 100
    g_nom = 1 + Y_n_nom_pct/100
    g_real = 1 + Y_n_real_pct/100
    n = 20
    D_nom = (1 - g_nom**(-n)) / (1 - g_nom**(-1))
    D_real = (1 - g_real**(-n)) / (1 - g_real**(-1))
    print(f"Duration D_nom (computed from nominal y_n) :  mean={D_nom.mean():.3f},  range [{D_nom.min():.2f}, {D_nom.max():.2f}]")
    print(f"Duration D_real (computed from real y_n)   :  mean={D_real.mean():.3f},  range [{D_real.min():.2f}, {D_real.max():.2f}]")
    print(f"  -> real-yield duration is HIGHER (lower yield => higher Macaulay D); this amplifies xb_real variation")
    print()

    print("=" * 78)
    print("STRESS TEST 3 — controlled experiment: which step destroys R^2?")
    print("=" * 78)

    # Recompute xb under different "real" choices, holding everything else equal:
    #   (a) nominal y_n, nominal y_1                               = xb_nom (baseline)
    #   (b) nominal y_n, real y_1 (Fisher-deflate the bill leg only)
    #   (c) real y_n (constant-shifted nominal), real y_1 -- with D_nom
    #   (d) real y_n, real y_1, real-yield duration D_real -- our current implementation

    # Pre-compute forward-looking yields and excess returns.
    common_y = y_n_nom.index.intersection(y_n_real.index).intersection(pi.index)
    y_n_nom_t = y_n_nom.loc[common_y]
    y_n_nom_t1 = y_n_nom.shift(-1).loc[common_y]
    y_n_real_t = y_n_real.loc[common_y]
    y_n_real_t1 = y_n_real.shift(-1).loc[common_y]
    y_1_nom_t = y_1_nom.loc[common_y]
    y_1_real_t = y_1_real.loc[common_y]

    D_nom_t = D_nom.loc[common_y]
    D_real_t = D_real.loc[common_y]

    # (a) nominal baseline
    r_n_nom_t1 = D_nom_t * y_n_nom_t - (D_nom_t - 1) * y_n_nom_t1
    xb_a = (r_n_nom_t1 - y_1_nom_t).shift(1).dropna()

    # (b) nominal yield, real bill
    xb_b = (r_n_nom_t1 - y_1_real_t).shift(1).dropna()

    # (c) real yield with NOMINAL duration (only the yield level subtracts E_pi_n)
    r_n_c = D_nom_t * y_n_real_t - (D_nom_t - 1) * y_n_real_t1
    xb_c = (r_n_c - y_1_real_t).shift(1).dropna()

    # (d) full real construction
    r_n_d = D_real_t * y_n_real_t - (D_real_t - 1) * y_n_real_t1
    xb_d = (r_n_d - y_1_real_t).shift(1).dropna()

    # Build a small dataset with each xb variant; estimate R^2 on the same state
    state_cols = ["dp", "spr", "y_1"]
    ret_cols = ["xr", "xb"]
    base_cols = ["y_1", "spr", "dp", "xr"]   # everything except xb
    df_real_idx = out_ar1.index.intersection(xb_a.index)

    print(f"{'lbl':<5} {'desc':<55s} {'corr_xb_nom':>13} {'std(xb)':>9} {'R^2(xb)':>9} {'Phi[xb,spr]':>13}")
    print('-' * 110)
    variants = [
        ("(a)", "nominal y_n, nominal y_1 (=baseline)", xb_nom),
        ("(b)", "nominal y_n, REAL y_1 (deflate bill only)", xb_b),
        ("(c)", "REAL y_n with NOMINAL duration", xb_c),
        ("(d)", "REAL y_n with REAL duration (current Fisher-AR1)", xb_d),
    ]
    for label, desc, xb_series in variants:
        common_idx = df_real_idx.intersection(xb_series.index)
        if len(common_idx) < 10:
            print(f"  {label} {desc:<55s}  insufficient data")
            continue
        df_test = out_ar1.loc[common_idx, base_cols].copy()
        df_test["xb"] = xb_series.loc[common_idx]
        try:
            Phi, Omega, R2, z_bar = restricted_var(df_test, base_cols + ["xb"],
                                                    state_cols=state_cols,
                                                    ret_cols=ret_cols)
            xb_idx = (base_cols + ["xb"]).index("xb")
            spr_idx = (base_cols + ["xb"]).index("spr")
            corr_to_nom = np.corrcoef(xb_series.loc[common_idx], xb_nom.loc[common_idx])[0,1]
            std_xb = xb_series.loc[common_idx].std()
            r2_xb = R2[xb_idx]
            phi_xb_spr = Phi[xb_idx, spr_idx]
            print(f"  {label:<3} {desc:<55s}  {corr_to_nom:+9.4f}  {std_xb*100:6.3f}pp  {r2_xb:7.4f}  {phi_xb_spr:+10.3f}")
        except Exception as exc:
            print(f"  {label} ERROR: {exc}")

    # Print the description column properly
    print()
    print("Variant descriptions (re-printed):")
    print("  (a) baseline: nominal y_n in CLM, nominal y_1 as bill leg")
    print("  (b) nominal y_n in CLM, real y_1 as bill leg (single deflate)")
    print("  (c) real y_n in CLM but using NOMINAL duration (= constant-shifted")
    print("       nominal yield, no duration recalc)")
    print("  (d) full real construction: real y_n in CLM with real duration")
    print()
    print("READING:")
    print("  If (a) -> (b) loses R^2, the bill-leg deflation matters.")
    print("  If (b) -> (c) loses R^2, the long-yield deflation matters.")
    print("  If (c) -> (d) loses R^2, the duration recalculation matters.")
    print("  If (a) ~ (b) ~ (c) but (d) drops, the issue is the duration formula's")
    print("  sensitivity to the level of yield (real yields are lower => higher D =>")
    print("  bigger amplification of yield-change variance, but if the yield-change")
    print("  variance is the same, this should NOT change R^2.")


if __name__ == "__main__":
    main()
