"""Compute conditional portfolio variance and Sharpe at age 45 under lambda=0 vs lambda=1."""
import numpy as np
import pandas as pd

# Load VAR datasets
df0 = pd.read_csv("data/real_eh_lambda_scaling/var_dataset_lambda_0p00.csv")
df1 = pd.read_csv("data/real_eh_lambda_scaling/var_dataset_lambda_1p00.csv")

print("=" * 70)
print("VAR DATASET COVARIANCE (xr=equity excess, xb=bond excess)")
print("=" * 70)

def excess_stats(df, label):
    x = df[["xr", "xb"]].values
    mu = x.mean(axis=0)
    Sigma = np.cov(x, rowvar=False, ddof=1)
    sd_r = np.sqrt(Sigma[0, 0])
    sd_b = np.sqrt(Sigma[1, 1])
    rho = Sigma[0, 1] / (sd_r * sd_b)
    print(f"\n[{label}] N={len(df)}")
    print(f"  mu_xr   = {mu[0]:.5f}    sd_xr = {sd_r:.5f}    Sharpe_xr = {mu[0]/sd_r:.4f}")
    print(f"  mu_xb   = {mu[1]:.5f}    sd_xb = {sd_b:.5f}    Sharpe_xb = {mu[1]/sd_b:.4f}")
    print(f"  Sigma_rr =")
    print(f"    [[{Sigma[0,0]:.6f}, {Sigma[0,1]:.6f}],")
    print(f"     [{Sigma[1,0]:.6f}, {Sigma[1,1]:.6f}]]")
    print(f"  corr(xr, xb) = {rho:.4f}")
    return mu, Sigma

mu0, Sig0 = excess_stats(df0, "lambda=0")
mu1, Sig1 = excess_stats(df1, "lambda=1")

print("\n" + "=" * 70)
print("HEADLINE PORTFOLIO WEIGHTS (age 45)")
print("=" * 70)

# Reported headline weights
# lambda=0:  alpha_s=1.03, alpha_b=0.09, alpha_bill=-0.12  (sum=1.00)
# lambda=1:  alpha_s=0.89, alpha_b=0.75, alpha_bill=-0.64
a0 = np.array([1.03, 0.09])   # (equity, bond) at lambda=0
a1 = np.array([0.89, 0.75])   # (equity, bond) at lambda=1

print(f"lambda=0:  alpha = (S={a0[0]:.2f}, B={a0[1]:.2f}, Bill={1-a0.sum():.2f})")
print(f"lambda=1:  alpha = (S={a1[0]:.2f}, B={a1[1]:.2f}, Bill={1-a1.sum():.2f})")

def decompose(a, Sigma, mu, label):
    eq_var  = a[0]**2 * Sigma[0, 0]
    bd_var  = a[1]**2 * Sigma[1, 1]
    cov_term = 2 * a[0] * a[1] * Sigma[0, 1]
    total = a @ Sigma @ a
    sd = np.sqrt(total)
    excess_mean = a @ mu
    sharpe = excess_mean / sd if sd > 0 else np.nan
    print(f"\n[{label}]  weights = ({a[0]:.3f}, {a[1]:.3f})")
    print(f"  Var contribution equity   = {eq_var:.6f}  ({100*eq_var/total:+.1f}%)")
    print(f"  Var contribution bond     = {bd_var:.6f}  ({100*bd_var/total:+.1f}%)")
    print(f"  Var contribution 2*cov    = {cov_term:.6f}  ({100*cov_term/total:+.1f}%)")
    print(f"  Var(r_p^excess)           = {total:.6f}")
    print(f"  sd(r_p^excess)            = {sd:.4f}   ({100*sd:.2f}%)")
    print(f"  E[r_p^excess]             = {excess_mean:.5f}   ({100*excess_mean:.2f}%)")
    print(f"  conditional Sharpe        = {sharpe:.4f}")
    return total, sd, sharpe

print("\n" + "=" * 70)
print("PORTFOLIO VARIANCE DECOMPOSITION (headline weights)")
print("=" * 70)

v0, sd0, sh0 = decompose(a0, Sig0, mu0, "lambda=0")
v1, sd1, sh1 = decompose(a1, Sig1, mu1, "lambda=1")

print("\n" + "=" * 70)
print("DELTA (lambda=1 - lambda=0)")
print("=" * 70)
print(f"  Var ratio    = {v1/v0:.3f}x")
print(f"  sd  ratio    = {sd1/sd0:.3f}x")
print(f"  Sharpe ratio = {sh1/sh0:.3f}x")

# ---------------- Also try realized policy from bundles ----------------
print("\n" + "=" * 70)
print("BUNDLE-EXTRACTED POLICY AT AGE 45 (ergodic-mean state)")
print("=" * 70)

for tag, lab, Sig, mu in [
    ("lifecycle_real_eh_lambda_0p0", "lambda=0", Sig0, mu0),
    ("lifecycle_real_eh_lambda_1p0", "lambda=1", Sig1, mu1),
]:
    try:
        npz = np.load(f"saved_runs/{tag}/policy_arrays.npz")
        keys = list(npz.keys())
        print(f"\n[{lab}]  policy keys: {keys}")
        # Shape is (78 ages, 20 z, 1728 state grid, 100 wealth)
        # Age 45 — index depends on start_age. Convention: age 22 -> index 0; age 45 -> 23
        S = npz["S_mat"]
        B = npz["B_mat"]
        print(f"  S_mat.shape={S.shape}  B_mat.shape={B.shape}")
        # Take age index 23 (45 - 22)
        age_idx = 45 - 22
        # Average over z, state, wealth (ergodic-ish — crude mean)
        s_mean = float(S[age_idx].mean())
        b_mean = float(B[age_idx].mean())
        # Median wealth slice — pick middle
        s_mid = float(S[age_idx, :, :, S.shape[-1]//2].mean())
        b_mid = float(B[age_idx, :, :, B.shape[-1]//2].mean())
        print(f"  age 45 mean(S)={s_mean:.4f}  mean(B)={b_mean:.4f}")
        print(f"  age 45 mid-wealth slice mean(S)={s_mid:.4f}  mean(B)={b_mid:.4f}")
        for label2, ss, bb in [("crude mean", s_mean, b_mean), ("mid wealth", s_mid, b_mid)]:
            a = np.array([ss, bb])
            v = a @ Sig @ a
            sd = np.sqrt(v) if v > 0 else 0.0
            em = a @ mu
            sh = em / sd if sd > 0 else float("nan")
            print(f"    [{label2}] alpha=({ss:.3f},{bb:.3f},bill={1-ss-bb:.3f}) "
                  f"Var={v:.5f} sd={sd:.4f} excess={em:.4f} Sharpe={sh:.4f}")
    except Exception as e:
        print(f"  [{lab}] could not load: {e}")
