"""Independent theory-vs-numerics check on retirement wealth dynamics.

Loads the gamma=3, lambda=0 bundle, computes analytical Merton predictions
for the retirement-only stripped problem, then compares against a numerical
simulation.
"""
from __future__ import annotations

import os
# Disable JAX compilation cache to avoid MemoryError from huge HLO bytecode dump.
os.environ["JAX_COMPILATION_CACHE_DIR"] = ""
os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "1e9"
os.environ["JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES"] = "1000000000000"

import json
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# 1. Load bundle and rebuild model + pc
# ---------------------------------------------------------------------------
bundle = Path(
    "c:/Users/carlh/Projekt/thesisscripts_JAX/saved_runs/thesis_bundles/"
    "lifecycle/full/gamma3_lambda0p0"
)
metadata = json.loads((bundle / "metadata.json").read_text())

from verify.analyze_lifecycle_bundle import _rebuild_model_and_pc

model, pc, disc, sc, delta_bequest = _rebuild_model_and_pc(bundle, metadata)
print(f"Bundle: {bundle.name}")
print(f"  state_names: {model.state_names}")
print(f"  ret_names:   {model.ret_names}")
print(f"  gamma:       {model.gamma}")
print(f"  beta:        {model.beta}")
print(f"  b_bar:       {model.b_bar}")
print(f"  delta_bequest (sc.delta_bequest, then DELTA_BEQUEST fallback): {delta_bequest}")
print(f"  retire_age:  {model.retire_age}, start_age {model.start_age}, terminal {model.terminal_age}")

# ---------------------------------------------------------------------------
# 2. Return moments at the mean state
# ---------------------------------------------------------------------------
# Mean state: stationary mean of state VAR.
I = np.eye(model.n_state)
mu_s = np.linalg.solve(I - model.Phi_11, model.Phi_0_state)  # (n_state,)
print(f"\nStationary state mean mu_s = {mu_s}")

# Conditional return mean given state = mu_s:
# E[r_{t+1} | s_t] = Phi_0_ret + Phi_21 @ s_t
mu_r_at_mean = model.Phi_0_ret + model.Phi_21 @ mu_s
print(f"E[r | s=mu_s]   = {mu_r_at_mean}  (ret_names = {model.ret_names})")

# Look up xr (stock excess) and xb (bond excess) positions
ret_names = list(model.ret_names)
xr_pos = ret_names.index("xr")
xb_pos = ret_names.index("xb")
mu_xr = float(mu_r_at_mean[xr_pos])
mu_xb = float(mu_r_at_mean[xb_pos])

# y_1 (real bill yield, the bill anchor): get from state vector
state_names = list(model.state_names)
y_1_idx = state_names.index("y_1")
y_1_mean = float(mu_s[y_1_idx])
print(f"y_1_mean (real bill log-yield) = {y_1_mean:.6f}")
print(f"mu_xr = {mu_xr:.6f}, mu_xb = {mu_xb:.6f}")

# Predictive return covariance given s_t (the right object for the agent's
# Merton problem, since s_{t+1} is unknown at portfolio choice).
# Sigma_rr is Var(r_{t+1} | s_t); Sigma_r_cond = Sigma_rr - M Sigma_ss M' is
# the orthogonalised residual after removing the s_{t+1}-driven component,
# i.e. NOT what the investor faces.
Sigma_rr = np.array(model.Sigma_rr, dtype=float)
Sigma_r_cond_full = np.array(model.Sigma_r_cond, dtype=float)
print(f"\nSigma_rr (predictive)    =\n{Sigma_rr}")
print(f"Sigma_r_cond (residual)  =\n{Sigma_r_cond_full}")
Sigma_r = Sigma_rr  # use this for Merton
sig_xr = float(np.sqrt(Sigma_r[xr_pos, xr_pos]))
sig_xb = float(np.sqrt(Sigma_r[xb_pos, xb_pos]))
cov_xrxb = float(Sigma_r[xr_pos, xb_pos])
rho_xrxb = cov_xrxb / (sig_xr * sig_xb)
print(f"sigma_xr (predictive) = {sig_xr:.6f}, sigma_xb = {sig_xb:.6f}")
print(f"cov_xr_xb = {cov_xrxb:.6e}, rho_xr_xb = {rho_xrxb:.4f}")
# Also show residual-only sigmas for context
print(f"sigma_xr (residual)   = {np.sqrt(Sigma_r_cond_full[xr_pos, xr_pos]):.6f}, "
      f"sigma_xb (residual)   = {np.sqrt(Sigma_r_cond_full[xb_pos, xb_pos]):.6f}")

# ---------------------------------------------------------------------------
# 3. Analytical Merton allocations (myopic single-period optimum)
# ---------------------------------------------------------------------------
# CRRA myopic single-asset:
#   alpha_s* = (mu_xr + 0.5 sigma_xr^2) / (gamma * sigma_xr^2)
gamma = float(model.gamma)
beta = float(model.beta)

alpha_s_single = (mu_xr + 0.5 * sig_xr ** 2) / (gamma * sig_xr ** 2)
print(f"\n[Single risky asset] alpha_s* = {alpha_s_single:.4f}")

# Two-asset Merton: alpha = (1/gamma) Sigma^{-1} (mu_ex + 0.5 diag(Sigma))
Sigma_2 = np.array(
    [[Sigma_r[xr_pos, xr_pos], Sigma_r[xr_pos, xb_pos]],
     [Sigma_r[xb_pos, xr_pos], Sigma_r[xb_pos, xb_pos]]]
)
mu_ex = np.array([mu_xr, mu_xb])
# Jensen correction (arithmetic vs log): myopic alpha uses arithmetic excess
# E[Xs] - 1 ~ mu_xr + 0.5 sig^2. Standard formula: alpha = (1/gamma) Sigma^-1 m
# where m_i = mu_xr_i + 0.5 Sigma_ii (the arithmetic premium).
m = mu_ex + 0.5 * np.diag(Sigma_2)
alpha_two = np.linalg.solve(Sigma_2, m) / gamma
print(f"[Two-asset Merton] alpha = {alpha_two} (stock, bond)")
print(f"  alpha_bill = {1 - alpha_two.sum():.4f}")

# Implied portfolio log-return mean and variance at the optimum
alpha_s_opt = float(alpha_two[0])
alpha_b_opt = float(alpha_two[1])
alpha_bill_opt = 1.0 - alpha_s_opt - alpha_b_opt
# E[log R_p] approx log( alpha_bill * R_f + alpha_s * E[R_s] + alpha_b * E[R_b] ) - 0.5 sig_p^2
# where R_f = exp(y_1), E[R_s] = exp(y_1 + mu_xr + 0.5 sig_xr^2), etc.
R_f = np.exp(y_1_mean)
E_Rs = np.exp(y_1_mean + mu_xr + 0.5 * sig_xr ** 2)
E_Rb = np.exp(y_1_mean + mu_xb + 0.5 * sig_xb ** 2)
E_Rp = alpha_bill_opt * R_f + alpha_s_opt * E_Rs + alpha_b_opt * E_Rb
# Variance of log R_p approx (alpha_s, alpha_b) Sigma_2 (alpha_s, alpha_b)^T
sig_p2 = float(alpha_two @ Sigma_2 @ alpha_two)
print(f"R_f = {R_f:.4f}, E[R_s]={E_Rs:.4f}, E[R_b]={E_Rb:.4f}, E[R_p]={E_Rp:.4f}")
print(f"Var(log R_p) ~ {sig_p2:.6e}, sigma(log R_p) ~ {np.sqrt(sig_p2):.4f}")

# ---------------------------------------------------------------------------
# 4. Analytical consumption-wealth ratio in retirement
# ---------------------------------------------------------------------------
# We use the standard finite-horizon CRRA recursion adapted with mortality
# and a shifted-CRRA bequest. Define:
#
#   V_t(W) = max E[ u(c_t) + beta { psi_t V_{t+1}(W')  +  (1-psi_t) * Bequest(W') } ]
#
# For pure-CRRA (no bequest) the well-known result is c_t = kappa_t W_t with
#
#   kappa_T = 1
#   kappa_{t}^{-1} = 1 + (beta E[R_p^{1-gamma}] * effective_continuation)^{1/gamma} / kappa_{t+1}^{-1}
#                 (but with mortality blending into the kernel)
#
# Equivalently, if V_t(W) = (b_t W)^{1-gamma}/(1-gamma) then
#   c_t / W = 1 / (1 + b_{t+1}/b_t-style continuation), and the recursion
#   for the value-function multiplier is
#
#   b_t = ( 1 + ( beta * Theta_t )^{1/gamma} * b_{t+1} )
#
# where Theta_t = psi_t * E[R_p^{1-gamma}] + (1-psi_t) * E[(R_p)^{1-gamma}] * (b_bar)
# Strictly with the shifted bequest delta=0 collapses the bequest term to
#   Bequest(W') = b_bar * W'^{1-gamma} / (1-gamma).
# So Theta_t = psi_t * E[R_p^{1-gamma}] + (1-psi_t) * b_bar * E[R_p^{1-gamma}]
#             = E[R_p^{1-gamma}] * ( psi_t + (1-psi_t) * b_bar )
#
# And c_t / W_t = 1 / b_t. Pension is income so the actual wealth dynamic
# treats it separately; the formula assumes pension is a stream we ignore
# in the homotheticity baseline (good approximation when pension/wealth
# is small; we'll sanity-check the correction below).
print("\n--- Analytical c/W recursion (retirement-only, pure homothetic) ---")
# E[R_p^{1-gamma}]: lognormal moment-generating function:
# log E[R_p^{1-gamma}] = (1-gamma) E[log R_p] + 0.5 (1-gamma)^2 Var(log R_p)
# E[log R_p] ~ log E[R_p] - 0.5 Var(log R_p)
E_logRp = np.log(E_Rp) - 0.5 * sig_p2
log_E_Rp_pow = (1.0 - gamma) * E_logRp + 0.5 * (1.0 - gamma) ** 2 * sig_p2
E_Rp_pow = np.exp(log_E_Rp_pow)
print(f"E[log R_p] = {E_logRp:.6f},  E[R_p^(1-gamma)] = {E_Rp_pow:.6e}")

# Retirement ages and survival
start_age = int(model.start_age)
retire_age = int(model.retire_age)
terminal_age = int(model.terminal_age)
n_age = pc.n_age

# survival_probs_2d shape (n_age, n_z) where psi_t = P(alive at age t+1 | alive at t)
psi_arr = np.array(pc.survival_probs_2d)
# pick median-z (centre index)
iz_mid = pc.n_z // 2
psi = psi_arr[:, iz_mid]
print(f"survival_probs at iz_mid: psi[retire..terminal] sample: {psi[retire_age-start_age:retire_age-start_age+5]}")

# Correct CRRA-with-bequest backward recursion. Let V_t(W) = A_t * W^(1-g)/(1-g).
# At each t, FOC gives c_t/W_t = 1 / (1 + K_t^(1/g)) where
#   K_t = beta * ( psi_t * A_{t+1} + (1-psi_t) * b_bar ) * E[R_p^{1-g}].
# And A_t = kappa_t^{1-g} + K_t * (1-kappa_t)^{1-g}.
# Terminal: at age T (last period), only bequest matters in continuation
# (psi_T = 0). Equivalent boundary: A_{T+1} doesn't matter; set the
# continuation value-multiplier to 0 -> kappa_T = 1/(1 + (beta * b_bar * E[R^{1-g}])^{1/g}).
b_bar = float(model.b_bar)

# Recursion
ages = np.arange(start_age, terminal_age + 1)
A_t = np.zeros(n_age)
kappa_t = np.zeros(n_age)

# Terminal: A_{T+1} unused since psi_T->0. We treat the terminal age T as
# a one-shot Cake-with-bequest split: c_T^(-g) = b_bar*(W-c_T)^(-g).
# This is the appropriate boundary for the agent's last decision period.
K_T = beta * b_bar * E_Rp_pow
kappa_t[-1] = 1.0 / (1.0 + K_T ** (1.0 / gamma))
A_t[-1] = kappa_t[-1] ** (1.0 - gamma) + K_T * (1.0 - kappa_t[-1]) ** (1.0 - gamma)

for t in range(n_age - 2, -1, -1):
    psi_t = float(psi[t])
    K_t = beta * (psi_t * A_t[t + 1] + (1.0 - psi_t) * b_bar) * E_Rp_pow
    kappa_t[t] = 1.0 / (1.0 + K_t ** (1.0 / gamma))
    A_t[t] = kappa_t[t] ** (1.0 - gamma) + K_t * (1.0 - kappa_t[t]) ** (1.0 - gamma)
print(f"\nkappa_t (c/W) at retirement age {retire_age}, +5, +10, +15, +20, terminal:")
ret_idx = retire_age - start_age
for k in (ret_idx, ret_idx + 5, ret_idx + 10, ret_idx + 15, ret_idx + 20, n_age - 5, n_age - 2, n_age - 1):
    if k < n_age:
        print(f"  age {start_age + k}: kappa={kappa_t[k]:.4f},  1-kappa={1-kappa_t[k]:.4f}")

# Wealth-growth condition under analytical solution (no pension)
# Without pension: E[W_{t+1}/W_t] = (1 - kappa_t) * E[R_p]
print(f"\nE[R_p]                 = {E_Rp:.4f}  (gross arithmetic)")
print(f"At retire age {retire_age}: 1-kappa  = {1-kappa_t[ret_idx]:.4f}")
print(f"  (1-kappa)*E[R_p]     = {(1-kappa_t[ret_idx])*E_Rp:.4f}  (>1 means wealth grows)")
for k in (ret_idx + 5, ret_idx + 10, ret_idx + 15, ret_idx + 20, ret_idx + 30):
    if k < n_age - 1:
        g = (1 - kappa_t[k]) * E_Rp
        print(f"At age {start_age + k}: (1-kappa)*E[R_p] = {g:.4f}")

# Pension contribution at the median z, retirement:
pen = np.array(pc.pension_after_tax)
pi_const = float(pen[ret_idx, iz_mid])
print(f"\npension_after_tax[retire, iz_mid] = {pi_const:.4f} AWI / period")

# ---------------------------------------------------------------------------
# 5. Numerical simulation
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("NUMERICAL SIMULATION (policy from bundle)")
print("=" * 70)

# Load policy arrays
pol = np.load(bundle / "policy_arrays.npz")
print(f"policy keys: {list(pol.keys())}")
# Identify shapes
C_mat = pol["C_mat"]
S_mat = pol["S_mat"]
B_mat = pol["B_mat"]
print(f"C shape: {C_mat.shape}")
if S_mat is not None:
    print(f"S shape: {S_mat.shape}")
if B_mat is not None:
    print(f"B shape: {B_mat.shape}")

# NOTE: simulate_lifecycle OOMs on this Windows host (~6GB of policy arrays
# inlined as JAX MLIR constants exceeds available RAM). We read out the
# solver policy directly at probe states instead — this is the agent's
# actual decision rule (no simulation noise), which is exactly what we
# want for a theory-vs-numerics check.

# Probe state: median across all three state axes => index (6,6,6) on 12^3
# Probe z: middle (iz=10 on 20-pt grid)
iz_mid = pc.n_z // 2
sizes = tuple(int(s) for s in pc.state_grid_sizes)
strides = []
acc = 1
for s in reversed(sizes):
    strides.append(acc)
    acc *= s
strides = list(reversed(strides))
centre_coords = tuple(s // 2 for s in sizes)
js_mid = int(sum(c * st for c, st in zip(centre_coords, strides)))
wealth_grid = np.load(bundle / "wealth_grid.npy")
print(f"\nProbe: state index {js_mid} (centre coords {centre_coords}), iz={iz_mid}")
print(f"wealth grid range: [{wealth_grid[0]:.3f}, {wealth_grid[-1]:.3f}], n_w={len(wealth_grid)}")

# Compute policy values at retirement ages for several wealth levels
sim = None  # placeholder to skip simulator path


# Compute c/W and alpha at probe state across age, at the median sim wealth
# read from the bundle's analysis_summary.json.
import json as _json
asum = _json.load(open(bundle / "analysis_summary.json"))
med_w_at_65 = asum["4.5_simulate_and_fan"]["wealth_p50_at_age_65"]
med_w_peak_age = asum["4.5_simulate_and_fan"]["wealth_p50_peak_age"]
med_w_peak = asum["4.5_simulate_and_fan"]["wealth_p50_peak_value"]
c_p50_65 = asum["4.5_simulate_and_fan"]["consumption_p50_at_age_65"]
print(f"\nFrom analysis_summary.json (100k MC sim):")
print(f"  median wealth at age 65: {med_w_at_65:.3f}")
print(f"  median wealth peak age:  {med_w_peak_age}")
print(f"  median wealth at peak:   {med_w_peak:.3f}")
print(f"  median c at age 65:      {c_p50_65:.4f}")
print(f"  implied c/W at age 65:   {c_p50_65/med_w_at_65:.4f}")

# Policy readouts at probe state, varying age and wealth
print(f"\nNumerical policy at probe state js={js_mid}, iz={iz_mid}:")
print(f"  Wealth = 25 (near median post-retire):")
iw = int(np.argmin(np.abs(wealth_grid - 25.0)))
w_probe = float(wealth_grid[iw])
print(f"  (closest grid wealth: {w_probe:.3f})")
print(f"  {'age':>4}  {'c':>8}  {'c/W':>8}  {'alpha_s':>8}  {'alpha_b':>8}  {'alpha_bill':>10}")
num_cw = {}
num_alpha_s = {}
num_alpha_b = {}
for off in [0, 5, 10, 15, 20, 25, 30]:
    t = ret_idx + off
    if t >= n_age:
        continue
    c = float(C_mat[t, iz_mid, js_mid, iw])
    a_s = float(S_mat[t, iz_mid, js_mid, iw])
    a_b = float(B_mat[t, iz_mid, js_mid, iw])
    cw = c / w_probe
    num_cw[t] = cw
    num_alpha_s[t] = a_s
    num_alpha_b[t] = a_b
    print(f"  {start_age+t:>4}  {c:>8.3f}  {cw:>8.4f}  {a_s:>8.3f}  {a_b:>8.3f}  {1-a_s-a_b:>10.3f}")

# Also probe at peak wealth to confirm c/W direction
iw_peak = int(np.argmin(np.abs(wealth_grid - med_w_peak)))
w_peak_probe = float(wealth_grid[iw_peak])
print(f"\n  Wealth = {w_peak_probe:.2f} (median peak from sim):")
for off in [0, 10, 20, 30]:
    t = ret_idx + off
    if t >= n_age:
        continue
    c = float(C_mat[t, iz_mid, js_mid, iw_peak])
    a_s = float(S_mat[t, iz_mid, js_mid, iw_peak])
    a_b = float(B_mat[t, iz_mid, js_mid, iw_peak])
    print(f"  age {start_age+t}: c={c:.3f}, c/W={c/w_peak_probe:.4f}, a_s={a_s:.3f}, a_b={a_b:.3f}")

# Compute analytical c/W under the human-capital correction:
# With deterministic pension flow pi_t under mortality, total resources are
# Wtotal_t = W_t + H_t where H_t = sum_{k>=0} (prod_{j<k} psi_{t+j}) pi_{t+k} / R_f^k.
# Under homotheticity c_t = kappa_t * Wtotal_t, so
#   (c_t / W_t)_HC = kappa_t * (1 + H_t / W_t).
pen = np.array(pc.pension_after_tax)[:, iz_mid]
H_t = np.zeros(n_age)
for t in range(n_age - 1, -1, -1):
    H_t[t] = pen[t]
    if t < n_age - 1:
        H_t[t] = pen[t] + float(psi[t]) * H_t[t + 1] / R_f

# Print final summary table
print("\n" + "=" * 78)
print("SIDE-BY-SIDE COMPARISON TABLE (probe state js=mid, iz=mid)")
print("=" * 78)
print(f"At W={w_probe:.1f}, alphas should be wealth-invariant under CRRA (myopic Merton).")
print()
print(f"{'Quantity':<40} {'Theory':>14} {'Numerical':>14}")
print("-" * 70)
print(f"{'alpha_s (stock weight) at age 67':<40} {alpha_s_opt:>14.4f} {num_alpha_s[ret_idx]:>14.4f}")
print(f"{'alpha_b (bond weight) at age 67':<40} {alpha_b_opt:>14.4f} {num_alpha_b[ret_idx]:>14.4f}")
print(f"{'alpha_bill at age 67':<40} {alpha_bill_opt:>14.4f} {1-num_alpha_s[ret_idx]-num_alpha_b[ret_idx]:>14.4f}")
print()
print(f"{'c/W (no human capital)':<40}")
for off in [0, 10, 20, 30]:
    t = ret_idx + off
    if t >= n_age:
        continue
    kt = kappa_t[t]
    print(f"  age {start_age+t}: theory={kt:.4f}, theory_w_HC={kt*(1+H_t[t]/w_probe):.4f}, numerical={num_cw[t]:.4f}")
print()
print(f"{'E[R_p] gross':<40} {E_Rp:>14.4f}")
print(f"{'sigma(log R_p)':<40} {np.sqrt(sig_p2):>14.4f}")
print(f"{'H/W at age 67 with W=25':<40} {H_t[ret_idx]/w_probe:>14.4f}")
print(f"{'(1-kappa)*E[R_p] at retire':<40} {(1-kappa_t[ret_idx])*E_Rp:>14.4f}")
print(f"{'  > 1 means wealth grows in expectation':<40}")
print("=" * 78)
