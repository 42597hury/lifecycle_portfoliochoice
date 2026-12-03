# CCV w8566 Return-Modelling — Implementation Reference

**Purpose.** Authoritative reference for the return-modelling pipeline in the
lifecycle portfolio choice model. Follows Campbell, Chan and Viceira (NBER
w8566 / Campbell–Viceira 2002, "A Multivariate Model of Strategic Asset
Allocation").

**Last updated: 2026-05-11 — real-yields pivot complete.**
Prior version (2026-05-07) described the nominal system with `rtb` in the
state vector and nominal excess returns. That system has been replaced. The
old numerical appendix is at `docs/scans/RETURN_MODELLING_PARAMS_2026-05-07.md`
(kept for reference; numbers are no longer current).

**Status legend.**
- LOCKED — agreed and verified against code
- STALE — describes old system, superseded below

**Section index.**
| Section | Topic | Status |
|---|---|---|
| §2.1 | Securities — real-yields pivot | LOCKED 2026-05-11 |
| §2.2 | VAR dynamics + lagged-x restriction | LOCKED 2026-05-11 |
| §2.2.mu | Sample-mean pinning | LOCKED 2026-05-07 (unchanged) |
| §3.1 | CCV eq. 10 log-portfolio approximation | LOCKED 2026-05-07 (unchanged) |
| §4.1 | Data construction — real-yields pipeline | LOCKED 2026-05-11 |
| §4.2 | VAR estimation: current build | LOCKED 2026-05-11 |

---

## Notation conventions

| Doc symbol | Meaning | Code identifier |
|---|---|---|
| y_1,t | ex ante real short rate at t | `y_1` |
| i_1,t | nominal bill log yield at t | `y_1_nom` |
| E_t[pi_{t+1}] | AR(1) one-year inflation forecast | `E_pi_1` |
| pi_{t+1} | realized log inflation | `pi_info` |
| x_{r,t+1} | real excess stock log return | `xr` |
| x_{b,t+1} | real excess bond log return | `xb` |
| R_p | gross portfolio return (level) | `R_p = exp(r_p)` |
| r_p | log real portfolio return | `r_p` (internal to kernel) |
| Phi_0, Phi_1, v, Sigma_v | VAR parameters | standard |

**Clash warning.** Code's lowercase `x` is cash-on-hand / next-period
wealth. The return vector uses `xr`, `xb` (named variables), never bare `x`.

---

## §2.1 — Securities (real-yields pivot)

### Overview

The implementation works entirely in expected-real terms. There is no `rtb`
variable; the nominal bill is not in the state. Instead:

- The **ex ante real short rate** `y_1 = i_1 - E_t[pi]` is a state variable,
  known at t and treated as deterministic for period [t, t+1].
- Excess returns over the holding period [t, t+1] are defined relative to
  `y_1,t`, the ex ante real bill set at the start of that period.
- The solver reads `log_R_bill = y_1,t` off the current state grid point
  — it is a constant scalar per grid cell, with no randomness. (In the
  dataframe build, this is realized as a `.shift(1)` because the row at
  date `t+1` carries the realized return for the [t, t+1] holding period;
  see §4.1.)

This is a clean modeling assumption: **inflation risk on the short end is
not priced**. The bill earns its expected real return with certainty given
the state. Inflation uncertainty appears only in the realized excess returns
`xr` and `xb`.

### The three return variables

**Ex ante real short rate (bill leg):**

    y_1,t = i_1,t - E_t[pi_{t+1}]

where i_1,t = log(1 + R_t/100) is the nominal bill log yield and E_t[pi]
is the AR(1) one-year inflation forecast. Known at t; deterministic for
period [t, t+1].

**Excess real stock return:**

    xr_{t+1} = r^{S,N}_{t+1} - pi_{t+1} - y_1,t

where r^{S,N}_{t+1} = log((P_{t+1} + D_{t+1}) / P_t) is the nominal stock
log return and pi_{t+1} is realized log inflation. The difference
r^{S,N} - pi is the real stock log return. Subtracting y_1,t gives the
excess over the ex ante real bill.

**Excess real bond return:**

    xb_{t+1} = r^{B,R}_{t+1} - y_1,t

where r^{B,R}_{t+1} is the CLM constant-duration real bond log return
computed from the ex ante real 10-year yield y_n_real = y_n_nom - E_t[pi_10].
Subtracting y_1,t gives the excess over the ex ante real bill.

### Portfolio return identity

The log real portfolio return is (CCV w8566 eq. 10 specialised):

    r_p = y_1,t + alpha_s * xr_{t+1} + alpha_b * xb_{t+1}
          + 0.5*(alpha_s*sigma2_xr + alpha_b*sigma2_xb)
          - 0.5*(alpha_s^2*sigma2_xr + 2*alpha_s*alpha_b*sigma_xrxb + alpha_b^2*sigma2_xb)

Expanding:

    r_p = y_1,t
          + alpha_s * (r^{S,R} - y_1,t)
          + alpha_b * (r^{B,R} - y_1,t)
          + Jensen correction
        = alpha_s * r^{S,R} + alpha_b * r^{B,R} + (1-alpha_s-alpha_b) * y_1,t
          + Jensen correction

This is a real portfolio return with the "risk-free" baseline being the
ex ante real rate y_1. Inflation risk on the short end is not captured —
the bill leg contributes a deterministic y_1, not the stochastic ex post
real return y_1_nom - pi_realized.

### Comparison to old nominal system (pre 2026-05-11)

The old system had:
- `rtb` = y_1_nom - pi_realized in the state (ex post real bill, stochastic)
- xr = r_stock_nom - y_1_nom (nominal excess)
- xb = r_bond_nom - y_1_nom (nominal excess)
- log_R_bill = rtb (ex post, random)

The new system:
- No rtb; y_1 = y_1_nom - E[pi] in the state (ex ante real, deterministic given state)
- xr = r_stock_real - y_1 (real excess)
- xb = r_bond_real - y_1 (real excess)
- log_R_bill = y_1 (ex ante, deterministic given state)

The algebraic result is a portfolio real return in both cases. The
distinction is in how inflation risk on the short rate is treated: the old
system exposed it stochastically through rtb; the new system absorbs it into
the expected real rate and treats it as risk-free.

### Code mapping for §2.1

| Symbol | Code identifier | File |
|---|---|---|
| y_1,t | `y_1` column in dataset, `state_grid[:, y_1_idx]` | `build_var_dataset_ar1_10y.py`, `precompute.py` |
| log_R_bill | `log_R_bill = state_grid_i[y_1_idx]` (scalar per cell) | `solver.py:1007-1009` |
| xr | `xr` column in dataset, `log_x_s` in solver | `build_var_dataset_ar1_10y.py:174`, `solver.py:1010` |
| xb | `xb` column in dataset, `log_x_b` in solver | `build_var_dataset_ar1_10y.py:178`, `solver.py:1011` |
| alpha_s, alpha_b | `alpha_s`, `alpha_b` | `solver.py` |
| R_p | `R_p = jnp.exp(r_p)` | `solver.py` |

---

## §2.2 — VAR dynamics + lagged-x restriction

### The VAR vector

The full VAR vector has 5 variables:

    z_t = (cape_t, spr_t, y_1,t, xr_t, xb_t)

- **State block (indices 0,1,2):** (cape, spr, y_1)
  - `cape` = -log(CAPE_t) — log earnings yield (higher = cheaper stock)
  - `spr` = y_n_real,t - y_1,t — real yield spread
  - `y_1` = i_1,t - E_t[pi_1] — ex ante real short rate
- **Return block (indices 3,4):** (xr, xb) — excess real returns

n_state = 3, n_ret = 2, full VAR dimension m = 5.

### The VAR(1)

    z_{t+1} = Phi_0 + Phi_1 * z_t + v_{t+1}

with v_{t+1} ~ iid N(0, Sigma_v).

### Lagged-x restriction

The columns of Phi_1 corresponding to xr_t and xb_t are zero:

    Phi_1[:, xr_col] = 0
    Phi_1[:, xb_col] = 0

Equivalently, no equation in the VAR includes lagged excess returns as
predictors. This follows Campbell–Chacko–Viceira (2003), not CCV w8566.
CCV w8566 freely estimates these columns (see §4.2 reference for CCV's
coefficients).

**What is restricted vs free:**
- Restricted to zero: lagged xr, lagged xb as predictors in all equations
- Free (OLS): lagged cape, spr, y_1 as predictors in all equations
- Return equations (xr, xb) include cape, spr, y_1 as predictors — freely estimated

Under this restriction, Phi_1 in partitioned form:

    Phi_1 = [ Phi_11   0   ]    (state rows)
             [ Phi_21   0   ]    (return rows)

where Phi_11 is 3x3 (state-to-state), Phi_21 is 2x3 (state-to-return).
The zero columns correspond to lagged xr, xb.

**Additional restriction for lambda=0 (pure EH):** `estimation='restricted_eh'`
forces z_bar[xb] = 0 and Phi[xb,:] = 0 (the xb equation becomes
identically zero). See §4.1.

### Sample-mean pinning of Phi_0

Phi_0 is not freely estimated. After OLS on demeaned data, it is recovered
as:

    Phi_0 = (I - Phi_1) @ z_bar_sample

This forces the VAR-implied unconditional mean to equal the sample mean
exactly. CCV w8566 §4.2 footnote 5 explicitly imposes this.

### Code mapping for §2.2

| Symbol | Code identifier | File |
|---|---|---|
| Phi_1 (full 5x5) | `cfg["Phi"]` | `lifecycle/var.py` |
| Phi_11 (3x3 state block) | `model.Phi_11` | `var.py: partition_var()` |
| Phi_21 (2x3 return loading) | `model.Phi_21`, `pc.A_r` | `var.py`, `precompute.py:336` |
| Phi_0 (full 5-vector) | `cfg["const"]` | `var.py` |
| Phi_0_ret (2-vector) | `model.Phi_0_ret`, `pc.const_r` | `var.py`, `precompute.py:335` |
| Sigma_v (full 5x5) | `cfg["Omega"]` | `var.py` |
| Sigma_rr (2x2, unconditional) | `model.Sigma_rr` | `var.py:70` |
| Sigma_ss (3x3, state block) | `model.Sigma_ss` | `var.py:69` |
| Sigma_rs (2x3, cross) | `model.Sigma_rs` | `var.py:71` |
| M = Sigma_rs @ inv(Sigma_ss) | `model.M`, `pc.M_v_nodes` | `var.py:74`, `precompute.py:337` |
| Sigma_r_cond | `model.Sigma_r_cond` | `var.py:75` (quadrature mechanic only) |
| Restriction enforcement | OLS without xr/xb lag columns | `var.py: estimate_restricted_var1_from_csv()` |

**Note on Sigma_r_cond.** This is the residual covariance of xr, xb after
projecting out the state-innovation component. It is used only as a
quadrature sampling mechanic (drawing the return residual conditional on
a drawn state innovation). It does NOT enter CCV eq. 10. The vol-drag
scalars sigma2_xr, sigma2_xb, sigma_xrxb come from Sigma_rr (unconditional).
See §3.1.d.

---

## §3.1 — The log-portfolio-return approximation (CCV eq. 10)

*Content unchanged from 2026-05-07 lock — transcribed below in condensed form.*

### Formula

CCV w8566 eq. (10):

    r_{p,t+1} = r_{1,t+1} + alpha' * x_{t+1}
                + 0.5 * alpha' * (sigma_x^2 - Sigma_xx * alpha)

In the two-risky-asset form (alpha_s, alpha_b; returns xr, xb):

    r_p = log_R_bill
          + alpha_s * log_x_s + alpha_b * log_x_b
          + 0.5*(alpha_s*sigma2_xr + alpha_b*sigma2_xb)
          - 0.5*(alpha_s^2*sigma2_xr + 2*alpha_s*alpha_b*sigma_xrxb + alpha_b^2*sigma2_xb)

This is exact in continuous time; at annual frequency it is an approximation
whose error grows as O(|alpha - 1|^2).

### Source of sigma2_xr, sigma2_xb, sigma_xrxb

These three scalars are the diagonal and off-diagonal of Sigma_rr — the
unconditional 2x2 excess-return innovation covariance (the xr-xb block of
Sigma_v). They are NOT from Sigma_r_cond.

Sourcing from Sigma_r_cond would understate the vol-drag by a factor of
~12-90x on this calibration, inflating converged alpha past sensible levels.
Patched 2026-05-06 (commit f23ac83). See `precompute.py:347-358`.

### How eq. (10) enters the FOC

Budget constraint: W_{t+1} = (W_t - C_t) * R_p  where R_p = exp(r_p).

The FOC kernel is organized as "log throughout, exp at last moment":
r_p lives in log form; exp is applied only to get R_p for utility evaluation
and the chain-rule gradient dR_p/dalpha = R_p * (dr_p/dalpha).

### No-bankruptcy property

R_p = exp(r_p) > 0 for any alpha, state, or innovation. Wealth asymptotes
to zero but cannot cross it. CRRA utility domain (C > 0) is never violated.

### Code mapping for §3.1

| Symbol | Code identifier | File |
|---|---|---|
| r_p | internal scalar | `solver._ccv_log_return_and_grad()` |
| R_p | `R_p = jnp.exp(r_p)` | `solver.py` |
| sigma2_xr, sigma2_xb, sigma_xrxb | `pc.sigma2_xr/xb/xrxb` | `precompute.py:356-358` |
| log_R_bill | `state_grid_i[y_1_idx]` | `solver.py:1007-1009` |
| log_x_s, log_x_b | quadrature scenarios of xr, xb | `solver.py:1010-1011` |
| Conditional return mean | `const_r + A_r @ s_i + M @ v` | `solver.py:998-999`, `precompute.py:337` |

---

## §4.1 — Data construction: real-yields pipeline

### Active dataset

**File:** `data/var_dataset.csv` (identical to `data/var_dataset_ar1_10y.csv`)
**Builder:** `data/build_var_dataset_ar1_10y.py`
**Sample:** 1920–2011, T = 92

### Data sources

| Source | Provides | File |
|---|---|---|
| Shiller chap26 (2).xlsx | P, D, R (1-yr rate), RLONG (long yield), CPI | `data/Thesisdata/chapt26 (2).xlsx` |
| Shiller ie_data.xls | Monthly CPI, CAPE (January values) | `data/Thesisdata/ie_data.xls` |

All observations are at **January of year t**.

### Step 1 — Inflation AR(1)

December-over-December log CPI changes from ie_data.xls monthly:

    pi_dec[t] = log(CPI_Dec[t] / CPI_Dec[t-1])

AR(1) fitted on the full monthly December series (static, not rolling):

    pi[t+1] = intercept + phi * pi[t] + eps[t+1]

Parameters (current fit): phi = 0.3884, mu = 2.107%, T = full Shiller monthly.

January information state: pi_info[t] = pi_dec[t-1] — the December t-1 log
inflation, which is the most recent inflation observation available in
January year t.

One-year forecast:

    E_t[pi_{t+1}] = mu + multiplier * (pi_info[t] - mu)
    multiplier = phi * (1 - phi^1) / (1 - phi) / 1 = phi

10-year average forecast:

    E_t[pi_{1..10}] = mu + phi*(1-phi^10)/(1-phi)/10 * (pi_info[t] - mu)

### Step 2 — Real yields

Ex ante real short rate:

    y_1,t = log(1 + R_t/100) - E_t[pi_{t+1}]

Ex ante real 10-year yield (using RLONG from chap26):

    y_n_real,t = log(1 + RLONG_t/100) - E_t[pi_{1..10}]

Real yield spread:

    spr_t = y_n_real,t - y_1,t

### Step 3 — State variable: cape

    cape_t = -log(CAPE_t)

where CAPE_t is Shiller's cyclically adjusted P/E ratio, January value
from ie_data.xls. Higher cape = lower price relative to earnings = cheaper
stocks (same direction as CCV's dp = log D/P).

### Step 4 — Excess stock return xr

Nominal stock log return from Jan t-1 to Jan t:

    r^{S,N}_t = log((P_t + D_t) / P_{t-1})

Realized inflation (December t-2 to December t-1, concurrent with the
Jan t-1 to Jan t price appreciation):

    pi_realized_t = pi_info[t] = pi_dec[t-1]

Excess real stock return:

    xr_t = r^{S,N}_t - pi_realized_t - y_1,{t-1}
         = r^{S,R}_t - y_1,{t-1}

Timing: y_1,{t-1} is the ex ante real bill at the start of the holding
period; pi_realized_t matches the holding period. The xr construction in
`build_var_dataset_ar1_10y.py` line 173:

    df["xr"] = np.log(stock_gross) - df["pi_info"] - df["y_1"].shift(1)

No additional shift is applied to pi_info — pi_info[t] = pi_dec[t-1] is
already the correct vintage.

Timing approximation: pi_info[t] is December t-1 log-inflation (Dec t-2 →
Dec t-1 CPI change), while the stock return at row t covers Jan t-1 →
Jan t. There is a one-month mismatch between the inflation window and
the price-appreciation window. This is deliberate and unavoidable given
that all yields are observed in January; the choice is documented at
`build_var_dataset_ar1_10y.py:172`.

### Step 5 — Excess bond return xb

CLM constant-duration real bond return from the real yield y_n_real:

    Y = exp(y_n_real) - 1
    D = (1 - (1+Y)^(-n)) / (1 - (1+Y)^(-1))    [with limit D -> n as Y -> 0]
    r^{B,R}_{t} = D_{t-1} * y_n_real_{t-1} - (D_{t-1} - 1) * y_n_real_t

n = 10 years (Shiller RLONG series, 10-year maturity).

Excess real bond return:

    xb_t = r^{B,R}_t - y_1,{t-1}

Both xr and xb are benchmarked against the same ex ante real bill y_1,{t-1}
(Option B convention: ex ante, not ex post).

### Budget constraint consistency

With s_val = W_t - C_t (post-consumption savings):

    W_{t+1} = s_val * R_p + pension_{t+1}
             = (W_t - C_t) * exp(r_p) + pension

where r_p = y_1,t + alpha_s * xr_{t+1} + alpha_b * xb_{t+1} + Jensen.
s_val is post-consumption savings; the savings grid in the solver
represents W_t - C_t, confirmed by `x_out = c_out + s_val`
(`solver.py:1422`).

### Deviations from CCV w8566

| Deviation | Description |
|---|---|
| D1 | Bond maturity n=10 via RLONG (not n=20 Moody's AAA as in CCV) |
| D2 | CPI inflation (chap26 col G); CCV used PPI |
| D3 | January stock price (chap26); CCV used end-of-December |
| D4 | cape as equity predictor (not dp = log D/P as in CCV) |
| D5 | Ex ante real benchmark (y_1 not rtb); CCV used ex post real bill rtb |

---

## §4.1 (variant) — EH lambda pipeline

**File:** `data/build_var_dataset_real_eh_lambda.py`
**Output dir:** `data/real_eh_lambda_scaling/`
**Purpose:** Vary the term-premium loading lambda in [0, 0.25, 0.5, 0.75, 1].

### Construction VAR

A 2-variable mean-pinned VAR(1) on (y_1, spr_obs) estimated on 1920–2011:

    [y_1]     [z_bar_0]     [Phi_R[0,0]  Phi_R[0,1]] [y_1 - z_bar_0]   [v_1]
    [spr_obs] + [z_bar_1]  + [Phi_R[1,0]  Phi_R[1,1]] [spr_obs - z_bar_1] + [v_2]

Current fit: Phi_R = [[+0.8904, +0.2614], [+0.0487, +0.6523]], max|eig| = 0.935.

### EH real long yield

    y_10_EH,t = z_bar[y_1] + (1/10) * sum_row @ (z_t - z_bar)

where sum_row = sum_{j=0}^{9} H1 @ Phi_R^j and H1 = [1, 0] selects y_1.

### Lambda loading

    TP^R = y_10_obs - y_10_EH    (real term-premium proxy)
    y_10(lam) = y_10_EH + lam * TP^R
    spr(lam)  = y_10(lam) - y_1

Final VAR variables at each lambda: (cape, spr(lam), y_1, xr, xb(lam)).
xb(lam) uses CLM return from y_10(lam); xr is identical across lambda.

### Estimation modes

- lambda = 0: `estimation='restricted_eh'` — z_bar[xb] = 0, Phi[xb,:] = 0
  (pure expectations hypothesis, zero expected bond excess return).
  Omega is re-estimated with xb residuals equal to the raw xb_{t+1} values
  (since E[xb]=0 is assumed), so Sigma_rr[xb,xb] is the raw second moment
  rather than the centered variance, and cross-covariances with xb are
  uncentered on the xb side.
- lambda > 0: `estimation='restricted'` — standard lagged-x restriction only

---

## §4.2 — VAR estimation: current real-yields build

### Sample statistics (lambda=1 active canonical, 1920–2011, T=92)

All returns annualised (x100 for percent). cape in natural log units.
Stats are for `data/real_eh_lambda_scaling/var_dataset_lambda_1p00.csv`
(theta=1.0, active canonical). cape and y_1 are identical across lambdas;
spr and xb shift with lambda.

| Variable | Mean | Std | Notes |
|---|---|---|---|
| cape | -2.7274 | 0.4364 | -log(CAPE); more negative = more expensive |
| spr  | +0.7181% | 1.8322% | real yield spread y_10(lam) - y_1 |
| y_1  | +2.0226% | 2.9366% | ex ante real short rate |
| xr   | +4.8256% | 19.3497% | real excess stock return |
| xb   | +0.6143% | 6.3485% | real excess bond return |

For lambda=0 (EH-coherent): spr mean=0%, sd=1.47%; xb mean≈-0.15%, sd=5.95%
(z_bar[xb] forced to 0; raw second moment of xb).

Run `python data/build_var_dataset_real_eh_lambda.py` for current sample
statistics across all lambdas.

### VAR coefficient structure (Phi_1, restricted)

The restriction zeros the xr and xb columns of Phi_1. The free columns are
cape, spr, y_1. Key return-equation loadings (Phi_21, 2x3):

    xr equation: Phi[xr, cape], Phi[xr, spr], Phi[xr, y_1]  — free
    xb equation: Phi[xb, cape], Phi[xb, spr], Phi[xb, y_1]  — free

For the restricted_eh case (lambda=0): the entire xb equation is zeroed
(z_bar[xb] = 0, Phi[xb,:] = 0, all loadings forced to zero).

Run `python data/build_var_dataset_real_eh_lambda.py` for full Phi tables and
diagnostics per lambda.

### Stationarity

max|eig(Phi_state)| (state 3x3 block): 0.9296 at lambda=1 on 1920-2011
sample (T=92). The state block eigenvalues are stable across lambda
values (the state predictors cape, spr, y_1 are observed identically;
only spr's loadings differ via the lambda-shifted spr column).

### CCV w8566 reference table (for comparison only)

CCV w8566 Table 2 Panel B, annual 1890–1998, unrestricted. This build
differs in sample (1920–2011), restriction (lagged-x zeroed), and variable
definitions (real vs nominal excess returns, cape vs dp). Direct comparison
of coefficient magnitudes is not meaningful.

| Dep | rtb | xr | xb | y_1 | dp | spr | R2 |
|---|---|---|---|---|---|---|---|
| rtb | 0.303 | -0.052 | 0.122 | 0.701 | -0.004 | -0.776 | 0.240 |
| xr | 0.116 | 0.075 | -0.091 | -0.074 | 0.131 | 1.291 | 0.050 |
| xb | 0.200 | 0.106 | -0.197 | -0.112 | 0.012 | 2.628 | 0.392 |

Bond in CCV is 20-year nominal; this build is 10-year real. Excess returns
are nominal in CCV, real in this build.

---

## Solver wiring summary

The solver reads from the precomputed `PrecomputeJax` struct:

| Quantity | Source | Shape | Notes |
|---|---|---|---|
| `log_R_bill` | `state_grid[i_s, y_1_idx]` | scalar | ex ante real rate; deterministic |
| `const_r` | `model.Phi_0_ret` | (2,) | xr, xb intercepts |
| `A_r` | `model.Phi_21` | (2,3) | state-to-return loadings |
| `M_v_nodes` | `v_nodes @ model.M.T` | (n_state_quad, 2) | return mean shift per state innov |
| `sigma2_xr` | `model.Sigma_rr[0,0]` | scalar | from unconditional Sigma_rr |
| `sigma2_xb` | `model.Sigma_rr[1,1]` | scalar | from unconditional Sigma_rr |
| `sigma_xrxb` | `model.Sigma_rr[0,1]` | scalar | from unconditional Sigma_rr |
| `y_1_idx` | `model.y_1_index_in_state = 2` | int | index of y_1 in (cape,spr,y_1) |

Conditional expected excess returns per state-innovation quadrature node:

    mu_xs = const_r[xr] + A_r[xr, :] @ s_i + M[xr, :] @ v_node
    mu_xb = const_r[xb] + A_r[xb, :] @ s_i + M[xb, :] @ v_node

Return scenarios (per return-residual quadrature node):

    log_x_s = mu_xs + ret_node[xr_pos]
    log_x_b = mu_xb + ret_node[xb_pos]

These scenarios are the inputs to _ccv_log_return_and_grad().

### Residual covariance (Sigma_rr) at lambda=1

Active canonical (theta=1, lambda=1, restricted estimator, 1920-2011):

| Quantity | Value |
|---|---|
| sigma_xr | 18.67% |
| sigma_xb |  6.02% |
| corr(v_xr, v_xb) | +0.081 |
| corr(v_spr + v_y1, v_xb) | -0.989 |

The last row says bond return innovations are driven almost entirely by
long-yield innovations: v_xb is nearly collinear with -(v_spr + v_y1)
because xb_{t+1} ≈ -(D-1) * d_y_10 and d_y_10 = d_spr + d_y_1 by
construction. This near-singularity is preserved by the partitioned VAR
(it appears in the residual correlation of the full Omega, not the
return-block conditional Sigma_r_cond).

For lambda=0 (restricted_eh): sigma_xr=18.67%, sigma_xb=5.98%,
corr(v_xr, v_xb)=-0.032, corr(v_spr + v_y1, v_xb)=-0.987.

---

*End of document. Version: 2026-05-11.*
