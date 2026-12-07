# LIFECYCLE PORTFOLIO CHOICE MODEL -- FULL CONTEXT DOCUMENT

## State-Return Separation Architecture with Stocks, Long Real Bonds, and Bills

---

## 0. Executive Summary

This document specifies the complete design of a lifecycle portfolio choice model with
three assets (stocks, real bonds, real bills) and VAR(1) return dynamics. The model separates
the VAR state vector into **state variables** (discretized on the DP grid) and **returns**
(integrated out using their conditional distribution given the state transition).

The implementation lives in the `lifecycle/` package:

- `model.py` -- immutable economic model objects plus stateless utility, bequest, tax,
  and income helpers
- `var.py` -- VAR estimation, state/return partitioning, and hardcoded fallback
  parameter builders
- `discretization.py` -- income-process quadrature and state-grid construction
- `mortality.py` -- calibration of age- and earnings-dependent
  survival probabilities
- `precompute.py` -- `build_model()` factory and `Precompute` container for all
  discretized arrays consumed by the solver
- `solver.py` -- JAX backward induction solver (EGM + 2D Newton, unconstrained)
- `inf_horizon_solver.py` -- infinite-horizon benchmark on the same return system
- `simulation.py` -- forward simulation of household panels from a solved policy
- `policy_io.py` -- policy bundle save/load (`saved_runs/<name>/`)
- `bootstrap/` -- block-bootstrap inference for the VAR

A solve follows this sequence (see `runs/lifecycle_full.py` for the production script):

1. Build the VAR system for a term-premium intensity λ via
   `configs._canonical.prepare_canonical_predictability_system(term_premium_theta=λ)`.
2. Combine the baseline economic calibration and VAR configuration via
   `precompute.build_model()`.
3. Call `precompute.build_precompute(model, DiscretizationConfig(...))` to create
   grids, transitions, lookup tables, and survival probabilities.
4. Solve the lifecycle problem with
   `solver.run_lifecycle_solver(model, pc, solver_config=SolverConfig())`.
5. Simulate households with `simulation.simulate_lifecycle(...)` and save the bundle
   with `policy_io.save_policy_bundle(...)`.

The figure and table scripts in `figures/` read saved bundles; they never re-solve.

---

## 1. Economic Environment

### 1.1 Agent and Preferences

The agent lives from `start_age` (22) to `terminal_age` (99). They work
until `retire_age` (67) and receive Social Security pension thereafter.

Preferences are CRRA over consumption:

```
u(c) = c^(1-gamma) / (1-gamma)     for gamma != 1
u(c) = log(c)                       for gamma = 1
```

The agent discounts the future at rate `beta` and faces age- and income-dependent
survival probability `psi_{t,z}`. Upon death, they leave a bequest. Following the
luxury-bequest form of De Nardi (2004) with Catherine (2025) annuity normalisation,
the bequest is valued as the utility of spreading wealth W over b_bar years of
consumption via an annuity, plus a small shift `delta` that bounds marginal
utility at the bankruptcy boundary:

```
b(W, y_1, spr) = b_bar * (max(W,0) / A(y_1, spr) + delta)^(1-gamma) / (1-gamma)

where:
  C_bar      = max(W,0) / A(y_1, spr) + delta     shifted flow-equivalent consumption
  A(y_1,spr) = sum_{k=1}^{b_bar} (1 + y(k))^{-k}  annuity factor
  y(k)       = y_1 + spr * (k-1) / (b_bar-1)      interpolated yield
  b_bar      = 10                                  bequest horizon in years
  delta      = DELTA_BEQUEST                       luxury shift (lifecycle/model.py)
```

The shift `delta` removes the bankruptcy-boundary discontinuity in the unshifted
CRRA-with-clamp specification: marginal bequest utility is capped at
`mu_max = b_bar * delta^{-gamma} / A` rather than diverging as W -> 0+. The
unshifted form is recovered as `delta -> 0` pointwise on `W > 0`. The
realised estate clamp `max(W,0)` is preserved — bankrupt heirs inherit zero
estate; the shift only changes the agent's preferences, not the realised
estate at death.

The annuity factor A prices a 10-year consumption stream using a linearly
interpolated term structure between the 1-year yield y_1 and the bequest-horizon
yield y_bar = y_1 + spr. Under the active baseline, b_bar=10 and spr is the
Shiller RLONG 10-year real spread. Uses discrete compounding (1+y)^{-k} to
match the codebase convention.

**Calibration:** `gamma = 5`, `beta = 0.96`, `b_bar = 10`, `delta = DELTA_BEQUEST` (module-level constant = 0.005; the canonical solver overrides this to 0.0 via `CANONICAL_SOLVER.delta_bequest=0.0`).

### 1.1b Earnings-Dependent Mortality

Survival probabilities are both age- and income-dependent, following Catherine (2025,
eq. 35). The mortality rate for an agent at age `t` with persistent income state `z_i` is:

```
m(age_t, z_i) = min( chi(z_i) * m_baseline(age_t),  1 )
psi(age_t, z_i) = 1 - m(age_t, z_i)
```

where:
- `m_baseline(age)` is the gender-averaged death probability from the SSA 2017 Period
  Life Table (2020 Trustees Report). Source: https://www.ssa.gov/oact/STATS/table4c6.html
- `chi(z_i)` is an income-specific mortality scaling factor calibrated to match
  life-expectancy targets from Chetty et al. (2016, JAMA)

**Calibration procedure:**

1. Map each z-grid point to an income percentile via `Phi(z / sigma_z)`, where
   `sigma_z = sqrt(Var(eta) / (1 - rho^2))` is the unconditional std of `z`
2. Look up the target expected age at death from Chetty et al. (2016) at that
   percentile (race-adjusted, gender-averaged, pooled 2001-2014)
3. Solve for `chi(z_i)` via Brent root-finding such that the implied life
   expectancy at age 40 matches the Chetty target

**Storage:** `survival_probs_2d` has shape `(n_age, n_z)` and lives in the
`Precompute` object (not the model NamedTuple), because it depends on `z_grid`
which is a discretization choice. It is computed during `Precompute.__init__()`.

**How psi enters the solver:** In the main backward induction loop, a vector
`psi = survival_probs_2d[t, :]` of shape `(n_z,)` is extracted per age and
passed to the step functions as `psi_vec`. Inside each step function, the
`for z_i in range(n_z):` loop extracts the scalar `psi = psi_vec[z_i]` before
calling the Newton portfolio solver. The FOC functions receive scalar `psi` and
are unchanged -- they compute `prob_death = 1 - psi` for the bequest branch and
weight `psi * mu_alive` for the alive branch, exactly as before but now with a
z-dependent value.

**Bequest hoist compatibility:** The bequest hoist optimization (Section 6.2) remains
valid. Within each FOC function call, `psi` is scalar (fixed for that `z_i`), so
`prob_death` is constant across the `(j_z, i_e)` inner loops. The bequest contribution
is still accumulated once per `j_s`, not per `(j_z, i_e)`.

**Implementation:** See `mortality.py` for the calibration module.
Key function: `calibrate_earnings_dependent_mortality(start_age, terminal_age, z_grid,
rho, pz, mu_eta1, sigma_eta1, mu_eta2, sigma_eta2)` returns `(survival_probs_2d,
chi_vec, diagnostics)`.

### 1.2 Three Assets

| Asset | Return | Risk | Role |
|-------|--------|------|------|
| Real bills | `R_bill = exp(y_1)` | Riskless conditional on state | Numeraire / safe asset |
| Stocks | `R_stock = exp(y_1 + xr)` | Risky excess return | Equity exposure |
| Real bonds | `R_bond = exp(y_1 + xb)` | Risky excess return | Duration exposure |

The current real-yields baseline has no separate `rtb` return variable. The
one-year real bill yield `y_1,t` is a state variable and is the known real bill
return from `t` to `t+1`. Stock and bond risks enter through the two excess
return variables `xr` and `xb`.

**Recovery identities:** `R_bill = exp(y_1)`, `R_stock = exp(y_1 + xr)`,
`R_bond = exp(y_1 + xb)`. The return quadrature integrates over the joint
two-dimensional excess-return shock `(xr, xb)`.

The agent chooses portfolio weights `(alpha_stock, alpha_bond)` with the remainder
`alpha_bill = 1 - alpha_stock - alpha_bond` invested in bills.

**Portfolio constraints:**
```
alpha_stock >= 0
alpha_bond  >= 0
alpha_stock + alpha_bond <= 1     (alpha_bill >= 0, no borrowing)
```

### 1.3 Timing Convention

```
Start of period t:
  - Agent observes state (W_t, s_t, z_t)
  - s_t = (cape_t, spr_t, y_1_t) -- observable financial states
  - Agent chooses consumption c_t and portfolio (alpha_stock, alpha_bond)
  - Savings: a_t = W_t - c_t

Between t and t+1:
  - State innovation v^s_{t+1} drawn; next state s_{t+1} = Phi_0_state + Phi_11 @ s_t + v^s
  - Returns realized: xr_{t+1}, xb_{t+1}
    conditional on (s_t, v^s): (xr,xb) ~ N(mu_r, Sigma_r_cond)
    where mu_r = Phi_0_ret + Phi_21 @ s_t + M @ v^s
    and log_R_bill_{t+1} = y_1,t
  - Income realized: Y_{t+1} depends on age (see below)
  - Portfolio gross real return:
      R_port = alpha_s * exp(y_1+xr) + alpha_b * exp(y_1+xb) + alpha_bill * exp(y_1)

Start of period t+1:
  - Cash-on-hand: W_{t+1} = a_t * R_port + Y_{t+1}

Income timing at the working-retirement boundary:
  - Working ages (age_t < retire_age):
      z transitions continuously: z_{t+1} = rho * z_t + eta_{t+1}
      where eta is drawn from the mixture-normal distribution.
      Transitory shock eps drawn from quadrature nodes.
      Y_{t+1} = disposable_income(exp(f(age_{t+1}) + z_{t+1} + eps_{t+1}))
      where f(age) = b0 + b1*age + b2*age^2/10 + b3*age^3/100
  - Last working year (age_t = retire_age - 1 = 66):
      z transitions one last time; the realized z_{t+1} determines pension
      for all subsequent periods. The next-period income Y_{t+1} is the
      first pension payment, computed at the realized z_{t+1}; no transitory
      shock is drawn on this transition.
  - Retirement (age_t >= retire_age):
      z is frozen (no transitions, no transitory shocks).
      Y_{t+1} = pension(z), where z is the state carried from retirement entry.
  - Consequence: last labor income paycheck enters cash-on-hand at age
    retire_age - 1 (= 66); first pension payment enters cash-on-hand at
    age retire_age (= 67).

  Treatment of z differs between solver and simulation:
  - Solver: z is discrete (n_z grid points). E[V(z')] is computed via
    a Judd (1998) quadrature built directly on the mixture-normal eta
    density (n_eta total nodes, polynomial exactness 2*n_eta - 1), with
    linear interpolation of policies at off-grid z' values.
  - Simulation: z is continuous (float64). Each period draws a continuous
    eta from the mixture, computes z' = rho*z + eta (clamped to grid
    bounds), and interpolates policies at the continuous z' value.
    Working-age disposable income is computed directly from continuous z
    via the progressive tax schedule (no interpolation in the nonlinear
    tax function). Retirement pension is read by linear interpolation of
    the precomputed `pension_at_z_grid` table at the continuous z.
```

### 1.4 Labor Income Process

Follows Guvenen et al. (2022) / Catherine (2025, Appendix E.1) with mixture-normal innovations:

```
log(Y_{t,gross}) = f(age_t) + z_t + eps_t

where:
  f(age) = b0 + b1*age + b2*age^2/10 + b3*age^3/100       (Catherine 2025 cubic)
  z_{t+1} = rho * z_t + eta_{t+1}
  eta_t ~ pz * N(mu_eta1, sigma_eta1^2) + (1-pz) * N(mu_eta2, sigma_eta2^2)
  eps_t ~ pe * N(mu_eps1, sigma_eps1^2) + (1-pe) * N(mu_eps2, sigma_eps2^2)

Calibration (Guvenen et al. 2022):
  rho = 0.991,  pz = 0.176
  mu_eta1 = -0.524,  sigma_eta1 = 0.113
  mu_eta2 = -(pz/(1-pz))*mu_eta1  (zero-mean condition)
  sigma_eta2 = 0.046
  pe = 0.044,  mu_eps1 = 0.134,  sigma_eps1 = 0.762,  sigma_eps2 = 0.055
  b0 = -6.142,  b1 = 0.3040,  b2 = -0.051,  b3 = 0.002586
```

After-tax income uses a post-TCJA progressive tax schedule (7 brackets: 10%, 12%,
22%, 24%, 32%, 35%, 37%). The income process is independent of the VAR.

**Retirement income (Social Security pension):** At `retire_age` (67), the
persistent state `z` freezes and the agent receives a Social Security pension
that follows the U.S. SSA Primary Insurance Amount (PIA) formula as in
Catherine (2025), Section 3.4, eqs. (17)--(20). The pension is constant in
levels for the rest of life (no further indexation in model units).

The benefit is a piecewise-linear function of **AIME** (Average Indexed
Monthly/Yearly Earnings), *not* of `exp(z)` directly. AIME is the career
average of total income, capped at the SSA taxable maximum of `2.5 * L_bar`
(where the wage index `L_bar = 1` in model units):

```
AIYE_it = L_bar_t * sum_{s=t0}^{t} min{ L_tilde_is, 2.5 }  (Catherine eq. 20)
L_tilde_is = L_is / L_bar_s
```

In our model gross income is `exp(f(age) + z + eps)` where `f(age)` is the
deterministic age-earnings profile and `eps` averages to zero. With a stationary
wage index, AIME for a worker at persistent state `z` is approximated by

```
AIME(z) = min( exp(z) * avg_det , 2.5 )
avg_det  = mean_{age in [start_age, retire_age)} exp(f(age))
f(age)   = b0 + b1*age + b2*age^2/10 + b3*age^3/100
```

With the calibrated `(b0, b1, b2, b3)`, `avg_det ~ 0.5069`, so the median
worker (`z = 0`) has AIME ~ 0.507 -- *not* 1.0. Multiplying by `avg_det`
converts the persistent component to a career-average level; the 2.5 cap
makes the benefit side consistent with the payroll-tax cap already used in
`disposable_income_working` (`payroll_tax = 0.106 * min(y, 2.5)`).

The PIA formula (Catherine eq. 19) applies SSA-style bend points and
replacement rates to AIME:

```
            { r1 * AIME                                              if AIME <= b1
PIA(AIME) = { r1*b1 + r2*(AIME - b1)                                if b1 < AIME <= b2
            { r1*b1 + r2*(b2-b1) + r3*(AIME - b2)                   if AIME > b2

bend points: b1 = 0.21,  b2 = 1.25
rates:       r1 = 0.90,  r2 = 0.32,  r3 = 0.15
```

The gross PIA is then taxed by the same 7-bracket progressive income-tax
schedule used for labor income, yielding `pension_after_tax(z)`. Because
`avg_det` and the bend points do not depend on age, the precomputed table
`pension_after_tax` of shape `(n_age, n_z)` is just the `(n_z,)` vector
tiled across all ages.

Resulting calibration (n_z = 11 grid):

| z          | AIME            | pension after-tax |
|------------|-----------------|-------------------|
| `z = 0`    | 0.507           | ~ 0.254           |
| `z ~ 1.12` | 1.554           | ~ 0.503           |
| `z >= 1.6` | 2.5 (cap binds) | ~ 0.628           |

This gives a replacement rate of ~ 63% relative to career-average after-tax
income at `z = 0`, and a much smaller cross-sectional dispersion than an
uncapped `exp(z)`-based scheme would produce.

**Timing.** The last `z` transition occurs between `retire_age - 1` and
`retire_age` (age 66 -> 67); the realized `z` at 67 determines the pension
for all subsequent periods. The work-to-retirement boundary at age 66 is
solved by a dedicated boundary kernel that supplies pension at the
realized `z_{t+1}` as the next-period income; the retirement solver
handles ages 67 onward.

**Implementation:**
- `compute_pension_after_tax(z_grid, avg_det)` in `model.py` -- applies the
  AIME cap, the PIA piecewise formula, and the income-tax schedule.
- `_precompute_pension(self)` in `precompute.py` -- computes `avg_det` from
  the model's `(b0, b1, b2, b3)` over `[start_age, retire_age)` and tiles
  `compute_pension_after_tax(z_grid, avg_det)` across ages into
  `pension_after_tax` of shape `(n_age, n_z)`.

---

## 2. The VAR System and State-Return Separation

### 2.1 Full VAR(1) Specification

The financial VAR has 5 variables at **annual frequency**:

```
z_t = [cape_t, spr_t, y_1_t, xr_t, xb_t]

Variable ordering:
  Index 0: cape   -- log earnings yield, -log(Shiller CAPE)
  Index 1: spr    -- real 10-year spread, y_10_real - y_1
  Index 2: y_1    -- one-year real log bill yield/return
  Index 3: xr     -- stock excess log return
  Index 4: xb     -- 10-year real bond excess log return
```

Dynamics:
```
z_{t+1} = c + Phi @ z_t + eps_{t+1}

where:
  c = (I - Phi) @ z_bar     intercept (5,)
  Phi                        transition matrix (5,5)
  eps_{t+1} ~ N(0, Omega)   innovation covariance (5,5)
  z_bar                      unconditional means (5,)
```

**Estimation:** The VAR is estimated using the CCV (2003) constrained estimator
directly at **annual frequency** (T=92 observations, 1920--2011) from
`data/var_dataset.csv`. The restriction is that only lagged state variables enter
each equation -- lagged return columns of Phi are zero by construction.

**CCV constrained estimator:**
1. Pin z_bar = sample mean of the full dataset.
2. Demean: z_tilde_t = z_t - z_bar.
3. Regress z_tilde_{t+1} on z_tilde_t **without intercept**, using only
   state columns as regressors.
4. Recover const = (I - Phi) @ z_bar.

This guarantees `(I - Phi)^{-1} @ const = z_bar = sample_mean` **exactly**,
eliminating grid-centering drift.

**Data construction:** Real yields use static full-sample AR(1) inflation
expectations fit on Shiller December-over-December CPI inflation. January `t`
states use December `t-1` information. The one-year bill subtracts the AR(1)
one-year forecast and Shiller RLONG subtracts the same AR(1)'s average 10-year
forecast. Bond returns use the Campbell-Lo-MacKinlay constant-duration
approximation on the constructed 10-year real yield. See
`data/build_var_dataset_ar1_10y.py` and `docs/RETURNS.md`.

Note: ages 22-99 gives 78 annual periods.

### 2.2 Partition into State Variables and Returns

We partition the 5-variable system into:

```
State variables: s_t = (cape_t, spr_t, y_1_t)   indices [0, 1, 2]
Returns:         r_t = (xr_t, xb_t)             indices [3, 4]
```

**Key design choices:**
- **Real bill anchor.** `y_1` is the real one-year log yield and equals the
  deterministic bill return from `t` to `t+1`.
- **Excess-return block only.** The return block contains `xr` and `xb`; there is
  no separate `rtb` return dimension.
- **`spr = y_10_real - y_1`** rather than `y_10_real` directly: more orthogonal
  to the level, better-conditioned estimation, and a more efficient grid.
- **`cape = -log(CAPE)`** is the equity valuation predictor.
- **10-year real bond exposure** is constructed from Shiller RLONG after
  AR(1)-matched inflation-expectation subtraction.

**Key restriction:** Lagged returns do not predict anything (imposed by estimation):

```
Full Phi partitioned by (state, return) blocks:

        | Phi_11  Phi_12 |     Phi_11: (3,3) state -> state
Phi =   | Phi_21  Phi_22 |     Phi_21: (2,3) state -> returns
                                Phi_12: (3,2) returns -> state   [= 0 by restriction]
                                Phi_22: (2,2) returns -> returns  [= 0 by restriction]
```

With this restriction:

```
State dynamics:    s_{t+1} = Phi_0_state + Phi_11 @ s_t + v^s_{t+1}
Return equations:  r_{t+1} = Phi_0_ret   + Phi_21 @ s_t + v^r_{t+1}
```

### 2.3 Innovation Covariance Partition

```
         | Sigma_ss  Sigma_sr |     Sigma_ss: (3,3)  state-state
Omega =  | Sigma_rs  Sigma_rr |     Sigma_rr: (2,2)  return-return
                                    Sigma_rs: (2,3)  return-state cross
```

Extracted as:
```python
Sigma_ss = Omega[np.ix_(state_idx, state_idx)]   # (3,3)
Sigma_rr = Omega[np.ix_(ret_idx,   ret_idx)]     # (2,2)
Sigma_rs = Omega[np.ix_(ret_idx,   state_idx)]   # (2,3)
```

### 2.4 Conditional Return Distribution

The return innovation decomposes as:

```
v^r = M @ v^s + eps,     eps ~ N(0, Sigma_r_cond) independent of v^s

where:
  M = Sigma_rs @ inv(Sigma_ss)                    (2,3) conditioning matrix
  Sigma_r_cond = Sigma_rr - M @ Sigma_sr          (2,2) residual covariance
```

**Conditioning on the state innovation v^s** (used by the solver):

```
E[r_{t+1} | s_t, v^s_{t+1}] = Phi_0_ret + Phi_21 @ s_t + M @ v^s_{t+1}
                              = const_r  + A_r @ s_t    + M @ v^s_{t+1}
Var[r_{t+1} | s_t, v^s_{t+1}] = Sigma_r_cond   (constant)
```

where `const_r = Phi_0_ret` and `A_r = Phi_21`.

**Equivalently, conditioning on the next state s_{t+1}** (used for precomputed mu_r):

```
E[r_{t+1} | s_t=i, s_{t+1}=j] = Phi_0_ret + Phi_21 @ s_i + M @ (s_j - Phi_0_state - Phi_11 @ s_i)

Rearranged:
mu_r[i,j] = (Phi_0_ret - M @ Phi_0_state) + (Phi_21 - M @ Phi_11) @ s_i + M @ s_j
           = const + A @ s_i + M @ s_j
```

**Consistency check:** Averaging over v^s gives the regression prediction:
```
E_{v^s}[mu_r] = Phi_0_ret + Phi_21 @ s_i     for each i
```

**Key values (annual parameters):**
```
M[xb, y_1]  = -6.96    (100bp state innovation in y_1 -> -7.0pp xb)
M[xb, spr]  = -6.83    (100bp state innovation in spr -> -6.8pp xb)
M[xr, cape] = -0.94    (state innovation covariance with stock returns)
```

### 2.5 Residual Return Variance and 3D Return Quadrature

The conditional distribution of returns given a state innovation is:

```
(xr, xb) | (s_t, v^s) ~ N(mu_r, Sigma_r_cond)

Sigma_r_cond = Sigma_rr - M @ Sigma_rs'     (2,2) constant matrix
```

The solver integrates over return residuals using tensor-product Gauss-Hermite
quadrature on `Sigma_r_cond` (2x2). With K nodes per dimension, this produces
K^2 joint residual-return nodes. At K=2, that's 4 nodes.

Gross real returns at each return quadrature node k_r:

```
R_bill       = exp(y_1)
R_stock[k_r] = R_bill * exp(mu_xr + ret_nodes[k_r, 0])
R_bond[k_r]  = R_bill * exp(mu_xb + ret_nodes[k_r, 1])
```

**Critical invariant:** all three returns for a single period use the SAME
return quadrature node k_r -- they are components of one joint draw.

`Sigma_r_cond` is stored on the model object and used directly by the
return-quadrature constructor.

### 2.6 The `partition_var()` Function

```python
def partition_var(Phi_full, Omega_full, z_bar, state_idx, ret_idx,
                  variable_names=None, verbose=True):
    """
    Partition a full VAR(1) into state sub-VAR and return equations.

    Parameters:
        Phi_full:        (5, 5) full transition matrix (annual)
        Omega_full:      (5, 5) full innovation covariance (annual)
        z_bar:           (5,) unconditional means (sample means, CCV convention)
        state_idx:       [0, 1, 2]  (cape, spr, y_1)
        ret_idx:         [3, 4]     (xr, xb)
        variable_names:  optional list of names for diagnostics

    Returns: dict with keys:
        Phi_0_state, Phi_11, Phi_0_ret, Phi_21
        Sigma_ss, Sigma_rr, Sigma_rs, M, Sigma_r_cond
        z_bar_state, z_bar_ret
        n_state, n_ret, state_names, ret_names
    """
```

---

## 3. Core Modules and Precomputation

This section is organized by **module responsibility** rather than notebook cell order.
`model.py` holds the immutable economic specification and stateless helpers; `var.py`,
`discretization.py`, and `mortality.py` generate calibrated inputs;
`precompute.py` assembles the solver-facing numerical objects; and `diagnostics.py`
provides reporting/debugging utilities around the core model.

### 3.1 model.py -- Immutable Model and Config Objects

```python
class LifecyclePortfolioModel(NamedTuple):
    """Model specification with generic state-return partition."""

    # === PREFERENCES ===
    # Note: utility functions are NOT fields. crra_u / crra_uprime /
    # crra_uprime_inv are module-level functions in model.py:273-283.
    beta: float               # Discount factor (0.96 annual)
    gamma: float              # CRRA risk aversion (5.0)

    # === BEQUEST (Catherine 2025) ===
    b_bar: int                # Bequest horizon in years (10)

    # === LIFECYCLE ===
    start_age: int            # 22
    retire_age: int           # 67
    terminal_age: int         # 99

    # === LABOR INCOME (Guvenen 2022 / Catherine 2025) ===
    b0, b1, b2, b3: float    # Age-earnings polynomial coefficients
    rho: float                # Persistent income AR(1) coefficient (0.991)
    pz: float                 # Mixture prob for persistent shock (0.176)
    mu_eta1, sigma_eta1: float
    mu_eta2, sigma_eta2: float   # mu_eta2 DERIVED: -(pz/(1-pz))*mu_eta1
    pe: float                 # Mixture prob for transitory shock (0.044)
    mu_eps1, sigma_eps1: float
    mu_eps2, sigma_eps2: float   # mu_eps2 DERIVED: -(pe/(1-pe))*mu_eps1

    # === PARTITIONED VAR STRUCTURE (annual parameters) ===
    n_state: int              # Number of state variables (3)
    n_ret: int                # Number of return variables (2)
    state_names: tuple        # ('cape', 'spr', 'y_1')
    ret_names: tuple          # ('xr', 'xb')

    z_bar_state: np.ndarray   # (3,) state unconditional means
    z_bar_ret: np.ndarray     # (2,) return unconditional means

    Phi_0_state: np.ndarray   # (3,) state intercepts
    Phi_11: np.ndarray        # (3, 3) state persistence
    Phi_0_ret: np.ndarray     # (2,) return intercepts
    Phi_21: np.ndarray        # (2, 3) state -> return loading

    Sigma_ss: np.ndarray      # (3, 3) state innovation covariance
    Sigma_rr: np.ndarray      # (2, 2) return innovation covariance
    Sigma_rs: np.ndarray      # (2, 3) return-state cross-covariance
    M: np.ndarray             # (2, 3) conditioning matrix = Sigma_rs @ Sigma_ss^{-1}
    Sigma_r_cond: np.ndarray  # (2, 2) residual return covariance

    y_1_index_in_state: int | None  # Index of y_1 within state vector (= 2)
    spr_index_in_state: int | None  # Index of spr within state vector (= 1)
    rtb_index_in_state: int | None  # None in the current model (no separate rtb axis)
    y_1_scalar_fallback: float | None  # Required iff y_1_index_in_state is None
    spr_scalar_fallback: float | None  # Required iff spr_index_in_state is None
```

Note: the `constrained` bool field was removed in the JAX rewrite. Portfolio constraints
(no short-selling) are now a design property of the solver, not a model field.
The JAX canonical solver is unconstrained (no simplex projection).

The refactor cleanly separates the **economic model** from the **numerical tuning**.
`LifecyclePortfolioModel` is immutable and reusable across discretizations; grid design
and Newton tuning are carried by separate configuration objects in `model.py`:

```python
disc_config = DiscretizationConfig(
    state_grid_sizes=(5, 5, 5),
    state_grid_mode="cholesky",    # "naive" | "lyapunov-axis" | "cholesky" (legacy alias: "principal")
    state_n_stds=2.0,              # scalar (broadcast) OR length-3 sequence for
                                   # per-axis half-width in standardized u-coords
                                   # (cholesky mode) or physical sigma_stat units
                                   # (lyapunov-axis mode). Per-axis added 2026-04-30.
    n_z=11,
    n_eps_nodes=5,
    n_ret_nodes_1d=2,   # int K -> uniform K^n_ret nodes; also accepts a
                        # tuple (K_xr, K_xb) for per-dimension refinement,
                        # giving prod(K_i) joint nodes
    n_state_quad_nodes=3,  # GH order per state dimension for state innovation quadrature
)

# NOTE: this is an ILLUSTRATIVE example showing field names. The production
# canonical values differ:
#   state_n_stds=(3.0, 3.0, 3.0)   (was 2.0; bumped per DISCRETIZED_VAR_FIDELITY_AUDIT)
#   n_eps_nodes=4                   (not 5)
#   n_ret_nodes_1d=(4, 4)           (not scalar 2; per-axis tuple for 16 joint nodes)
#   n_state_quad_nodes=(3, 3, 5)    (K-bump on y_1 axis for bond-return accuracy)
# See CANONICAL_DISC in configs/_canonical.py for the authoritative production values.

solver_config = SolverConfig(   # canonical values from CANONICAL_SOLVER
    tol=1e-6,
    max_iter=8000,
    init_alpha_s=0.85,
    init_alpha_b=0.44,
    use_line_search=True,
    delta_bequest=0.0,
    gather_precision="f32",
)
```

`DiscretizationConfig` owns wealth/savings grids, state-grid sizes, income-grid sizes,
and quadrature node counts. `SolverConfig` owns Newton tolerances,
iteration caps, initial guesses, dampening rules, feasibility floors, and EGM safety
constants.

### 3.2 model.py -- Bequest Utility Functions

```python
def annuity_factor(y_1, spr, b_bar):
    """
    Annuity factor with linearly interpolated term structure.

    A = sum_{k=1}^{b_bar} (1 + y(k))^{-k}
    where y(k) = y_1 + spr * (k-1) / (b_bar-1)

    Uses discrete compounding (1+y)^{-k}.
    """

def bequest_utility(W, A, gamma, b_bar, delta=DELTA_BEQUEST):
    """b(W) = b_bar * (max(W,0)/A + delta)^(1-gamma) / (1-gamma)"""

def bequest_marginal(W, A, gamma, b_bar, delta=DELTA_BEQUEST):
    """db/dW = b_bar * (W/A + delta)^(-gamma) / A   for W > 0; else 0"""

def bequest_marginal_inv(mu, A, gamma, b_bar, delta=DELTA_BEQUEST):
    """W = A * max((mu*A/b_bar)^(-1/gamma) - delta, 0); clamps at mu_max."""
```

### 3.3 model.py and discretization.py -- Helper Functions

```python
create_utility_functions(gamma)          # Returns u, u_prime, u_prime_inv
mixture_cdf(x, p, mu1, sigma1, mu2, sigma2)
disposable_income_working(y_gross)       # Progressive tax on labor income (model.py:394)
compute_pension_after_tax(z_grid, avg_det)  # SSA PIA on AIME = min(exp(z)*avg_det, 2.5)
```

### 3.4 var.py and precompute.py -- VAR Parameter Handling

The workflow from raw data to model:

```python
# Step 1: Estimate annual VAR from CSV (restricted, mean-pinned).
# The active canonical uses the EH-lambda dataset; resolve_var_csv_path()
# returns the correct path given TERM_PREMIUM_THETA and TERM_PREMIUM_DATASET.
from configs._canonical import resolve_var_csv_path
var_config, fit_details, data = build_real_full_var_config(
    csv_path=resolve_var_csv_path()   # e.g. "data/real_eh_lambda_scaling/var_dataset_lambda_1p00.csv"
)
# columns = ['cape', 'spr', 'y_1', 'xr', 'xb']
# state_indices = [0, 1, 2]    (cape, spr, y_1)
# return_indices = [3, 4]      (xr, xb)

# Step 2: Build model
base_config = build_base_config_legacy_defaults()
model = build_model(base_config, var_config)

# Step 3: Precompute
disc_config = DiscretizationConfig(
    state_grid_sizes=(5, 5, 5),
    n_z=11,
    n_eps_nodes=5,
)
pc = build_precompute(model, disc_config=disc_config)

# Step 4: Optional calibration report
diagnose_all_pre(model, pc)

# Step 5: Solve
C_mat, S_mat, B_mat, diagnostics = run_lifecycle_solver(
    model,
    pc,
    solver_config=SolverConfig(),
)
```

**Fallback hardcoded parameters** live in `var.py` as module-level arrays
(`_Z_BAR`, `_PHI`, `_OMEGA`). These are annual estimates from the 1920-2011
AR(1)-matched 10-year RLONG baseline.

**Key annual parameter values (active canonical: `data/real_eh_lambda_scaling/var_dataset_lambda_1p00.csv`):**

```
z_bar = [-2.72744, +0.00718, +0.02023, +0.04826, +0.00614]
        [ cape,     spr,      y_1,      xr,       xb      ]

Annual means: cape=-2.73  spr=0.72%  y_1=2.02%  xr=4.83%  xb=0.61%

Note: the hardcoded fallback (build_real_full_var_config_hardcoded(), same
1920-2011 sample but without EH-lambda adjustment) has xr mean = +5.18%.
The active lambda=1.00 dataset has xr mean = +4.83% due to the EH excess-
return decomposition applied to xb construction, which shifts xr slightly.

Annual Phi_11 diagonal (state persistence):
  cape: 0.876   spr: 0.662   y_1: 0.880

Phi_21 (return equations, 2x3):
         L.cape      L.spr       L.y_1
  xr    +0.108      +0.710      -1.029
  xb    -0.010      +1.505      +0.406

M[xb, y_1] = -6.96  (100bp state innovation in y_1 -> -7.0pp xb)
M[xb, spr] = -6.83  (100bp state innovation in spr -> -6.8pp xb)
```

### 3.5 discretization.py -- Discretization Functions

#### 3.5.1 Rouwenhorst Univariate

```python
def rouwenhorst_univariate(N, mu, rho, sigma):
    """
    Rouwenhorst method for AR(1): y_{t+1} = mu*(1-rho) + rho*y_t + sigma*eps
    Returns: (y_grid, Pi) where y_grid is (N,) and Pi is (N,N)
    """
```

#### 3.5.2 Rouwenhorst Kronecker Fallback

`_independence_rouwenhorst_pi(N_vec, Phi, Sigma_innov)` builds a
Kronecker-product Rouwenhorst transition using only `diag(Phi)` per marginal
(off-diagonal cross-persistence is ignored). It is internal to
`discretization.py` and is invoked inside `build_state_grid` to produce the
fallback `Pi_state` array. The solver does not use this transition matrix at
runtime -- it uses Gauss-Hermite quadrature on the joint state innovation,
which handles the full covariance structure.

#### 3.5.2a build_state_grid (production entry point)

```python
build_state_grid(N_vec, mu_intercept, Phi, Sigma_innov, n_stds=3.0, mode="cholesky")
    # Mode-aware financial-state interpolation grid. Returns a dict with
    # state_grid (joint physical-state lattice), state_bracket_grids
    # (per-axis interpolation grids in standardized u-coords for cholesky
    # mode, or physical coords for lyapunov-axis), state_indices (multi-index
    # into marginals), bracket_shift (mu_s in cholesky, zero elsewhere),
    # bracket_L_inv (Cholesky inverse in cholesky mode, identity elsewhere),
    # Pi_state, stationary_probs. The legacy alias mode="principal" is
    # accepted and normalised to "cholesky".
    #
    # n_stds accepts a scalar (broadcast across axes) OR a length-3 sequence
    # for per-axis half-widths.
    # - cholesky mode: n_stds[d] is the half-width of Cholesky direction d
    #   in standardized u-coords. Cholesky directions mix physical state
    #   variables; under the default ordering (cape, spr, y_1):
    #     L[:, 0] is mostly the valuation/cape direction
    #     L[:, 1] is mostly the spread direction
    #     L[:, 2] is mostly the y_1 direction, with residual covariance coupling
    #   So n_stds[0] is the valuation knob, n_stds[1] is the spread knob;
    #   n_stds[2] only controls the leftover y_1 variance.  Variable order
    #   matters: the variable listed first gets the "pure" Cholesky column.
    # - lyapunov-axis mode: n_stds[d] is the half-width of physical axis d in
    #   stationary-sigma units (mu_s[d] +/- n_stds[d] * sigma_stat[d]).
    #   Per-axis n_stds maps directly to per-physical-variable control.
    # - naive mode: ignores n_stds (Rouwenhorst per-marginal).
```

This is the production entry point used by `Precompute`. The legacy
`rouwenhorst_multivariate` block above describes the `mode="naive"` fallback;
production runs use `mode="cholesky"` for joint covariance shape and
`state_bracket_*` artefacts that the solver and simulator consume directly.

#### 3.5.3 Income Process Discretization

```python
discretize_income_ar1_mixture(rho, p, mu1, sigma1, mu2, sigma2, N)
    # Tauchen-style Markov chain for persistent income z. Produces z_grid
    # and Pi_z. NOTE: Pi_z is retained for backward compatibility but is
    # NOT used by the solver or simulation for z-transitions. The solver
    # uses Judd-mixture quadrature (eta_nodes/weights); the simulation
    # draws continuous eta from the mixture distribution.

get_eps_quadrature_corrected(model, n_nodes)   # Judd 1998 mixture quadrature, zero-mean enforced
get_eta_quadrature_mixture(model, n_nodes)     # Judd 1998 mixture quadrature for eta
    # Both build an n-point Gauss rule directly on the mixture density
    # (Hankel-system orthogonal polynomial -> roots = nodes; Vandermonde
    # solve for weights). n_nodes is the TOTAL node count; polynomial
    # exactness against the mixture is 2*n_nodes - 1. Component 2's mean
    # is computed internally to enforce E[eta] = 0: mu_eta2_eff =
    # -(pz/(1-pz)) * mu_eta1. Helper _judd_mixture_quadrature() in
    # discretization.py:338.
```

### 3.6 precompute.py -- Precompute Class

```python
class Precompute:
    """
    Precompute grids, transitions, and lookup tables.

    Grid-size choice (state_grid_sizes) controls accuracy vs. speed:
      [5, 5, 5] = 125 states  -- fast, coarser
      [7, 7, 7] = 343 states  -- good default for production
      [9, 9, 9] = 729 states  -- finer, check memory
    """
```

#### 3.6.1 Attributes

```python
# === GRIDS ===
wealth_grid:      (n_w,)          cash-on-hand interpolation grid [geometric]
s_grid:           (n_s,)          savings grid for EGM endogenous gridpoints
ages:             (n_age,)        integer ages from start_age to terminal_age

# === FINANCIAL STATE DISCRETIZATION ===
state_grid:       (N_state, 3)    joint state grid; row i = (cape, spr, y_1)
Pi_state:         (N_state, N_state)  transition matrix (retained, not used by solver)
state_grids:      list[3]         marginal 1-D grids for each state variable
state_indices:    (N_state, 3)    multi-index into marginal grids
N_state:          int             total joint states = prod(state_grid_sizes)

# === STATE INNOVATION QUADRATURE ===
v_nodes:          (K_s^3, 3)      state innovation Gauss-Hermite nodes
v_weights:        (K_s^3,)        tensor-product weights, sum to 1
n_state_quad:     int             total state quadrature nodes

# === CONDITIONAL RETURNS ===
mu_r:             (N_state, N_state, 2)
                  mu_r[i, j, 0] = E[xr | s_t=i, s_{t+1}=j]
                  mu_r[i, j, 1] = E[xb | s_t=i, s_{t+1}=j]
const_r:          (2,)            Phi_0_ret
A_r:              (2, 3)          Phi_21
M_v_nodes:        (K_s^3, 2)      v_nodes @ M.T (precomputed)
ret_nodes:        (n_ret_quad, 2) residual log-return shocks around mu_r
ret_weights:      (n_ret_quad,)   joint return quadrature weights; sum=1
exp_ret_stock:    (n_ret_quad,)   exp(ret_nodes[:, 0])
exp_ret_bond:     (n_ret_quad,)   exp(ret_nodes[:, 1])
                  n_ret_quad = prod(n_ret_nodes_1d).
                  Scalar K_r -> K_r^2. Tuple (K_xr, K_xb) -> K_xr*K_xb.

# === BEQUEST ===
annuity_factors:  (N_state,)      A(y_1, spr, b_bar) for each financial state
                  Computed from the y_1 and spr state columns

# === INCOME PROCESS ===
z_grid:           (n_z,)          persistent income states (log, mean-zero)
init_z_probs:     (n_z,)          P(z_0=z_grid[i]) under unconditional Gaussian; simulator init only
eps_nodes:        (n_eps,)        Judd-mixture nodes for transitory shock (n_eps = n_eps_nodes total)
eps_weights:      (n_eps,)        quadrature weights; sum=1, mean=0 enforced, all > 0
eta_nodes:        (n_eta,)        Judd-mixture nodes for persistent innovation eta (n_eta = n_eta_nodes total)
eta_weights:      (n_eta,)        quadrature weights; sum=1, mean=0 enforced, all > 0
dz:               float           uniform z_grid spacing
log_det_profile:  (n_age,)        deterministic age-earnings profile f(age)
avg_det:          float           mean(exp(f(age))) over working ages

# === LOOKUP TABLES ===
working_income:        (n_age, n_z, n_eps)             after-tax labor income at (t, z, eps) (simulation)
working_income_next:   (n_age, n_z, n_eta, n_eps)      next-period after-tax income at z' = rho*z + eta (solver FOC kernel)
pension_after_tax:     (n_age, n_z)                    after-tax Social Security benefit
survival_probs_2d:     (n_age, n_z)                    age- and earnings-dependent survival probabilities

# === DIMENSIONS ===
n_w, n_s, n_z, n_eps, n_age, N_state
```

#### 3.6.2 Conditional Return Mean Precomputation

```python
def _precompute_conditional_returns(model, state_grid):
    """
    mu_r[i, j, :] = E[r | s_t=i, s_{t+1}=j]

    Formula (rearranged for vectorized efficiency):
      mu_r[i,j] = const + A @ s_i + M @ s_j
      where  const = Phi_0_ret - M @ Phi_0_state
             A     = Phi_21    - M @ Phi_11
    """
    const  = model.Phi_0_ret - model.M @ model.Phi_0_state  # (2,)
    A      = model.Phi_21    - model.M @ model.Phi_11        # (2,3)
    term_i = state_grid @ A.T        # (N_state, 2)
    term_j = state_grid @ model.M.T  # (N_state, 2)
    mu_r = const[None,None,:] + term_i[:,None,:] + term_j[None,:,:]
    # Shape: (N_state, N_state, 2)
```

Memory: N_state=125 -> 0.37 MB. N_state=343 -> 2.8 MB.

#### 3.6.3 Bequest Annuity Factor Precomputation

```python
# y_1 and spr are looked up by name/index from the VAR config.
_y_1 = state_grid[:, model.y_1_index_in_state]
_spr = state_grid[:, model.spr_index_in_state]
self.annuity_factors = annuity_factor(_y_1, _spr, model.b_bar)
# (N_state,) -- one annuity factor per financial state
```

#### 3.6.4 Consistency Validation

```python
def _validate_state_quadrature(pc, verbose=True):
    """
    Verify: sum_k w_k * (const_r + A_r @ s_i + M @ v_k) == Phi_0_ret + Phi_21 @ s_i

    Uses the property that sum_k w_k * v_k = 0 (zero-mean quadrature).
    """
```

`build_precompute()` is also where `mortality.py` is invoked:
it calls `calibrate_earnings_dependent_mortality(...)` and stores the resulting
`survival_probs_2d` on the Precompute object, alongside the grids and income tables.

### 3.7 diagnostics.py -- Diagnostic Reports and Failure Analysis

`diagnostics.py` sits outside the production solver path and consumes an already-built
`model` + `pc` pair for inspection and debugging:

```python
diagnose_all_pre(model, pc)
```

This pre-solve report checks calibration consistency, income grids, VAR structure,
state-grid coverage, conditional-return moments, and approximate memory use before
launching the expensive backward induction.

For targeted debugging, `diagnostics.py` also exposes:

```python
diagnose_newton_failures_retirement(...)
```

This routine re-evaluates retirement FOCs over a chosen slice of the state space and
classifies why Newton calls fail. It imports low-level FOC routines from `solver.py`,
but keeping it in a separate module avoids mixing debugging logic into the main solver.

---

## 4. solver.py -- Backward Induction Solver

### 4.1 State Space and Policy Functions

Each period, the agent's state is `(W, i_s, i_z)`:

| Dimension | Variable | Grid | Size |
|-----------|----------|------|------|
| Wealth | W | `wealth_grid` (endogenous via EGM) | n_w (150) |
| Financial state | i_s | `state_grid` (Rouwenhorst on state sub-VAR) | N_state (125 or 343) |
| Persistent income | i_z | `z_grid` (mixture Rouwenhorst) | n_z (11) |

Policy functions stored as:

```python
C_mat[t, i_z, i_s, i_w]   # optimal consumption
S_mat[t, i_z, i_s, i_w]   # optimal stock weight (alpha_stock)
B_mat[t, i_z, i_s, i_w]   # optimal bond weight  (alpha_bond)
```

Shape: `(n_age, n_z, N_state, n_w)`

### 4.2 Bellman Equation

```
V(W, i_s, i_z, t) = max_{c, alpha_s, alpha_b}  u(c)
                     + beta * psi_{t,i_z}     * E[V(W', s', z', t+1)]
                     + beta * (1-psi_{t,i_z}) * b(a*R_port, annuity_factors[i_s])

where:
  a       = W - c                                    savings
  R_p     = CCV log-wealth portfolio return (see Section 4.4 for the
            log_R_bill / log_x_s / log_x_b decomposition with Jensen terms)
  W'      = a * R_p + Y'                             next-period cash-on-hand
  b(W, A) = b_bar * (max(W,0)/A + delta)^(1-gamma) / (1-gamma)   bequest utility (luxury shift; delta = DELTA_BEQUEST)
```

The expectation integrates over:
1. State innovation `v^s_k`: Gauss-Hermite quadrature with `v_weights[k_v]`.
   Next state `s_{t+1} = Phi_0_state + Phi_11 @ s_t + v_k` is generally off-grid;
   policies are trilinearly interpolated on the 3D state grid.
2. Return residual `eps_k`: Gauss-Hermite quadrature with `ret_weights[k_r]`.
   Joint draw from `N(0, Sigma_r_cond)`.
3. Persistent innovation `eta`: Judd-mixture quadrature with `eta_weights[k_eta]`.
   `z_next = rho * z_grid[i_z] + eta_nodes[k_eta]` is generally off-grid;
   policies are linearly interpolated between bracketing z-grid points.
4. Transitory shock `eps`: Judd-mixture quadrature, weighted by
   `eps_weights[i_eps]` (working age only)

### 4.3 Interpolation and Helper Functions

JAX implementations (all in solver.py, traced via `jax.jit`):

```python
def interp_1d_lin_extrap(x, x_grid, y_grid):   # solver.py:358
    """Linear interp on sorted grid; linear extrapolation beyond bounds."""

def interp_1d_lin_with_slope(x, x_grid, y_grid):  # solver.py:369
    """Returns (y, dy/dx) from one bracket — used for MPC."""

def bracket_uniform(z, z_lo, dz, n_z):          # solver.py:381
    """Bracket z in a uniform grid; returns (iz_lo, frac_z)."""

def bracket_state_jax(s, axis_grids, shift, L_inv):  # solver.py:410
    """Transform s to bracket coords for Cholesky-mode state grid."""
```

No `project_to_triangle`: the JAX solver is unconstrained (no simplex
projection). Portfolio Newton uses backtracking line search instead.

### 4.4 FOC and Jacobian -- Retirement

For a given savings level, current state, and candidate portfolio weights,
compute the FOC and Jacobian for the 2D Newton step.

The solver integrates over state innovations (outer loop) and return residuals
(inner loop). For each state innovation v_k:

```
s_next = Phi_0_state + Phi_11 @ s_i + v_k    (trilinearly interpolated)
mu_r   = const_r + A_r @ s_i + M_v_nodes[k_v]  (conditional return mean)
```

For each return residual node k_r, the CCV log-wealth portfolio return is
assembled from a deterministic real bill yield, an excess stock log-return,
and an excess bond log-return (see `_ccv_log_return_and_grad`, solver.py:902;
`_build_step_log_returns`, solver.py:963):

```
log_R_bill = state_grid[i_s][y_1_idx]              deterministic; from current state
log_x_s    = mu_xs + ret_nodes[k_r, xr_pos]        excess stock log-return
log_x_b    = mu_xb + ret_nodes[k_r, xb_pos]        excess bond log-return
r_p        = log_R_bill + a_s*log_x_s + a_b*log_x_b
             + 0.5*(a_s*sigma2_xr + a_b*sigma2_xb)
             - 0.5*(a_s^2*sigma2_xr + 2*a_s*a_b*sigma_xrxb + a_b^2*sigma2_xb)
R_p        = exp(r_p)                              CCV log-wealth gross return
```
The Jensen-correction terms reproduce `E[exp(a_s*log_x_s + a_b*log_x_b)]`
analytically using the residual return covariance, leaving the quadrature to
integrate the residual shocks only.

**Annuity factor pricing:** The bequest annuity factor uses the **current** state's
yields (`annuity_factors[i_s]`), consistent with Catherine (2025, eq. 21-22)
where the annuity is priced at the time-t yield curve. The invested wealth
`a * R_port` varies by scenario through portfolio returns, but the annuity
pricing is fixed at the current state.

### 4.5 FOC and Jacobian -- Working Age

Same structure as retirement, with additional integration over income innovations.

**Judd-mixture quadrature over persistent innovations:** Instead of iterating
over discrete grid points weighted by `Pi_z[i_z, j_z]`, the inner loop iterates
over Judd-mixture quadrature nodes `eta_nodes[k_eta]` with weights `eta_weights[k_eta]`.
For each node, `z_next = rho * z_grid[z_idx] + eta_nodes[k_eta]` is computed and
bracketed on the z-grid. Consumption policy is interpolated **linearly** in z:
`c_next = (1 - frac_z) * c[iz_lo] + frac_z * c[iz_hi]` where `frac_z` is the
fractional position within `[z_grid[iz_lo], z_grid[iz_hi]]`. Wealth
interpolation is linear on `[iw, iw+1]`; the FOC Jacobian's `mpc` is the
finite-difference slope of the same bilinear interpolant — `(1 - frac_z) *
slope_zlo + frac_z * slope_zhi` where `slope_z* = (c[iz,iw+1] -
c[iz,iw]) / dw` — keeping `mpc` exactly consistent with `c_val`. Income is
**not** interpolated (see below).

**Income gathered from a precomputed table (no on-the-fly tax evaluation in
the hot loop):** The FOC kernel reads next-period disposable income from the
`working_income_next` lookup table (shape `(n_age, n_z, n_eta, n_eps)`), built
in `precompute._precompute_working_income_next`:

```
working_income_next[t, iz, k_eta, i_e]
    = disposable_income_working( exp( f(t+1) + rho*z_grid[iz] + eta_k + eps_j ) )
```

The progressive tax schedule (`disposable_income_working`, model.py:394) is
applied once at precompute time. The kernel then indexes
`working_income_next[t+1, z_idx, :, :]` to obtain a `(n_eta, n_eps)` block of
income realisations per Newton call. Linear z-interpolation is applied to
next-period CONSUMPTION (not income), with `frac_z` computed from
`z_next = rho*z + eta_k`.

**Bequest hoist optimization:** The bequest marginal utility (`mu_bequest`, `mup_bequest`)
depends only on the scenario `(k_v, k_r)` (through `w_inv = s_val * R_p`), not on
`(k_eta, i_e)`. Its contribution to all 6 accumulators (foc_s, foc_b, J_ss, J_bb, J_sb,
euler_sum) is accumulated once at the outer loop level, while the inner `(k_eta, i_e)`
loops handle only the alive (`psi * mu_alive`) part.

**Loop structure (after bequest hoist):**
```
gather income_block = working_income_next[t+1, z_idx, :, :]    # (n_eta, n_eps)
for k_v:                              # state innovation quadrature node
    compute s_next, bracket on 3D grid
    compute mu_r = base_mu_r + M_v_nodes[k_v]
    for k_r:                          # return residual quadrature node
        compute log_R_bill, log_x_s, log_x_b, R_port (CCV log-wealth)
        bequest accumulators += ...   # once per (k_v, k_r)
        for k_eta:                    # persistent innovation (mixture quadrature)
            z_next = rho * z + eta_nodes[k_eta]
            iz_lo, frac_z = bracket(z_next)       # for consumption policy only
            for i_e:                  # transitory shock
                income_next = income_block[k_eta, i_e]
                x_next      = s_val * R_port + income_next
                interpolate consumption at (iz_lo, frac_z, x_next)
                alive accumulators += ...
```

### 4.6 Newton Portfolio Solver

2D Newton-Raphson for optimal `(alpha_stock, alpha_bond)` — unconstrained (no
simplex projection). The portfolio FOC and Jacobian are computed by dedicated
functions and then consumed by the Newton + backtracking line search inside each
cell solver:

```python
def terminal_foc_jac_ccv(...)   # solver.py:927  — terminal age
def retirement_foc_jac_ccv(...) # solver.py:1099 — retirement ages
def working_foc_jac_ccv(...)    # solver.py:1205 — working ages
```

These functions return `(foc_vec, jac_mat)` for the 2-element system
`[dV/d alpha_s, dV/d alpha_b] = 0`. The Newton step is solved via a 2x2
linear system inside `_solve_retirement_at_cell` / `_solve_working_at_cell`.

#### 4.6.1 Relative Tolerance Scaling

All tolerance checks in the Newton solvers use **relative** rather than absolute
tolerances. The FOCs are sums of `c^{-gamma} * Rex_k` terms, so their natural
magnitude scales with marginal utility `c^{-gamma}`. With `gamma=5` and small
consumption, absolute FOC values can reach ~1e+9, making a fixed absolute
tolerance of 1e-7 impossible to achieve (canonical: `tol=1e-6`, see CANONICAL_SOLVER).

### 4.7 Terminal Condition

At the final age T (99), the agent consumes `c` and saves `a = W - c`.
Savings generate bequest utility only (no continuation value). The problem is:

```
V_T(W, s) = max_{c, alpha}  u(c) + beta * E[b(a * R_port, A(s))]
```

**Portfolio-consumption separation.** Because the bequest is CRRA in
terminal wealth `a * R_port`:

  b(a*R_port, A) = b_bar * (a*R_port/A)^{1-gamma} / (1-gamma)
                 = b_bar * A^{gamma-1} * a^{1-gamma} * R_port^{1-gamma} / (1-gamma)

the portfolio problem `min_{alpha} E[R_port^{1-gamma}]` (for gamma > 1)
is independent of savings `a` and consumption `c`. The portfolio is solved
once per financial state `i_s`, then consumption follows in closed form.

**Return construction.** For each financial state `i_s`, returns are built
using the same two-layer Gauss-Hermite quadrature as the retirement solver.
With the real bill as the risk-free asset, the bill return is deterministic given the current state
(no rtb return dimension); the return block has n_ret=2 (xr, xb) only:

```
base_mu_r  = const_r + A_r @ state_grid[i_s]   (2,) unconditional (xr, xb) mean
mu_r_k     = base_mu_r + M_v_nodes[k_v]          + M @ v^s innovation effect
log_R_bill = state_grid[i_s][y_1_idx]            deterministic from current state
log_x_s    = mu_r_k[xr_pos] + ret_nodes[k_r, xr_pos]    excess stock log-return
log_x_b    = mu_r_k[xb_pos] + ret_nodes[k_r, xb_pos]    excess bond log-return
```

where `M_v_nodes = v_nodes @ M.T` and `M = Sigma_rs @ inv(Sigma_ss)` (2x3).
This factored quadrature correctly reproduces: (i) the unconditional return
mean `Phi_0_ret + Phi_21 @ s_i`, (ii) the full return covariance `Omega_rr`,
and (iii) the state-return cross-covariance `Sigma_sr`.

**Terminal FOC (dropping constant `(1-gamma)` factor):**

```
FOC_k = sum_{k_v,k_r} w_v * w_r * R_port^{-gamma} * (R_k - R_bill) = 0
J_kl  = sum_{k_v,k_r} w_v * w_r * (-gamma) * R_port^{-gamma-1} * Rex_k * Rex_l
```

The Jacobian is negative definite for gamma > 1 (guaranteed by CRRA concavity
and R_port > 0), so Newton converges to the unique optimum.
No scipy dependency; the terminal solver uses the same unconstrained 2D Newton
with backtracking line search as the retirement solver.

**Euler sum.** The FOC loop also accumulates
`euler_sum = sum w * R_port^{1-gamma} = E[R_port^{1-gamma}]`, used in the
consumption formula below.

**Consumption formula.** Given the optimal portfolio with
`moment = E[R_port^{1-gamma}]`, the FOC for consumption gives:

```
c^{-gamma} = beta * b_bar * A^{gamma-1} * (W-c)^{-gamma} * moment

omega = b_bar * A^{gamma-1} * moment
ratio = (beta * omega)^{-1/gamma}
c     = W * ratio / (ratio + 1)
```

This is constant in `c/W` across wealth (CRRA homogeneity) and independent
of income state `z` (bequest depends only on financial state via `A(y_1, spr)`
and conditional return distribution).

**Implementation:**

| Function | Location | Role |
|----------|----------|------|
| `terminal_foc_jac_ccv` | solver.py:927 | FOC + Jacobian for terminal age portfolio Newton |
| `_solve_terminal_at_i_s` | solver.py:1480 | Per-cell EGM: calls `terminal_foc_jac_ccv`, recovers c via EGM |

### 4.8 Period Solvers

#### 4.8.1 Retirement Step

```python
def _solve_retirement_at_cell(    # solver.py:1532
    z_idx, i_s, c_next, pension_next_by_z, psi_per_z,
    ...):
    """Solve one (z, state) cell at a retirement age via EGM + 2D Newton.
    Called per cell; vmapped over (z_idx, i_s) by the outer loop."""
```

#### 4.8.2 Working Age Step

```python
def _solve_working_at_cell(       # solver.py:1604
    z_idx, i_s, c_next,
    ...):
    """Solve one (z, state) cell at a working age via EGM + 2D Newton.
    Called per cell; vmapped over (z_idx, i_s) by the outer loop."""
```

### 4.9 Master Solver

```python
def run_lifecycle_solver(model, pc, n_s_points=None, solver_config=None, verbose=1):
    """
    Main lifecycle solver using backward induction.

    Returns:
        C_mat, S_mat, B_mat: policy functions, shape (n_age, n_z, N_state, n_w)
        diagnostics: dict with per-age diagnostic arrays and aggregates
    """
```

If `solver_config` is omitted, the function instantiates `SolverConfig()` internally.

### 4.10 Solver Diagnostics System

The solver collects comprehensive diagnostics via arrays accumulated by the
per-cell JAX functions and aggregated in the outer loop.

#### 4.10.1 Newton Solver Return Values

The Newton kernel (`newton_2d_with_line_search`, solver.py:497; dispatches to
`_newton_fori` / `_newton_while`) returns:
`(alpha_s, alpha_b, euler_sum, exit_code, err_norm, n_iter, n_backtrack_max)`.

| Exit code | Constant | Meaning |
|-----------|----------|---------|
| 1 | EC_INTERIOR | Newton converged (err < tol * scale) |
| 2 | EC_NEWTON_FAIL | Newton hit max_iter without converging |
| 3 | EC_TINY_SAVINGS | s_val < 1e-6; trivial all-bills assignment |

`err_norm` is the final scaled FOC norm at exit.

#### 4.10.2 Output Layers

**Per-age table** (printed as each age completes):
```
 Age  Phase  Time  Newton%  alpha_s  alpha_b  a_bill  c/W    %int  %edge  %corn  mono
  79  RETIRE  2.1s  100.0%    0.115    0.528   0.357  0.189   53%    34%    13%     0
```

**Post-solve report:** Newton convergence, portfolio regime breakdown,
share ranges, EGM monotonicity, and policy sanity checks.

---

## 5. Summary of Data Structures

### 5.1 Key Arrays

| Array | Shape | Description |
|-------|-------|-------------|
| `state_grid` | (N_state, 3) | Joint state grid; row i = `(cape, spr, y_1)` |
| `v_nodes` | (K_s^3, 3) | State innovation quadrature nodes |
| `v_weights` | (K_s^3,) | State quadrature weights |
| `mu_r` | (N_state, N_state, 2) | Conditional return means `(xr, xb)` |
| `M_v_nodes` | (K_s^3, 2) | v_nodes @ M.T (precomputed) |
| `const_r` | (2,) | Phi_0_ret |
| `A_r` | (2, 3) | Phi_21 |
| `ret_nodes` | (n_ret_quad, 2) | Return residual quadrature nodes |
| `ret_weights` | (n_ret_quad,) | Return quadrature weights; sum=1 |
| `exp_ret_stock` | (n_ret_quad,) | exp(ret_nodes[:, 0]) |
| `exp_ret_bond` | (n_ret_quad,) | exp(ret_nodes[:, 1]) |
| `n_ret_quad` | scalar int | `prod(n_ret_nodes_1d)`; e.g. scalar K -> K^2 |
| `annuity_factors` | (N_state,) | A(y_1, spr, b_bar) annuity factor per state |
| `z_grid` | (n_z,) | Persistent income states |
| `eps_nodes/weights` | (n_eps,) | Judd-mixture for transitory shocks (n_eps = n_eps_nodes total) |
| `eta_nodes/weights` | (n_eta,) | Judd-mixture for persistent innovation eta (n_eta = n_eta_nodes total) |
| `log_det_profile` | (n_age,) | Deterministic age-earnings profile f(age) |
| `working_income` | (n_age, n_z, n_eps) | After-tax labor income (simulation only) |
| `working_income_next` | (n_age, n_z, n_eta, n_eps) | After-tax next-period income gathered by the FOC kernel |
| `pension_after_tax` | (n_age, n_z) | After-tax pension table |
| `survival_probs_2d` | (n_age, n_z) | Earnings-dependent survival probs |

### 5.2 Policy Function Shapes

| Array | Shape | Description |
|-------|-------|-------------|
| `C_mat` | (n_age, n_z, N_state, n_w) | Optimal consumption |
| `S_mat` | (n_age, n_z, N_state, n_w) | Optimal stock share |
| `B_mat` | (n_age, n_z, N_state, n_w) | Optimal real bond share |

### 5.3 VAR Variables

| Variable | Description | Units | Sample mean |
|----------|-------------|-------|-------------|
| `cape` | Log earnings yield: -log(CAPE) | log level | -2.73 |
| `spr` | Real 10y spread: y_10_real - y_1 | log-yield spread | +0.72% |
| `y_1` | 1-year real log bill yield/return | annual log return | +2.02% |
| `xr` | Stock excess log return | annual log excess | +4.83% |
| `xb` | 10-year real bond excess log return | annual log excess | +0.61% |

Note: xr mean is from the active canonical `data/real_eh_lambda_scaling/var_dataset_lambda_1p00.csv`.
The hardcoded fallback (same 1920-2011 sample, no EH-lambda adjustment) has xr mean = +5.18%.

---

## 6. Computational Notes

### 6.1 Inner Loop Cost

Per Newton evaluation, the inner loop iterates over:
- `n_state_quad` state innovation nodes (e.g. K_s=3 -> 27) times `n_ret_quad`
  return residual nodes (`prod(n_ret_nodes_1d)`; e.g. uniform K_r=2 -> 4)
- Working age: additionally times n_eta persistent innovation nodes times
  n_eps transitory nodes

| Config | Retirement | Working |
|--------|-----------|---------|
| K_s=3, K_r=2, n_eta=3, n_eps=5 (uniform) | 108 iters | 1,620 iters |
| K_s=3, K_r=3, n_eta=3, n_eps=5 | 243 iters | 3,645 iters |
| K_s=3, K_r=(3,9), n_eta=5, n_eps=5 | 729 iters | 18,225 iters |

(Income joint count under Judd-mixture is `n_eta_nodes × n_eps_nodes`
total — half the marginal and a quarter the joint of the previous
concatenated-GH rule at the same `n_*_nodes` settings.)

### 6.2 Bequest Hoist Optimization

In `working_foc_jac_ccv`, the bequest contribution to the FOC and Jacobian
depends only on the scenario `(k_v, k_r)` (through `sR_p = s_val * R_p`),
not on the income dimensions `(k_eta, i_e)`. The bequest terms are accumulated
once at the `(k_v, k_r)` level, while the inner `(k_eta, i_e)` loops handle only the
alive contribution (`psi * mu_alive`). This avoids redundant multiply-accumulates,
reducing inner-loop work by ~30%.

### 6.3 Parallelization

The per-cell functions `_solve_retirement_at_cell` and `_solve_working_at_cell`
are vmapped over `(z_idx, i_s)` by the outer loop. All quadrature arrays are
read-only and shared across cells.

### 6.4 Memory

| Array | N_state=125 | N_state=343 |
|-------|-------------|-------------|
| `mu_r` (N_state^2 x 3) | 0.37 MB | 2.8 MB |
| `C_mat` (78 x n_z x N_state x 150) | ~20 MB (n_z=11) | ~55 MB |
| Total policy (x3) | ~60 MB | ~165 MB |

### 6.5 JAX Compatibility

All JAX-traced functions receive JAX arrays or plain NumPy arrays (auto-converted
on entry). The Precompute object unpacks everything before passing to the JIT-compiled
cell solvers. All arrays are standard float64 unless gather_precision="f32" is set,
in which case the gather + multilinear interpolation runs in fp32 and casts back to
fp64 before FOC arithmetic.
