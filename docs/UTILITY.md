# UTILITY, MORTALITY, AND BEQUEST — VALIDATION DOCUMENT

**Purpose:** Consolidate the specification, implementation mapping, and validation
status of the three components of the agent's objective function: CRRA consumption
utility, earnings-dependent mortality, and bequest utility. This is the single
source of truth for anyone auditing or extending the utility side of the model.

**Code references:** `model.py` (CRRA functions, bequest functions, annuity factor),
`mortality.py` (SSA life table, Chetty targets, chi calibration, survival probs),
`precompute.py` (annuity_factors array, survival_probs_2d construction),
`solver.py` (FOC functions, terminal solver, EGM inversion).

---

## 0. Units and Context

The model works in units of the SSA Average Wage Index (AWI ≈ $54,100 in 2019).
See LABOUR.md Section 0 for full details on the unit convention.

All utility-related quantities are dimensionless transformations of consumption,
wealth, and returns already expressed in AWI units. CRRA utility `u(c)` maps
consumption (in AWI units) to utils. Bequest utility maps terminal wealth (in AWI
units) through an annuity factor to flow-equivalent consumption, then applies the
same CRRA kernel. Survival probabilities are unitless scalars ∈ [0, 1].

**Calibration:** γ = 5, β = 0.96, b̄ = 10. Source: Catherine (2025, Section 5.1); canonical γ from `configs/_canonical.py` line 114.

**Bellman equation:** The agent's objective at age t is:

```
V_t(W, s, z) = max_{c, α}  u(c) + β · E[ ψ_t(z) · V_{t+1}(W') + (1-ψ_t(z)) · b(a·R_p, A) ]
```

where ψ_t(z) = 1 - m(age_t, z) is the survival probability, W' = a·R_p + Y_{t+1}
is next-period cash-on-hand (savings × portfolio return + income), A is the
annuity factor at the current state, and b(·) is the bequest utility function.
β discounts both the alive and dead branches equally.

---

## 1. CRRA Consumption Utility

### 1.1 Theoretical Specification

Source: standard CRRA preferences, as in Cocco, Gomes & Maenhout (2005, eq. 1)
and Catherine (2025, Section 3.1).

```
u(c) = c^{1-γ} / (1-γ)          for γ ≠ 1
u(c) = log(c)                    for γ = 1

u'(c) = c^{-γ}                  for γ ≠ 1
u'(c) = 1/c                     for γ = 1

u'^{-1}(μ) = μ^{-1/γ}           for γ ≠ 1
u'^{-1}(μ) = 1/μ                for γ = 1
```

### 1.2 Code Implementation

The production CRRA functions are module-level functions in [model.py:252–263](model.py#L252-L263):
`crra_u(c, gamma)`, `crra_uprime(c, gamma)`, `crra_uprime_inv(mu, gamma)`.

- **γ = 1.0 branch**: `u = log(c)`, `u' = 1/c`, `u'^{-1} = 1/μ`
- **γ ≠ 1 branch**: `u = c^{1-γ}/(1-γ)`, `u' = c^{-γ}`, `u'^{-1} = μ^{-1/γ}`

Note: `create_utility_functions(gamma)` at [model.py:266](model.py#L266) is a legacy
factory kept for backward compatibility; no production solver code calls it. The JAX
solver inlines the CRRA formulas directly inside `_egm_scan_cell` and the FOC functions.

### 1.3 How u' Enters the Euler Equation

The Euler equation for optimal consumption is:

```
u'(c_t) = β · E[ ψ · u'(c_{t+1}) · R_p + (1-ψ) · b'(a·R_p) · R_p ]
```

In the solver, the right-hand side is accumulated as `euler_sum`:

**Retirement** ([solver.py:1099–1202](solver.py#L1099-L1202) `retirement_foc_jac_ccv`):
```python
mu_bq, mup_bq = bequest_mu_and_mup(sR_p, A_is, gamma, b_bar, delta)  # b'(a·R_p)
mu_alive = c_at_xn ** (-gamma)                                       # u'(c_{t+1})
mu_comb  = psi_z * mu_alive + prob_death * mu_bq
e_sum    = jnp.sum(weight_kv_kr * mu_comb * R_p)
```

**Working age** ([solver.py:1205–1320](solver.py#L1205-L1320) `working_foc_jac_ccv`):
Bequest contribution is hoisted outside the income quadrature loops (valid because
bequest depends only on invested wealth, not income realization):
```python
bequest_factor = weight_kv_kr * prob_death
e_bq = jnp.sum(bequest_factor * mu_bq * R_p)
```
Alive contribution is accumulated inside the `(k_eta, i_e)` loops with
`mu_alive = c_at_xn ** (-gamma)`.

### 1.4 How u'^{-1} Enters EGM

The EGM inversion step recovers optimal consumption from the Euler equation
right-hand side:

```
c* = u'^{-1}(β · euler_sum) = (β · euler_sum)^{-1/γ}
```

In code ([solver.py:1383–1384](solver.py#L1383-L1384) — shared EGM scan `_egm_scan_cell`, called from both retirement and working-age paths via `_solve_terminal_at_i_s` / `_solve_retirement_at_cell` / `_solve_working_at_cell`):
```python
beta_e = jnp.maximum(beta * V_dot, euler_inv_floor)
c_opt  = jnp.maximum(beta_e ** (-1.0 / gamma), min_consumption)
```

The `max(·, euler_inv_floor)` guard (floor = 1e-20, set in `SolverConfig`)
prevents negative or zero arguments to the power function. The floor is far
beyond any reachable wealth level, so it never binds in practice.

**Algebraic verification that this equals `u_prime_inv(beta * euler_sum)`:**
- `u_prime_inv(μ) = μ^{-1/γ}` by definition
- `(β · euler)^{-1/γ}` is exactly `u_prime_inv(β · euler)`
- The code inlines the formula rather than calling `crra_uprime_inv` because the solver
  is JAX-JIT compiled and cannot call arbitrary Python closures from inside a traced function

---

## 2. Bequest Utility

### 2.1 Theoretical Specification

Source: De Nardi (2004) luxury-bequest form, with Catherine (2025, Section 3.6,
equations 21–22) annuity normalisation. The shift `δ` removes the unshifted
CRRA-with-clamp's `∞` discontinuity in marginal utility at the bankruptcy
boundary — the original form is recovered as `δ → 0`.

The bequest is valued as if the agent lives b̄ = 10 extra years on a fixed
consumption stream C̄, where C̄ is the annual coupon from investing the estate
in a b̄-year annuity at the linearly interpolated real yield, plus a small luxury shift:

```
b(W, A) = b̄ · (max(W,0)/A + δ)^{1-γ} / (1-γ)

where:
  C̄ = max(W,0)/A(y_1, spr) + δ        shifted flow-equivalent consumption
  A(y_1, spr) = Σ_{k=1}^{b_bar} (1+y(k))^{-k}   annuity factor
  y(k) = y_1 + spr*(k-1)/(b_bar-1)   linearly interpolated real term structure
  δ = DELTA_BEQUEST                    luxury shift (lifecycle/model.py)
  b̄ = 10                              bequest horizon (years of heir consumption)
```

Marginal bequest utility (W > 0):
```
b'(W)  =  b̄ · (W/A + δ)^{-γ} / A
b''(W) = -γ · b'(W) / (A · (W/A + δ))
```

Marginal utility is bounded above by `mu_max = b̄·δ^{-γ}/A` (vs. `∞` in the
unshifted spec). The standalone `bequest_marginal` returns 0 for W ≤ 0
(bankrupt heirs). The production solver path uses the unguarded
`bequest_mu_and_mup` because under CCV log-wealth dynamics `W = s · exp(r_p)`
is strictly positive.

Inverse marginal (clamps to W = 0 above mu_max):
```
W = A · max( (μ·A/b̄)^{-1/γ} - δ,  0 )
```

### 2.2 Code Implementation

| Function | File | Formula |
|----------|------|---------|
| `annuity_factor(y_1, spr, b_bar)` | [model.py](../lifecycle/model.py) | `Σ (1+y(k))^{-k}` |
| `bequest_utility(W, A, gamma, b_bar, delta)` | [model.py](../lifecycle/model.py) | `b̄·(max(W,0)/A + δ)^{1-γ}/(1-γ)` |
| `bequest_marginal(W, A, gamma, b_bar, delta)` | [model.py](../lifecycle/model.py) | `b̄·(W/A + δ)^{-γ}/A` for W>0; else 0 |
| `bequest_marginal_inv(mu, A, gamma, b_bar, delta)` | [model.py](../lifecycle/model.py) | `A·max((μA/b̄)^{-1/γ} - δ, 0)` |
| `DELTA_BEQUEST` | [model.py](../lifecycle/model.py) | calibrated shift parameter |

**Annuity factor array:** Precomputed at [precompute.py:365](precompute.py#L365):
```python
_y_1 = state_grid[:, model.y_1_index_in_state]   # real 1-year yield per state
_spr = state_grid[:, model.spr_index_in_state]   # real 10yr-minus-1yr spread per state
annuity_factors = annuity_factor(_y_1, _spr, model.b_bar)
```
Shape: `(N_state,)` — one value per financial state. Uses the real 1-year yield
`y_1` and the real term spread `spr = y_10_real - y_1` drawn from the VAR state
vector (cape, spr, y_1). The annuity factor therefore uses a linearly interpolated
real term structure, not a flat nominal rate. The choice of discount rate framework
is not yet finalized (see Section 2.5).

### 2.3 How Bequest Enters the Solver

**Retirement FOC** ([solver.py](../lifecycle/solver.py)):
```python
# Shifted-bequest helper; no bankruptcy clamp under CCV log-wealth (sR_p > 0).
mu_bq, mup_bq = bequest_mu_and_mup(sR_p, A_is, gamma, b_bar, delta)
mu_comb  = psi_z * mu_alive + prob_death * mu_bq
mup_comb = psi_z * mup_alive + prob_death * mup_bq
```

**Working-age FOC** ([solver.py](../lifecycle/solver.py)):
Same bequest marginal and second derivative (now from `bequest_mu_and_mup`),
hoisted outside the `(k_eta, i_e)` income quadrature loops. This is valid because:
- Bequest depends only on invested wealth `a·R_p` (determined by `j_s, k_r`)
- Bequest does not depend on income realization (no `Y_{t+1}` in the dead branch)
- The sum of income quadrature weights = 1, so hoisting doesn't change the level

**Terminal age** ([solver.py:1480](solver.py#L1480) — `_solve_terminal_at_i_s`):
At age 99, death is certain (ψ = 0). Under the **shifted** bequest the
homogeneity that gave the closed-form `c* = W·ratio/(1+ratio)` is broken —
the bequest is no longer proportional to `a^{1-γ}`. The terminal step is
instead solved by EGM on a savings grid:

```
V_T(W) = max_{c,α}  u(c) + β · E[ b(a·R_p, A) ]
       = max_{c,α}  c^{1-γ}/(1-γ)  +  β · E[ b̄·(max(aR_p,0)/A + δ)^{1-γ}/(1-γ) ]
```

For each savings level `a = s_grid[j_s]`:
1. Solve the s-dependent portfolio FOC
   `Σ w · b'(s·R_p) · (R_k − R_bill) = 0` for `(α_s*, α_b*)` via 2D Newton
   (constrained or unconstrained, mirroring the working/retirement solvers).
2. Compute `V_dot = E[b'(s·R_p) · R_p]`.
3. Invert the consumption Euler `u'(c) = β · V_dot`:
   `c* = (β · V_dot)^{-1/γ}`.
4. Implied wealth `W = c* + s`.

Then for each `i_w` on the wealth grid, interpolate `(c, α_s, α_b)` from the
EGM arrays. Below the smallest implied W we hold `s = s_grid[0]` and consume
the residual; above the largest W we extrapolate `c` linearly with `α` held
flat at the largest-s solution. Bequest depends on (s, A_is) only — not on z —
so the policy is broadcast across the z dimension.

Cost: `N_state × N_s` Newton solves vs. the original `N_state` (terminal step
is still negligible relative to the working/retirement induction loop).

### 2.4 Timing

Following Catherine (2025):
- Death occurs between periods t and t+1
- Bequeathed wealth = a_t · R_p (invested savings × portfolio return; no income)
- The alive branch receives income: W' = a_t · R_p + Y_{t+1}
- β discounts both alive and dead branches equally
- Annuity factor uses the current-period state `annuity_factors[i_s]`, not the
  next-period state — matches Catherine's subscript r_{ft}. The specific yield
  used as the discount rate is not yet finalized (see Section 2.5)

### 2.5 Open Question — Annuity Discount Rate

The annuity factor uses a linearly interpolated real term structure:
`A = Σ_{k=1}^{b_bar} (1 + y(k))^{-k}` where `y(k) = y_1 + spr*(k-1)/(b_bar-1)`,
with `y_1` the real 1-year yield (the VAR state variable that also anchors the bill
rate) and `spr = y_10_real - y_1` the real 10yr-minus-1yr spread (another VAR state
variable). This is consistent with the real-yields pivot and produces a term structure
that spans from `y_1` at k=1 to `y_1 + spr` at k=b_bar. This choice is **not yet settled**.

Catherine's paper uses zero-coupon bond prices P_{kt} for each maturity k
(eq. 22), but his model has zero term premium, making any single-rate
approximation exact. Our model does NOT have zero term premium (the VAR allows
a spread between the bill rate and 10-year yield), so the choice of discount
rate matters.

**Options under consideration:**
1. **Linearly interpolated real term structure** (current implementation) —
   uses the VAR state variables directly; internally consistent with the real-yields
   pivot but is an approximation of the true zero-coupon strip
2. **Bill rate** — risk-free discounting, but ignores the term premium the
   heir would earn on longer-duration assets
3. **Duration-matched blend** — weight between bill and bond rates to match
   the annuity's Macaulay duration (~4.5–5.5 years). More accurate but
   adds implementation complexity
4. **Zero-coupon strip** — use actual bond prices from the VAR state for each
   maturity k. Most faithful to Catherine eq. 22 but requires constructing
   a term structure from the state variables

**Direction of bias under current implementation:** If the interpolated real
yield overstates the appropriate discount rate, then A is too small → C̄ = W/A too
large → bequest value overstated. The direction of bias relative to the full
zero-coupon strip depends on the shape of the real yield curve at each state.

This decision is deferred until returns validation is complete, at which point
the magnitude of the bias can be quantified across the VAR state grid.

---

## 3. Earnings-Dependent Mortality

### 3.1 Theoretical Specification

Source: Catherine (2025, eq. 35), calibrated to Chetty et al. (2016, JAMA).

The mortality rate for an agent of age `age_t` in persistent income state `z_i`
is a scaled version of the population-average baseline rate:

```
m(age_t, z_i) = min( χ(z_i) · m_baseline(age_t),  1 )
ψ(age_t, z_i) = 1 - m(age_t, z_i)
```

where:
- `m_baseline(age)` is the gender-averaged death probability from the SSA 2017
  Period Life Table (2020 Trustees Report)
- `χ(z_i)` is an income-specific mortality scaling factor, calibrated so that the
  implied life expectancy at age 40 matches Chetty et al. (2016) data
- The `min(·, 1)` cap ensures death probabilities never exceed 1
- `ψ(age_t, z_i)` is the probability of surviving from age `age_t` to `age_t + 1`

The scaling factor χ shifts the entire age-mortality profile up or down
proportionally. Low earners (low z, χ > 1) face uniformly higher mortality at
every age. High earners (high z, χ < 1) face uniformly lower mortality. This
preserves the shape of the age-mortality curve — the accelerating risk with age
implied by the SSA table — while allowing the level to vary with income, matching
the empirical mortality gradient documented by Chetty et al. (2016).

**Calibration targets:** Life expectancy at age 40 by income percentile from
Chetty et al. (2016). Data: race-adjusted, gender-averaged, pooled 2001–2014,
from the Health Inequality Project (CC0 license).

**Calibration procedure:**
1. Map z-grid point to income percentile: `p_i = 100 · Φ(z_i / σ_z)`
   where `σ_z = √(Var(η) / (1-ρ²))` is the unconditional std of z
2. Interpolate the Chetty target expected age at death at percentile p_i
3. Solve for χ(z_i) via Brent root-finding such that the implied curtate
   life expectancy at age 40 matches the Chetty target:
   `LE@40(χ) = 40 + Σ_{k=1}^{ω-40} ₖp₄₀` where
   `ₖp₄₀ = Π_{s=40}^{39+k}(1-min(χ·m(s),1))`

### 3.2 Data Sources

**SSA 2017 Period Life Table:**
- Source: https://www.ssa.gov/oact/STATS/table4c6.html (select "2017 (2020 TR)")
- Gender averaging: `q(age) = 0.5 · q_male(age) + 0.5 · q_female(age)`
- Ages 0–119 stored in `SSA_DEATH_PROB_2017` dict at [mortality.py:63](mortality.py#L63)
- Catherine (2025, Sec. 5.1): "m(age_it) is the average mortality rate at that
  age, which we calibrate as the average across genders from the 2017 Social
  Security actuarial life tables."
- Key values: q(40) = 0.258%, q(65) = 1.45%, q(85) = 8.87%, q(99) = 34.4%,
  q(119) = 100% (absorbing barrier). Monotonically non-decreasing from age 40.

**Chetty et al. (2016):**
- Source: https://healthinequality.org/dl/health_ineq_online_table_1.csv
- Variable: `le_raceadj` (race- and ethnicity-adjusted life expectancy at 40)
- Gender averaging: `0.5 · le_raceadj_male + 0.5 · le_raceadj_female`
- Expected age at death = 40 + le_raceadj (pre-applied in source data)
- Stored as `CHETTY_EXPECTED_AGE_AT_DEATH` dict at [mortality.py:111](mortality.py#L111)
- Range: p1 = 75.8 years to p100 = 88.1 years (expected age at death)
- Verification against paper headline numbers:
  - p100 − p1 gap, men only: 14.59 years (paper: 14.6)
  - p100 − p1 gap, women only: 10.09 years (paper: 10.1)
  - p100 − p1 gap, averaged: 12.34 years

### 3.3 Calibrated χ Values

With production parameters (ρ = 0.991, n_z = 11, σ_z = 1.870):

```
  z        pctile    χ        target LE   actual LE   err (yr)
  ─────    ──────    ──────   ─────────   ─────────   ────────
  -5.609    1.0      1.375    75.76       75.76       <1e-11
  -4.487    1.0      1.375    75.76       75.76       <1e-11
  -3.365    3.6      1.058    78.53       78.53       <1e-11
  -2.244   11.5      0.983    79.30       79.30       <1e-11
  -1.122   27.4      0.824    81.17       81.17       <1e-11
   0.000   50.0      0.669    83.35       83.35       <1e-11
  +1.122   72.6      0.573    85.00       85.00       <1e-11
  +2.244   88.5      0.507    86.29       86.29       <1e-11
  +3.365   96.4      0.456    87.43       87.43       <1e-11
  +4.487   99.2      0.440    87.82       87.82       <1e-11
  +5.609   99.9      0.430    88.06       88.06       <1e-11
```

Key features of the calibrated schedule:
- χ ranges from 0.43 (richest, 57% of baseline mortality) to 1.38 (poorest,
  138% of baseline). The median z agent has χ = 0.67.
- The LE gap between the lowest and highest z is 12.3 years, matching the
  Chetty p1–p100 gap.
- The two lowest z-grid points both clip to percentile 1.0 (they fall at
  Φ(−3) ≈ 0.13% and Φ(−2.4) ≈ 0.82%), so they receive identical χ values.
- No χ value causes `χ · m_baseline` to exceed 1 within the model age range
  [22, 99]: the worst case is `1.375 × 0.345 = 0.474` at age 99.

### 3.4 Code Implementation

| Function | File | Line | Purpose |
|----------|------|------|---------|
| `compute_sigma_z(...)` | mortality.py | [264](mortality.py#L264) | Unconditional σ_z from mixture params |
| `chetty_expected_age_at_death(pct)` | mortality.py | [140](mortality.py#L140) | Linear interpolation of Chetty data |
| `life_expectancy_at_40(chi)` | mortality.py | [166](mortality.py#L166) | Curtate LE: `40 + Σ ₖp₄₀` |
| `_solve_chi(target, ...)` | mortality.py | [205](mortality.py#L205) | Brent root-finding for single χ |
| `calibrate_chi_vector(z_grid, sigma_z)` | mortality.py | [225](mortality.py#L225) | z → percentile → Chetty target → χ |
| `build_survival_probs_2d(ages, chi_vec)` | mortality.py | [276](mortality.py#L276) | (n_age, n_z) array construction |
| `calibrate_earnings_dependent_mortality(...)` | mortality.py | [312](mortality.py#L312) | One-call entry point |

**Precompute integration:** Called at [precompute.py:463–474](precompute.py#L463-L474):
```python
survival_probs_2d, chi_vec, mortality_diag = calibrate_earnings_dependent_mortality(
    start_age=model.start_age, terminal_age=model.terminal_age,
    z_grid=z_grid, rho=model.rho, pz=model.pz,
    mu_eta1=model.mu_eta1, sigma_eta1=model.sigma_eta1,
    mu_eta2=model.mu_eta2, sigma_eta2=model.sigma_eta2,
    verbose=verbose)
```
Shape: `(n_age, n_z)` — one per-period survival probability ψ(age, z) per
(age, persistent income state) pair. Index convention: `survival_probs_2d[t, iz]`
is the probability of surviving from age `start_age + t` to `start_age + t + 1`
for an agent in z-state `iz`.

### 3.5 How Mortality Enters the Solver

**Backward induction loop** ([solver.py:3088](solver.py#L3088)):
```python
for t in reversed(range(n_age - 1)):
    psi_t = survival_jnp[t, :]      # (n_z,) -- z-dependent survival
    ...
    # psi_t passed to retirement_kernel / working_kernel / boundary_kernel
```

The loop runs from `t = n_age - 2` (age 98) down to `t = 0` (age 22). The
terminal age `t = n_age - 1` (age 99) is handled separately by
`_solve_terminal_at_i_s()` at [solver.py:1480](solver.py#L1480), which does not
receive a survival probability — it treats death as certain (ψ = 0 implicitly).

**Inside the FOC functions:** the per-z scalar `psi_z` is passed in and combined
with the bequest marginal utility as
```python
prob_death = 1.0 - psi_z
mu_comb = psi_z * mu_alive + prob_death * mu_bq
```
(see `retirement_foc_jac_ccv` at [solver.py:1180–1181](solver.py#L1180-L1181)
and `working_foc_jac_ccv` at [solver.py:1236–1237](solver.py#L1236-L1237)).

This weights the marginal utility of future consumption (alive branch) and
bequest (dead branch) by their respective probabilities. The effective discount
factor is β·ψ for the alive branch and β·(1−ψ) for the dead branch. Both
branches are discounted by the same β — the agent values future consumption and
bequests symmetrically in terms of time preference, with only the survival
probability distinguishing the two outcomes.

**z-dependence:** Unlike the original CGM (2005) model which uses only
age-dependent survival, our model's survival probability varies across the z-grid.
Low-z agents (low earners) face higher mortality (χ > 1) and shorter life
expectancy; high-z agents face lower mortality (χ < 1) and longer life expectancy.
This creates a channel where income affects optimal savings through differential
longevity risk: agents who expect to live longer save more, while agents facing
high mortality consume more and rely more on the bequest motive.

The effective discount rate β·ψ(age, z) ranges from β·0.526 = 0.505 (age 99,
lowest z) to β·0.9996 = 0.960 (age 22, highest z). The maximum effective
discount is comfortably below 1, ensuring Bellman equation convergence.

### 3.6 How Mortality Enters the Simulation

Death is simulated as a Bernoulli draw each period inside the JAX `step_fn`
scan at [simulation.py:358–361](simulation.py#L358-L361):

```python
psi_eff = (1.0 - frac_z) * psi_t[iz_lo] + frac_z * psi_t[iz_lo + 1]
survives = u[0] <= psi_eff
alive_next = jnp.logical_and(alive, survives)
```

The survival probability is **linearly interpolated** between the two adjacent
z-grid points using the same `(iz_lo, frac_z)` bracket the policy lookup uses,
not a nearest-neighbour read. An agent who was alive at the start of t survives
into t+1 iff the uniform draw `u ≤ psi_eff`.

**Death timing within a period:**
1. Agent consumes, saves, and allocates portfolio (using policy functions)
2. Portfolio return is realised: `estate_t = savings_t × R_p`
3. Survival draw: survive with probability `ψ_eff(t, z)`; otherwise
   `alive_next = False`
4. If alive: income transition → next period's cash-on-hand `= estate_t + Y_{t+1}`

This matches the solver's Bellman convention: the dead branch values invested
wealth `a·R_p` as a bequest with no income; the alive branch receives
`a·R_p + Y_{t+1}`.

**Death-age extraction** ([simulation.py:780–801](simulation.py#L780-L801)):
After the scan completes, `death_age[i]` is set post-hoc by walking the carried
`alive` mask. If `alive` is True throughout, the agent reaches `terminal_age`
and `estate_at_death = sim_estate[i, n_age - 1]`. Otherwise the agent died at
`start_age + first_dead - 1` and `estate_at_death = sim_estate[i, first_dead - 1]`.

There is no explicit "forced death at `t = n_age - 1`" branch inside the scan;
agents who survive every periodic Bernoulli draw simply have their
terminal-period estate recorded as their bequest.

### 3.7 Survival Probability Array Properties

The `survival_probs_2d` array has the following verified properties:

**Shape and range:** (78, 11) — ages 22–99 × 11 z-grid points. All values in
(0.526, 0.9996). No survival probability is 0 or 1 within the model horizon.

**Monotonicity:**
- Decreasing in age (from age 40 onward) for every z-state: mortality accelerates
  with age, as in the underlying SSA table.
- Increasing in z at every age: higher income → lower χ → higher survival.

**Key values:**

| Age | Lowest z (ψ) | Highest z (ψ) | Gap |
|-----|-------------|--------------|-----|
| 40  | 0.9965      | 0.9989       | +0.0024 |
| 50  | 0.9938      | 0.9980       | +0.0043 |
| 65  | 0.9801      | 0.9938       | +0.0137 |
| 80  | 0.9279      | 0.9775       | +0.0495 |
| 99  | 0.5262      | 0.8518       | +0.3256 |

The mortality gradient widens dramatically at older ages: the gap in per-period
survival between richest and poorest is 0.24 pp at age 40 but 32.6 pp at age 99.

**Cumulative survival to age 99:** P(survive from 22 to 99) = 0.35% for the
lowest z (these agents die young with high probability) vs 20.2% for the highest z.

### 3.8 z-to-Percentile Mapping

The mapping from the z-grid to income percentile uses the unconditional
distribution of z:

```
percentile_i = 100 · Φ(z_i / σ_z)
```

where `σ_z = √(Var(η) / (1-ρ²))` and `Var(η)` is the total variance of the
mixture-normal innovation.

This uses the Gaussian CDF Φ as an approximation — the true stationary
distribution of z is not exactly Gaussian due to mixture innovations, but with
ρ = 0.991 the AR(1) aggregation pulls z sharply toward Gaussian. Monte Carlo
simulation of the mixture-normal AR(1) (200,000 periods) shows the maximum
|empirical − Gaussian| percentile difference is 1.3 pp, translating to at most
0.47 years of LE target error.

The percentiles are clipped to [1, 100] to stay within the Chetty data range
([mortality.py:253](mortality.py#L253)). With n_z = 11 and σ_z = 1.87, the two
lowest z-grid points (at ±3σ_z) clip to the boundary, receiving identical χ.

### 3.9 σ_z Computation

`compute_sigma_z()` at [mortality.py:264](mortality.py#L264):
```python
mu_eta = pz * mu_eta1 + (1-pz) * mu_eta2
var_eta = pz * (sigma_eta1² + (mu_eta1 - mu_eta)²)
       + (1-pz) * (sigma_eta2² + (mu_eta2 - mu_eta)²)
sigma_z = sqrt(var_eta / (1 - rho²))
```

This is the standard formula for the unconditional variance of a mixture-normal
AR(1): `Var(z) = Var(η) / (1-ρ²)`, where `Var(η) = Σ_k π_k(σ_k² + (μ_k - μ̄)²)`
is the total mixture variance (within-component + between-component). With
production parameters: σ_z = 1.870.

### 3.10 Terminal Age Convention

At the terminal age (age 99, `t = n_age - 1`), the model treats death as certain:

- **Solver:** `_solve_terminal_at_i_s()` at [solver.py:1480](solver.py#L1480) receives
  no survival probability. It computes optimal consumption via EGM: for each savings
  point `s`, `terminal_foc_jac_ccv` ([solver.py:927](solver.py#L927)) computes
  `V_dot = E[bequest_mu * R_p]`, and the EGM step recovers
  `c* = (beta * V_dot)^{-1/gamma}`. All terminal wealth not consumed becomes
  bequest. See Section 2.3 for the terminal solver description.

- **Simulation:** The scan does not include an explicit "forced death at
  terminal age" branch. Agents who survive every periodic Bernoulli draw
  reach `t = n_age - 1` alive, and the post-scan death-age extraction
  ([simulation.py:780–801](simulation.py#L780-L801)) records
  `death_age = terminal_age` with `estate_at_death = sim_estate[i, n_age - 1]`.

- **Array:** `survival_probs_2d[77, :]` stores the physical survival probabilities
  at age 99 (range: [0.526, 0.852]), but these values are never accessed. The
  backward loop runs `for t in reversed(range(n_age - 1))`, terminating at `t = 0`.
  The values are computed for diagnostic completeness but are inert.

### 3.11 Known Approximations

The following are inherent to the Catherine (2025) approach:

1. **Truncation bias.** The calibration computes LE using the full SSA table to
   age 119, but the model forces death at terminal_age = 99. Agents whose survival
   mass extends past 99 experience a lower effective LE within the model than their
   Chetty target. The bias ranges from 0.002 years (lowest z) to 0.72 years
   (highest z) and is monotonically increasing in z.

2. **Pre-40 mortality extrapolation.** χ is calibrated to match LE at age 40, but
   `survival_probs_2d` applies χ from age 22. The Chetty data makes no claim about
   mortality before 40. Impact is small: cumulative survival 22→40 is 95.9%
   (lowest z) to 98.7% (highest z), a 2.8 pp gradient, because SSA mortality at
   ages 22–39 is very low (< 0.25% per year).

3. **Gaussian percentile approximation.** The mapping Φ(z/σ_z) approximates the
   unconditional z distribution as Gaussian. Maximum percentile error is 1.3 pp
   (≤ 0.47 years of LE target error). Catherine (2025) makes the same assumption.

---

## 4. Interaction in the Bellman Equation

### 4.1 Structure

The three components interact as follows:

```
V_t(W) = max_{c,α}  u(c) + β · E_t [
            ψ_t · V_{t+1}(W')                                 # alive branch
          + (1-ψ_t) · b(a·R_p, A_i)                           # dead branch
        ]
```

The Euler equation (for EGM consumption recovery), under the shifted-bequest
spec with annuity-normalised shifter δ:
```
c_t^{-γ} = β · E[ ψ · c_{t+1}^{-γ} · R_p + (1-ψ) · b̄ · (aR_p/A + δ)^{-γ}/A · R_p ]
```
→ `c_t = (β · euler_sum)^{-1/γ}`

The portfolio FOC under CCV log-return dynamics is `0 = E[μ_comb · ∂R_p/∂α_k]`
for k ∈ {stock, bond}, where `∂R_p/∂α_k` comes from
`_ccv_log_return_and_grad` ([solver.py:902](solver.py#L902)) and is not simply
`R_k − R_bill` (the CCV log portfolio return carries a Jensen correction).

### 4.2 Weight Accounting

In the retirement FOC ([solver.py:1099](solver.py#L1099)), the joint state ×
return quadrature weight is `weight_kv_kr`, shape `(n_state_quad, n_ret_quad)`:
```
e_sum = Σ_{k_v, k_r} weight_kv_kr[k_v, k_r] · mu_comb[k_v, k_r] · R_p[k_v, k_r]
```
where `mu_comb = ψ · mu_alive + (1-ψ) · mu_bq`.

In the working-age FOC ([solver.py:1205](solver.py#L1205)), with the bequest
hoist:
```
# Bequest (once per k_v, k_r):
e_bq += weight_kv_kr · prob_death · mu_bq · R_p

# Alive (per k_v, k_r, k_eta, i_e):
e_al += weight_kv_kr · eta_weights[k_eta] · eps_weights[i_e] · psi · mu_alive · R_p
```

The alive branch integrates over (state quadrature × return quadrature ×
η quadrature × ε quadrature). The dead branch skips the income quadrature
dimensions because `Σ w_η · Σ w_ε = 1`. Total weight sums to 1 because:
`Σ weight_kv_kr = 1` (state × return) and `Σ w_η · Σ w_ε = 1` (income) and
`ψ + (1-ψ) = 1` (survival).

---

## 5. Validation

### 5.1 CRRA Utility

- [x] **Functional forms algebraically correct** — `create_utility_functions(gamma)`
      at [model.py:266](model.py#L266) implements the standard CRRA utility,
      marginal utility, and inverse marginal utility. For γ ≠ 1:
      `u(c) = c^{1-γ}/(1-γ)`, `u'(c) = c^{-γ}`, `u'^{-1}(μ) = μ^{-1/γ}`.
      For γ = 1: `u(c) = log(c)`, `u'(c) = 1/c`, `u'^{-1}(μ) = 1/μ`.
      Verified: `u'` is the derivative of `u` (differentiate
      `c^{1-γ}/(1-γ)` → `(1-γ)c^{-γ}/(1-γ) = c^{-γ}`), and `u'^{-1}`
      inverts `u'` (solve `μ = c^{-γ}` → `c = μ^{-1/γ}`).
      Note: this factory is a legacy entry point; production code uses the
      module-level `crra_u / crra_uprime / crra_uprime_inv` closures.
- [x] **Consistency: u'_inv(u'(c)) = c** — By substitution:
      `u'^{-1}(u'(c)) = (c^{-γ})^{-1/γ} = c^{γ/γ} = c`. For γ = 1:
      `u'^{-1}(u'(c)) = 1/(1/c) = c`. Exact algebraic identity.
- [x] **γ = 1 special case handled** — The log utility branch is a separate
      code path inside `create_utility_functions` rather than a limit
      computation, avoiding the `0/0` indeterminacy of `c^0 / 0`.
- [x] **u' enters the Euler equation correctly** — The solver computes
      `mu_alive = c_next ** (-gamma)` which equals `u'(c_{t+1})`. This is
      weighted by `ψ` and combined with `mu_bequest` weighted by `(1-ψ)`.
      The product `mu_comb * R_p` is accumulated as `e_sum` (the Euler sum),
      giving the Euler equation RHS: `E[u'_comb · R_p]`. Confirmed: `beta` is
      absent from the accumulation inside `retirement_foc_jac_ccv`
      ([solver.py:1099](solver.py#L1099)) and `working_foc_jac_ccv`
      ([solver.py:1205](solver.py#L1205)) — both functions return
      `V_dot = E[mu_comb * R_p]` as the un-discounted expectation.
      β is applied only at the EGM inversion ([solver.py:1383](solver.py#L1383)):
      `beta_e = jnp.maximum(beta * V_dot, euler_inv_floor)`.
- [x] **EGM inversion equals u'^{-1}(β · euler_sum)** — The code at
      [solver.py:1383](solver.py#L1383) (shared `_egm_scan_cell`, used by
      retirement, working-age, and terminal kernels):
      `beta_e = jnp.maximum(beta * V_dot, euler_inv_floor)` then
      `c_opt = jnp.maximum(beta_e ** (-1.0 / gamma), min_consumption)`
      is algebraically identical to `u_prime_inv(beta * euler_sum)`:
      `μ^{-1/γ}` evaluated at `μ = β · V_dot`. The formula is inlined
      inside the JAX-traced `_egm_scan_cell` function rather than calling
      the Python `crra_uprime_inv` closure (which cannot be called from
      inside a JIT-compiled scope). β enters here and nowhere else —
      consistent with the Euler equation `u'(c_t) = β · E[...]`
      → `c_t = (β · E[...])^{-1/γ}`.

### 5.2 Bequest Utility

> **Status note (post-shift):** the audit items below were performed against
> the *unshifted* CRRA-with-clamp specification. The bequest has since moved
> to the De Nardi (2004) shifted form `b̄·(W/A + δ)^{1-γ}/(1-γ)` to remove the
> bankruptcy-boundary discontinuity. The structural arguments (annuity-factor
> indexing, b̄=10, MU = derivative of level, second-derivative formula in the
> Jacobian, identity check vs. solver) still hold with `W/A` replaced by
> `W/A + δ`; the `delta → 0` limit recovers the originally audited code path.

- [x] **Functional forms match Catherine (2025) eqs. 21–22** —
      `bequest_utility` ([model.py:343](model.py#L343)):
      `b_bar * C_bar**(1-gamma)/(1-gamma)` with `C_bar = max(W,0)/A + delta`.
      Matches Catherine eq. 21 in the delta→0 limit. `bequest_marginal`
      ([model.py:365](model.py#L365)): `b_bar * C_bar**(-gamma) / A` for
      W>0; else 0. `bequest_marginal_inv` ([model.py:380](model.py#L380)):
      `A * max((mu*A/b_bar)**(-1/gamma) - delta, 0)`. All three traced
      line-by-line against the paper equations (with delta shift included).
- [x] **Marginal is the derivative of level** — Differentiating
      `b(W) = b̄ · (W/A + δ)^{1-γ}/(1-γ)` w.r.t. W:
      `b'(W) = b̄ · (1-γ)·(W/A + δ)^{-γ}·(1/A) / (1-γ) = b̄ · (W/A + δ)^{-γ}/A`.
      Matches `bequest_marginal`.
- [x] **Inverse marginal is algebraically correct** — Starting from
      `μ = b̄ · (W/A + δ)^{-γ}/A`, solve: `(W/A + δ)^{-γ} = μA/b̄`,
      `W/A + δ = (μA/b̄)^{-1/γ}`, `W = A · ((μA/b̄)^{-1/γ} - δ)`. Matches
      `bequest_marginal_inv` at [model.py:380](model.py#L380), which also
      clamps `W ≥ 0` for `μ > μ_max = b̄·δ^{-γ}/A`.
- [x] **Second derivative (Jacobian) correct** — In `bequest_mu_and_mup`
      ([solver.py:484](solver.py#L484)):
      `mup = -gamma * mu / (A * C_bar)` where `C_bar = W/A + delta`.
      Deriving: `b''(W) = b̄·(-γ)(W/A + δ)^{-γ-1}·(1/A)/A
       = -γ·[b̄(W/A+δ)^{-γ}/A] / ((W/A+δ)·A) = -γ·mu/(A·C_bar)`.
      This function is called by all three FOC functions
      (`terminal_foc_jac_ccv`, `retirement_foc_jac_ccv`, `working_foc_jac_ccv`)
      via `bequest_mu_and_mup(sR_p, A_is, gamma, b_bar, delta)`.
      Note: the production solver path does **not** include a bankruptcy clamp
      — under CCV log-wealth dynamics `s · exp(r_p)` is strictly positive, so
      the unguarded form is used (see docstring at solver.py:484).
- [x] **Annuity factor uses current-period state** — `annuity_factor_is`
      at each FOC call is `annuity_factors[i_s]`, indexed by the current
      financial state. Traced: [precompute.py:355–365](precompute.py#L355-L365)
      builds the array via `annuity_factor(_y_1, _spr, model.b_bar)` from
      `state_grid[:, y_1_idx]` and `state_grid[:, spr_idx]` (real yields from
      the VAR state); `_solve_retirement_at_cell` at
      [solver.py:1550](solver.py#L1550) reads `A_is = A_per_state[i_s]`;
      working-age solver does the same at [solver.py:1626](solver.py#L1626).
      This matches Catherine's timing subscript r_{ft} (eq. 22) — the annuity
      is priced at the time-t state, not the next-period state. Note: the
      yield framework is the real-yields VAR (see Section 2.5).
- [x] **Bequeathed wealth = invested savings only** — In `retirement_foc_jac_ccv`
      ([solver.py:1126–1129](solver.py#L1126-L1129)): `sR_p = s_val * R_p`,
      then bequest `bequest_mu_and_mup(sR_p, A_is, ...)`. Alive branch adds
      income: `x_next = sR_p + pension_next_z`. In `working_foc_jac_ccv`
      ([solver.py:1233–1236](solver.py#L1233-L1236)): same `sR_p = s_val * R_p`
      for bequest; alive branch adds income via `income_next_table` quadrature.
      Dead branch receives no income. Matches the timing: death occurs between
      t and t+1, before income arrives.
- [x] **β discounts both branches equally** — In `retirement_foc_jac_ccv`
      ([solver.py:1180–1192](solver.py#L1180-L1192)):
      `mu_comb = psi_z * mu_alive + prob_death * mu_bq` and
      `e_sum = jnp.sum(weight_kv_kr * mu_comb * R_p)`. In `working_foc_jac_ccv`,
      the bequest and alive contributions accumulate into the same `e_bq + e_al`
      return value ([solver.py:1318](solver.py#L1318)). In both cases, the
      final EGM step at [solver.py:1383](solver.py#L1383)
      `beta_e = jnp.maximum(beta * V_dot, ...)` then
      `c_opt = beta_e ** (-1.0 / gamma)` applies a single β to the combined
      alive+dead sum.
- [x] **Bequest hoist optimization valid** — In `working_foc_jac_ccv`, the
      bequest contribution is computed once per `(k_v, k_r)` and accumulated
      outside the `(k_eta, i_e)` loops ([solver.py:1235–1251](solver.py#L1235-L1251)):
      `mu_bq, mup_bq = bequest_mu_and_mup(sR_p, A_is, ...)` then
      `bequest_factor = weight_kv_kr * prob_death`.
      Validity: (a) `sR_p = s_val * R_p` depends only on `(k_v, k_r)`, not on
      income; (b) `mu_bq` and `mup_bq` depend only on `sR_p` and `A_is`;
      (c) income quadrature weights sum to 1 by construction
      (`sum(eta_weights) = sum(eps_weights) = 1`, documented in discretization.py
      and verified in LABOUR.md Section 5). Therefore accumulating the bequest
      factor once per `(k_v, k_r)` is equivalent to multiplying by
      `Σ w_eta * Σ w_eps = 1`.
- [x] **Terminal age structure** — At age 99, death is certain (ψ = 0). The
      terminal Bellman `V_T = max u(c) + β·E[b(aR_p)]` is solved by EGM on the
      savings grid via `_solve_terminal_at_i_s`
      ([solver.py:1480](solver.py#L1480)). For each savings point `s`,
      `terminal_foc_jac_ccv` ([solver.py:927](solver.py#L927)) calls
      `bequest_mu_and_mup(sR_p, A_is, gamma, b_bar, delta)` and returns
      `V_dot = E[mu_bequest * R_p]`. The EGM inversion at
      [solver.py:1383](solver.py#L1383) then recovers
      `c_opt = (beta * V_dot)^{-1/gamma}`. Note: under `delta_bequest=0.0`
      (the current canonical, see configs/_canonical.py:256) the shifted
      bequest reduces to the unshifted form pointwise on W > 0, so the CRRA
      homogeneity factoring (giving closed-form `c* = W·ratio/(1+ratio)`)
      still holds analytically, but the production solver uses the EGM path
      for generality.
- [x] **Terminal portfolio gradient and Hessian** —
      `terminal_foc_jac_ccv` ([solver.py:927](solver.py#L927)) computes
      the bequest-marginal-weighted FOC and Jacobian. `foc_s = sum(wmu * dRp_das)`
      and `foc_b = sum(wmu * dRp_dab)` give the portfolio optimality conditions.
      The Jacobian (`J_ss`, `J_bb`, `J_sb`) combines a linear term
      `wmup * s_val * dRp_da * dRp_da` with a correction term from the
      CCV log-return curvature. Hessian is symmetric by construction
      (`J_sb = sum(jac_lin * dRp_das * dRp_dab + extra_sb)` with both
      factors entering symmetrically).
- [ ] **Annuity discount rate decision** — The choice of which yield to use
      in the annuity factor is not yet finalized. See Section 2.5 for the
      options under consideration and bias analysis.

### 5.3 Mortality

**Bug fix applied (2026-04-19):** `life_expectancy_at_40()` previously had an
off-by-one error that added `S(40) = 1` (the trivial probability of being alive
at 40) to the curtate expectation sum, inflating LE by exactly 1.0 year. The
fix ensures survival is updated *before* accumulation (see the current loop
body in [mortality.py:194–200](mortality.py#L194-L200)). This caused all
calibrated χ values to be ~9% too high. See `MORTALITY_LE_FIX_HANDOFF.md` for
full derivation.

#### 5.3.1 SSA Life Table Integrity

- [x] **SSA 2017 life table correctly sourced** — `SSA_DEATH_PROB_2017` at
      [mortality.py:63](mortality.py#L63) contains gender-averaged death
      probabilities for ages 0–119 from the SSA 2017 Period Life Table
      (2020 Trustees Report). Catherine (2025, Sec. 5.1) confirms this is
      the correct source table. Gender averaging: `q = 0.5·q_male + 0.5·q_female`.
      Table has exactly 120 entries (ages 0–119); all values in (0, 1];
      monotonically non-decreasing from age 40 onward; `q(119) = 1.0`
      (absorbing barrier); spot checks at ages 40 (0.258%), 65 (1.45%),
      85 (8.87%) match published SSA values.

#### 5.3.2 Chetty Calibration Targets

- [x] **Chetty et al. (2016) targets correctly sourced** —
      `CHETTY_EXPECTED_AGE_AT_DEATH` at [mortality.py:111](mortality.py#L111)
      contains expected age at death (= 40 + le_raceadj) by income percentile,
      gender-averaged, race-adjusted, pooled 2001–2014. 100 integer
      percentiles (1–100); p100−p1 gap = 12.34 years, consistent with Chetty
      headline numbers (men: 14.59 vs paper's 14.6; women: 10.09 vs 10.1).
- [x] **Interpolation function correct** — `chetty_expected_age_at_death()`
      at [mortality.py:140](mortality.py#L140) returns exact values at integer
      percentiles and linear interpolates between them. Note: the Chetty data
      has minor local non-monotonicities (e.g. p50 > p51) reflecting
      measurement noise in the underlying data; the interpolation correctly
      tracks these.

#### 5.3.3 Life Expectancy Formula (Post-Fix)

- [x] **Life expectancy computation correct** — `life_expectancy_at_40(chi)`
      at [mortality.py:166](mortality.py#L166) computes
      `LE@40 = 40 + Σ_{k=1}^{ω-40} ₖp₄₀` where
      `ₖp₄₀ = Π_{s=40}^{39+k}(1-min(χ·m(s),1))`.
      Early termination when `survival < 1e-15` avoids unnecessary iterations
      at extreme χ values. Monotonicity in χ: `LE(χ=0.5) > LE(χ=1.0) > LE(χ=2.0)`.

#### 5.3.4 σ_z and Percentile Mapping

- [x] **σ_z computation correct** — `compute_sigma_z()` at
      [mortality.py:264](mortality.py#L264) computes the total mixture variance
      `Var(η) = Σ_k π_k(σ_k² + (μ_k - μ̄)²)` and divides by `(1-ρ²)`. With
      production parameters, `σ_z = 1.870`.
- [x] **z-to-percentile mapping uses correct σ_z** — The Gaussian CDF
      `Φ(z/σ_z)` is an adequate approximation for the unconditional z
      distribution. With ρ = 0.991, the CLT pulls z sharply toward Gaussian.
      See Section 3.11 for the quantified Monte Carlo bias bound.
- [x] **Percentiles clipped to [1, 100]** — At [mortality.py:253](mortality.py#L253),
      `percentiles = np.clip(percentiles, 1.0, 100.0)`. This ensures the
      Chetty interpolation never extrapolates outside the data range.
      With `n_z=11` and `σ_z=1.87`, the two lowest z-grid points both clip
      to percentile 1.0 (they map to `Φ(-3) ≈ 0.13%`). Consequence: these
      two points get identical χ values; percentile range spans [1.0, 99.9].

#### 5.3.5 χ Calibration

- [x] **χ(z_i) root-finding procedure correct** — `_solve_chi()` at
      [mortality.py:205](mortality.py#L205) uses `scipy.optimize.brentq` to
      find χ such that `life_expectancy_at_40(χ) = target`. Brent's method is
      bracketed in [chi_lo=0.01, chi_hi=20.0] with tolerance `xtol=1e-10`.
      Fallback: if the residual has the same sign at both bracket ends (can
      happen at extreme percentiles), the closer endpoint is returned.
      χ is monotonically decreasing across distinct percentiles (higher income
      → lower mortality scaling); χ range [0.43, 1.38], within plausible bounds.
- [x] **Post-fix χ direction confirmed** — After the off-by-one fix, all
      χ values dropped by ~9% (range: −8.9% to −9.1%). Lower χ = lower
      mortality, which is correct: the old code overestimated LE by 1 year,
      so the solver had to push χ higher to compensate. Production χ values
      (n_z=11, ρ=0.991): [1.375, 1.375, 1.058, 0.983, 0.824, 0.669,
      0.573, 0.507, 0.456, 0.440, 0.430].

#### 5.3.6 2D Survival Probability Array

- [x] **survival_probs_2d has correct shape** — `build_survival_probs_2d()`
      at [mortality.py:276](mortality.py#L276) produces shape `(n_age, n_z)`.
      Construction: `out[t, iz] = 1 - min(chi_vec[iz] * m_table[ages[t]], 1.0)`.
      Ages span `[start_age, terminal_age]` = `[22, 99]`, so n_age = 78.
- [x] **All values in valid range** — min = 0.526 (age 99, lowest z), max =
      0.9996 (age 22, highest z). No survival probability equals 0 within
      the model horizon.
- [x] **Monotonicity properties** — Decreasing in age from age 40 onward for
      all z (mortality accelerates with age); increasing in z at every age
      (higher income → lower mortality → higher survival).
- [x] **m(age, z) never exceeds 1 within model horizon** —
      `max(χ) × max(m_baseline in [22,99]) = 1.375 × 0.345 = 0.474 < 1`.
      The `min(·, 1)` cap never binds within the model's age range.
- [x] **Cumulative survival curves consistent** — Cumulative survival from
      age 22, computed by chaining `survival_probs_2d[t, iz]` period-by-period,
      gives P(survive to 99): lowest-z = 0.35%, highest-z = 20.2%.

#### 5.3.7 Solver Integration

- [x] **Correct indexing in solver** — The backward induction loop at
      [solver.py:3088](solver.py#L3088) extracts `psi_t = survival_jnp[t, :]`
      which is shape `(n_z,)`. The `psi_t` vector is passed to the per-age
      kernel (retirement/working/boundary), which then passes the per-z slice
      `psi_z` to `bequest_mu_and_mup` and the mu_comb computation. The time
      index `t` is correct: `t = age - start_age`, so `t=0` maps to age 22
      and `t=77` maps to age 99.
- [x] **Effective discount factor β·ψ < 1** — max(β·ψ) = 0.960 across all
      (age, z) pairs. Comfortably below 1, ensuring Bellman equation convergence.
- [x] **β·ψ monotone in z** — at every age, β·ψ is weakly increasing in z
      (higher income → longer effective planning horizon).
- [x] **Terminal age survival probability** — At age 99 (the last period),
      `survival_probs_2d[77, :]` is nonzero (range: [0.526, 0.852]) because
      `SSA_DEATH_PROB_2017[99] = 0.344` (not 1.0). However, the terminal
      solver `_solve_terminal_at_i_s` at [solver.py:1480](solver.py#L1480)
      does not use the survival probability — it treats death as certain by
      only computing bequest utility. The array value at `t = n_age - 1` is
      never accessed: the backward loop runs `for t in reversed(range(n_age - 1))`,
      stopping at `t = 0`, and the terminal kernel is built and called separately
      with no survival probability argument. The stored values are physically
      meaningful (what survival *would* be if the model continued) but are
      inert — the solver never reads them. The simulation independently
      handles terminal-period accounting via the post-scan death-age extraction
      ([simulation.py:780–801](simulation.py#L780-L801)).

#### 5.3.8 Simulation Consistency

- [x] **Death is Bernoulli(1−ψ_eff)** — At
      [simulation.py:358–361](simulation.py#L358-L361): `psi_eff` is linearly
      interpolated between adjacent z-grid points using `(iz_lo, frac_z)`
      (the same bracket as the policy lookup), then `survives = u[0] <= psi_eff`.
      An agent dies with probability `1 − ψ_eff(t, z)`.
- [x] **Death timing matches Bellman** — Death is checked after consumption
      and portfolio return but before next-period income, matching the solver's
      convention that bequeathed wealth = invested savings × R_p (no income).
- [x] **No one survives past terminal_age** — `death_age` is capped at
      `model.terminal_age` ([simulation.py:786](simulation.py#L786)) since the
      simulation only runs the scan for `n_age = terminal_age - start_age + 1`
      periods; any agent still alive at the last period is recorded as
      `death_age = terminal_age`.

#### 5.3.9 Known Approximations

The following are inherent to the Catherine (2025) approach, not bugs:

- **Truncation bias:** The calibration matches Chetty targets using the full
  SSA table to age 119, but the model forces death at terminal_age = 99.
  Truncation bias ranges from 0.002 years (lowest z, who rarely survive to 99
  anyway) to 0.72 years (highest z, whose survival mass extends significantly
  past 99). The bias is monotonically increasing in z. Below the 1-year
  threshold but non-negligible for the richest agents.

- **Pre-40 mortality extrapolation:** χ is calibrated to match LE at age 40,
  but `survival_probs_2d` applies χ from age 22 onward. The Chetty data says
  nothing about pre-40 mortality by income. Cumulative survival from 22 to 40
  is 95.9% (lowest z) to 98.7% (highest z), a 2.8 pp gradient. The impact is
  small because SSA mortality at ages 22–39 is very low (< 0.25% per year).

- **Gaussian percentile approximation:** The mapping `Φ(z/σ_z)` assumes the
  unconditional z distribution is Gaussian, which is approximate with
  mixture-normal innovations. Maximum percentile error is on the order of
  1.3 pp; LE target error of order 0.47 years. Acceptable given ρ = 0.991.

---

## 6. Summary

| Component | Status | Key References |
|-----------|--------|----------------|
| CRRA utility functions | **Validated** | model.py:258–291 |
| CRRA in Euler equation | **Validated** | solver.py:1099, 1205, 1383 |
| Bequest utility functions | **Validated** | model.py:343–391 |
| Bequest in solver FOC | **Validated** | solver.py:484, 1129, 1236 |
| Bequest hoist optimization | **Validated** | solver.py:1235–1251 |
| Terminal age structure | **Validated** | solver.py:1480 |
| SSA life table data | **Validated** | mortality.py:63 |
| Chetty calibration targets | **Validated** | mortality.py:111 |
| σ_z computation | **Validated** | mortality.py:264 |
| LE formula (off-by-one fixed) | **Validated** | mortality.py:166–202 |
| χ root-finding | **Validated** | mortality.py:205–222 |
| survival_probs_2d array | **Validated** | mortality.py:276; precompute.py:463 |
| Solver integration (indexing, β·ψ) | **Validated** | solver.py:3088 |
| Simulation death draws | **Validated** | simulation.py:358–361 |
| z-to-percentile mapping | **Validated** | mortality.py:252–253 |
| Mortality cap (m ≤ 1) | **Validated** | mortality.py:307 |
| Terminal age ψ convention | **Validated** | solver.py:1480 |
| Truncation bias (99 vs 119) | **Quantified** | ≤ 0.72 yr (highest z) |
| Pre-40 mortality extrapolation | **Quantified** | 2.8 pp survival gradient 22→40 |
| Gaussian percentile approx. | **Quantified** | ≤ 0.47 yr LE target error |
| Annuity discount rate choice | **Undecided** | See Section 2.5 |
