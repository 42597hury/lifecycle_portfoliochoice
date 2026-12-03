# Returns and Financial State Variables

This document specifies the data construction and the VAR estimator that
deliver the financial inputs to the lifecycle portfolio-choice solver.
It is the authoritative methodology reference. Earlier nominal-, AAA-,
CP-, and `rtb`-based experiments live in `docs/archive/` and
`docs/scans/` and are not used by the active pipeline.

The active dataset is built by [data/build_var_dataset_real_eh_lambda.py](../data/build_var_dataset_real_eh_lambda.py)
on top of [data/build_var_dataset_ar1_10y.py](../data/build_var_dataset_ar1_10y.py).
Sampling uncertainty is quantified by the bootstrap procedure documented
in [docs/BOOTSTRAP_VAR_INFERENCE_RESULTS.md](BOOTSTRAP_VAR_INFERENCE_RESULTS.md).

## 1. Overview

We construct a five-variable annual VAR over the sample 1920-2011
(T = 92) from raw nominal yields, the price level, and CAPE. The
construction proceeds in stages: an inflation-expectations model,
proxy real yields by Fisher conversion, a two-variable construction
VAR for short-rate forecasting, a closed-form expectations-hypothesis
(EH) real long yield, a term-premium residual, a lambda-parameterised
real long yield, a Campbell-Lo-MacKinlay constant-maturity bond return,
excess returns over the real bill, and finally a restricted mean-pinned
final VAR. At `lambda = 0` the final VAR additionally imposes an
EH-coherence restriction on the bond excess return row.

The lambda parameter is an analytic sensitivity dial that interpolates
between the pure EH-implied long yield (`lambda = 0`) and the
data-implied real long yield (`lambda = 1`). It is **not**
econometrically identified; reporting is across the discrete grid
`{0, 0.5, 1}`.

## 2. Data

Two raw files:

- **Shiller chapter 26** (`data/Thesisdata/chapt26 (2).xlsx`):
  January annual observations of the equity price index `P`, dividend
  `D`, one-year nominal Treasury rate `R` (in percent), ten-year
  nominal Treasury yield `RLONG` (in percent), and `CPI`, 1872-present.
- **Shiller monthly** (`data/Thesisdata/ie_data.xls`):
  monthly `CPI` (1871-present, full Shiller backfill) and monthly
  Cyclically Adjusted Price-Earnings ratio (`CAPE`). The monthly CPI
  builds the Dec-Dec inflation series; CAPE is sampled at January of
  each year.

Estimation sample is 1920-2011 inclusive, `T = 92`. Bond maturity
`n = 10` years.

## 3. Inflation expectations: AR(1)

Build Dec-over-Dec log inflation from monthly CPI:

```text
pi[t] = log( CPI[Dec year t] / CPI[Dec year t-1] ).
```

Fit a stationary AR(1) by OLS on the **full Shiller monthly history**
(1872+, ~150 observations after differencing):

```text
pi[t+1] = a + phi * pi[t] + eps[t+1].
```

Production point estimates:

```text
a   = +1.289 pp
phi = +0.3884
mu  = a / (1 - phi) = +2.107 pp.
```

Full-sample (not 1920-2011-restricted) estimation is a deliberate
choice: the long-run mean of inflation is more precisely identified by
using all available data, and the AR(1) parameters are treated as
known constants in downstream construction.

The inflation state observable at January year `t` is

```text
pi_info[t] = pi[t - 1]
```

(the most recent Dec-Dec inflation realised by January `t`). Under
the AR(1) the closed-form average expected log inflation over the next
`n` years is

```text
(1/n) * sum_{j=1..n} E_t[pi[t+j]] = mu + m_n(phi) * (pi_info[t] - mu),
                          m_n(phi) = phi * (1 - phi^n) / ((1 - phi) * n).
```

The multiplier `m_n(phi)` reduces to `phi` at `n = 1` and tends to one
as `phi -> 1`. For `n = 10` and `phi = 0.3884` we have
`m_10 = 0.0635`, so the ten-year average forecast is close to the
unconditional mean. We use:

```text
E1[t]  = mu + phi      * (pi_info[t] - mu)         (one-year forecast)
E10[t] = mu + m_10(phi) * (pi_info[t] - mu).        (ten-year average forecast)
```

## 4. Proxy real yields by Fisher conversion

Convert percent yields to log gross and deflate by the matching
expected-inflation horizon:

```text
y_1_nom[t]  = log(1 + R[t] / 100)
y_n_nom[t]  = log(1 + RLONG[t] / 100)
y_1[t]      = y_1_nom[t] - E1[t]
y_n_real[t] = y_n_nom[t] - E10[t]
spr_obs[t]  = y_n_real[t] - y_1[t].
```

`y_n_real` is the **proxy** real long yield: the Fisher conversion
assumes the nominal-real spread equals expected inflation, absorbing
any inflation risk premium into the construction. We do not separately
identify an inflation risk premium; this is a maintained
simplification, justified by the lack of TIPS data over the bulk of the
sample.

## 5. Two-variable construction VAR

To decompose the real long yield into EH and residual components we fit
a mean-pinned VAR(1) on the two-variable state

```text
z[t] = ( y_1[t], spr_obs[t] )'
```

over the 1920-2011 sample. Mean-pinning constrains the unconditional
mean to equal the sample mean exactly:

```text
z_bar    = (1/T) * sum_t z[t]
Z[t]     = z[t] - z_bar
Z[t+1]   = Phi_R * Z[t] + u[t+1]            (OLS without intercept)
Omega_R  = (1 / (T - 1 - 2)) * residual' * residual.
```

The constant of the implied VAR in levels is recovered as
`(I - Phi_R) * z_bar`. Mean-pinning is the
Campbell-Chan-Viceira (2003) constrained estimator: one
exact-identifying restriction on the unconditional mean,
standard in lifecycle-portfolio VARs where `z_bar` is economically
meaningful (average real bill, average real spread).

A two-variable state is the minimal sufficient statistic for
forecasting future short rates under two-factor term-structure models
and is what permits the closed-form EH long yield below. Richer states
(e.g. Cochrane-Piazzesi 2005 forward-rate factors) are not pursued
here.

Production point estimates (1920-2011):

```text
z_bar     = ( +2.02 pp,  +0.72 pp )
Phi_R     = (( +0.890, +0.261 ),
             ( +0.049, +0.652 ))
max|eig|  = 0.94   (stationary)
```

## 6. The expectations-hypothesis real long yield

Under the construction VAR, the conditional expectation of the future
real short rate at horizon `j` has the closed form

```text
E_t[ y_1[t+j] ] = z_bar[0] + H1 * Phi_R^j * Z[t],
```

where `H1 = (1, 0)` selects `y_1` from the two-variable state. The
n-period EH real long yield is the unweighted mean of these forecasts:

```text
y_10_EH[t] = (1/n) * sum_{j=0..n-1} E_t[ y_1[t+j] ]
           = z_bar[0] + (1/n) * S_n * Z[t]
S_n        = sum_{j=0..n-1} H1 * Phi_R^j      (length 2).
```

The vector `S_n` is computed by accumulating powers of `Phi_R` for
`j = 0, ..., 9`. This is an exact closed form given the construction
VAR; there is no numerical approximation.

`y_10_EH` is the real long yield that would prevail under the
expectations hypothesis (no risk-premium adjustment). EH is empirically
rejected (Fama-Bliss 1987, Cochrane-Piazzesi 2005), so we use
`y_10_EH` as a defined benchmark rather than as a tested hypothesis.

## 7. The term-premium residual

The gap between the data-implied real long yield and the EH-implied
real long yield is

```text
TP_R[t] = y_n_real[t] - y_10_EH[t].
```

`TP_R` is an arithmetic residual, not the output of an estimator; we
refer to it throughout as the **term-premium residual** and do not
interpret it as a structural risk premium. Sample statistics over
1920-2011: `E[TP_R] ~= +0.72 pp`, `sd(TP_R) ~= 0.95 pp`, range
roughly `-0.8 pp` to `+3.7 pp`.

## 8. The lambda-loaded real long yield

The central methodological choice is to parameterise the real long
yield delivered to the lifecycle solver as a convex combination of the
EH-implied yield and the term-premium residual:

```text
y_10(lam)[t] = y_10_EH[t] + lam * TP_R[t]
spr(lam)[t]  = y_10(lam)[t] - y_1[t].
```

- At `lam = 0`: `y_10(0) = y_10_EH`. Pure EH benchmark, no term-premium
  residual. By iterated expectations the bond excess return has zero
  conditional mean under this maintained model.
- At `lam = 1`: `y_10(1) = y_10_EH + TP_R = y_n_real`. Data-implied
  long yield; full term-premium residual is passed to the solver.
- For `lam in (0, 1)`: intermediate; reported at `lam = 0.5`.

The parameter `lam` is **not** econometrically identified. It is an
analytic sensitivity dial that quantifies how much of the
term-premium residual is loaded into the long yield input to the
lifecycle solver. Reporting is across the discrete grid `{0, 0.5, 1}`;
sampling uncertainty at each `lam` is in
[BOOTSTRAP_VAR_INFERENCE_RESULTS.md](BOOTSTRAP_VAR_INFERENCE_RESULTS.md).

Each dataset variant is written to disk as
`data/real_eh_lambda_scaling/var_dataset_lambda_{LAM}.csv` with
`LAM in {0p00, 0p25, 0p50, 0p75, 1p00}`. The active canonical config
[configs/_canonical.py](../configs/_canonical.py) selects one of these
variants per lifecycle run via `TERM_PREMIUM_THETA = lam`. (The config
constant retains the name `THETA` for backward compatibility with the
earlier nominal pipeline; in the active real-EH-lambda construction it
is interpreted as the lambda loading.)

## 9. CAPE state variable

Sample Shiller CAPE at January of each year and transform:

```text
cape[t] = -log( CAPE_Shiller[t] ).
```

The negative log is a standard convention (cf. Campbell-Viceira 2002).
High `cape[t]` corresponds to a low CAPE ratio, empirically associated
with higher subsequent stock returns.

## 10. Constant-maturity real bond return

Given `y_10(lam)`, compute the one-year real log return on a
constant-maturity ten-year bond using the Campbell-Lo-MacKinlay
duration approximation. Let `Dur` denote modified duration (using
`Dur` rather than `D` to avoid collision with the dividend):

```text
Y[t]    = exp(y_10(lam)[t]) - 1                       (simple yield)
g[t]    = 1 + Y[t] = exp(y_10(lam)[t])
Dur[t]  = (1 - g[t]^(-n)) / (1 - g[t]^(-1))           (Dur -> n at y -> 0)
r_bond[t] = Dur[t-1] * y_10(lam)[t-1] - (Dur[t-1] - 1) * y_10(lam)[t].
```

The zero-yield limit `Dur -> n` is handled in code by a finite-difference
cutoff at `|Y| < 1e-8`. The approximation is exact for a one-period
zero-coupon bond and first-order for constant-maturity bonds; it is
the standard convention in Campbell-Viceira (2002).

## 11. Excess returns

```text
xb[t] = r_bond[t] - y_1[t-1]
xr[t] = log( (P[t] + D[t]) / P[t-1] ) - pi_info[t] - y_1[t-1].
```

The bond excess return subtracts the ex ante real bill `y_1[t-1]`
(known at the start of the holding period). The stock excess return
deflates the Jan(t-1)-to-Jan(t) gross stock return by
`pi_info[t] = pi[t-1]`, the Dec(t-2)-to-Dec(t-1) inflation realised
over (to a one-month approximation) the same calendar window, then
nets out the lagged real bill.

The bond return depends on `lam` through `r_bond[t]`. The stock
excess return does not. Across the lambda grid only `spr` and `xb`
differ; `cape`, `y_1`, and `xr` are identical. The comparative static
across `lam` is therefore cleanly attributable to the bond-construction
choice.

## 12. Final lifecycle VAR

The final estimation sample contains five variables in fixed order:

```text
z[t] = ( cape[t], spr(lam)[t], y_1[t], xr[t], xb[t] )'
```

with state block `(cape, spr, y_1)` (indices 0, 1, 2) and return block
`(xr, xb)` (indices 3, 4).

| Variable | Role | Definition | Units |
|---|---|---|---|
| `cape` | state | `-log(CAPE_t)` | log level |
| `spr` | state | `y_10(lam)[t] - y_1[t]` | log-yield spread |
| `y_1` | state | real one-year log bill yield | annual log return |
| `xr` | return | stock log excess return | annual log excess |
| `xb` | return | bond log excess return at this lambda | annual log excess |

There is no separate `rtb` return variable. The bill is real-risk-free
by construction:

```text
log R_bill,t+1 = y_1,t.
```

### 12.1 Maintained restrictions

The estimator imposes two restrictions in every lambda case and a
third only at `lam = 0`:

**(R1) Lagged-return exclusion.** Only lagged state variables enter
each equation. Equivalently the columns of `Phi` corresponding to
lagged `xr` and `xb` are zero by construction:

```text
Phi[:, j] = 0 for j in {3, 4}.
```

This rules out feedback from realised excess returns into future state
dynamics. It is a standard restriction (Campbell-Viceira 2002).

**(R2) Mean-pinning.** As in the construction VAR, the unconditional
mean of the full VAR is constrained to equal the sample mean:

```text
z_bar = (1/T_lam) * sum_t z[t]
Z[t]  = z[t] - z_bar
Z[t+1] = Phi * Z[t] + v[t+1].
```

The intercept is recovered as `const = (I - Phi) * z_bar`. The
residual covariance is `Omega = (1/(T_lam - 1 - 3)) * v' * v`, a 5x5
matrix.

The effective sample size in the production CSV used by the lifecycle
solver is `T = 92`, because the production builder has access to the
1919 long yield through the full-range master table. In the bootstrap
implementation the donor panel is restricted to [1920, 2011] and the
first resampled row is dropped to a CLM lookback NaN, giving
`T_lam = 91`. The bootstrap point estimate and the bootstrap
distribution are therefore both based on the 91-row identity-resample
estimator; this differs from the 92-row CSV-based estimator the solver
consumes by approximately one observation of finite-sample variation.

**(R3) EH coherence at `lam = 0` only.** When `lam = 0` the maintained
model is that the long yield equals the EH-implied yield exactly,
which by iterated expectations implies `E_t[xb[t+1]] = 0` in
population. We impose this directly on the bond-row of the VAR:

```text
z_bar[xb]  = 0
Phi[xb, :] = 0.
```

The residual covariance for the `xb` row is then computed from the raw
`xb` realisations rather than centred on the sample mean, so
`Omega[xb, xb]` is the second moment of `xb` and cross-covariances
`Omega[xb, k]` are uncentred on the `xb` side. The `xr` row is **not**
restricted at any lambda. This is the `restricted_eh` estimator at
`lam = 0`; at `lam > 0` the bond row is freely estimated under (R1)
and (R2) only — the `restricted` estimator.

### 12.2 Sample statistics (canonical, `lam = 1.0`, 1920-2011)

```text
state means (z_bar):  cape = -2.727,  spr = +0.72 pp,  y_1 = +2.02 pp
return means:         xr   = +4.83 pp,  xb  = +0.61 pp
Sharpe (Jensen-adj):  xr   = +0.346,  xb   = +0.129
max|eig(Phi_state)|:  0.93
equation R^2:         cape = 0.80, spr = 0.37, y_1 = 0.65, xr = 0.10, xb = 0.13
```

The state block is jointly persistent (max eigenvalue near unity but
inside it). The spread predicts moderate variation in returns
(`xb` R^2 = 13%). The unconditional Sharpe of the bond is positive
but modest.

## 13. Portfolio return convention

The lifecycle solver constructs gross log returns by adding the bill
yield to the excess return:

```text
log R_stock,t+1 = y_1,t + xr,t+1
log R_bond,t+1  = y_1,t + xb,t+1.
```

The portfolio log return adds an Ito vol-drag (Jensen) correction
sourced from the unconditional return-block covariance `Sigma_rr`
(CCV w8566 eq. 10). The scalar entries `sigma2_xr`, `sigma2_xb`,
`sigma_xrxb` are extracted from `Sigma_rr` in
[lifecycle/precompute.py](../lifecycle/precompute.py); the portfolio
log return is then assembled by `_ccv_log_return_and_grad` in
[lifecycle/solver.py](../lifecycle/solver.py) and by the parallel
expression in [lifecycle/simulation.py](../lifecycle/simulation.py):

```text
log R_p,t+1 = y_1,t
            + alpha_s * xr,t+1 + alpha_b * xb,t+1
            + 0.5 * (alpha_s * sigma2_xr + alpha_b * sigma2_xb)
            - 0.5 * (alpha_s^2 * sigma2_xr
                     + 2 * alpha_s * alpha_b * sigma_xrxb
                     + alpha_b^2 * sigma2_xb).
```

The variances `sigma2_xr`, `sigma2_xb` and covariance `sigma_xrxb` are
entries of the **unconditional** `Sigma_rr`, **not** of the
inner-quadrature residual `Sigma_r_cond` (see
[lifecycle/precompute.py](../lifecycle/precompute.py) for why the
unconditional matrix is the right object here).

## 14. Timing

Rows are labelled by the realisation year. Row `t` contains states
observed at January `t` and returns realised over `Jan(t-1) -> Jan(t)`.

```text
January year t:
  observe        cape[t], spr(lam)[t], y_1[t]
  y_1[t]         uses Shiller R[t] and pi_info[t] = pi[t-1]
  y_10(lam)[t]   uses Shiller RLONG[t], pi_info[t], the construction VAR,
                 and the lambda loading

During (t, t+1):
  bill earns          y_1[t]
  stocks realise      xr[t+1]
  long bond realises  xb[t+1]

VAR estimation:
  row t states predict row t+1 returns.
```

The stock-return deflator `pi_info[t] = pi[t-1]` is the Dec(t-2)-to-Dec(t-1)
inflation, a one-month approximation to the Jan(t-1)-to-Jan(t) realised
inflation. The yields use the same December vintage by construction.

The builder verifies the identities

```text
spr(lam)[t] = y_10(lam)[t] - y_1[t]
y_1[t]      = y_1_nom[t] - E1[t]
xb[t]       = r_bond[t]   - y_1[t-1].
```

## 15. Identifying assumptions

For reference, the maintained (non-tested) assumptions of the pipeline:

1. Inflation expectations are well-described by a stationary AR(1) on
   Dec-Dec log CPI, fit on the full Shiller monthly history.
2. Fisher conversion is correct: the nominal-real spread equals
   expected inflation, with no separate inflation risk premium.
3. The two-variable state `(y_1, spr_obs)` is sufficient for
   forecasting future short rates under the construction VAR.
4. Mean-pinning to the sample mean does not introduce material
   small-sample bias in the construction VAR or the final VAR.
5. The EH benchmark is used as the definition of the `lam = 0`
   endpoint, not as a tested hypothesis.
6. Lambda is an analytic sensitivity dial, not a structurally
   identified parameter.
7. The Campbell-Lo-MacKinlay duration approximation is sufficiently
   accurate at annual frequency and ten-year maturity.
8. Lagged returns do not predict future state variables (the (R1)
   restriction).
9. At `lam = 0` the EH-coherence restriction `E[xb] = 0` and
   `Phi[xb, :] = 0` holds in population.

The bootstrap inference described in
[BOOTSTRAP_VAR_INFERENCE_RESULTS.md](BOOTSTRAP_VAR_INFERENCE_RESULTS.md)
quantifies sampling uncertainty *conditional on* these assumptions; it
does not test them.

## 16. Pipeline summary

```text
Raw inputs (Shiller chap_26 annual + Shiller monthly):
   R[t], RLONG[t], P[t], D[t], CPI_monthly, CAPE_monthly
        |
        v
[Section 3]  Inflation AR(1) on Dec-Dec log CPI, full Shiller history
             -> phi, mu
        v
[Section 4]  Proxy real yields by Fisher conversion
             -> y_1[t], y_n_real[t], spr_obs[t]
        v
[Section 5]  Two-variable construction VAR (mean-pinned, 1920-2011)
             -> Phi_R, z_bar_R, Omega_R
        v
[Section 6]  Closed-form EH real long yield
             -> y_10_EH[t]
        v
[Section 7]  Term-premium residual
             -> TP_R[t] = y_n_real[t] - y_10_EH[t]
        v
[Section 8]  Lambda-loaded real long yield, for each lam in
             {0, 0.25, 0.5, 0.75, 1.0}
             -> y_10(lam)[t], spr(lam)[t]
        v
[Section 10] Campbell-Lo-MacKinlay duration bond return
             -> r_bond(lam)[t]
        v
[Section 11] Excess returns
             -> xb(lam)[t], xr[t]
        v
[Section 12] Final five-variable VAR (cape, spr(lam), y_1, xr, xb)
             with (R1) lagged-return exclusion, (R2) mean-pinning,
             and (R3) EH coherence on the xb row at lam = 0
             -> Phi, z_bar, Omega per lambda
        |
        v
   To the lifecycle solver.
```

Each step is a deterministic transformation; the only stochastic
operations are the OLS regressions in sections 3, 5, and 12.

## 17. Code references

- [data/build_var_dataset_ar1_10y.py](../data/build_var_dataset_ar1_10y.py) — inflation AR(1), proxy real yields, baseline `lam = 1.0` dataset, and the helper `build_full_table()` used by the lambda builder.
- [data/build_var_dataset_real_eh_lambda.py](../data/build_var_dataset_real_eh_lambda.py) — construction VAR, EH yield, `TP_R`, per-lambda CSV outputs at `data/real_eh_lambda_scaling/`.
- [lifecycle/var.py](../lifecycle/var.py) — final-VAR estimators `restricted` and `restricted_eh`; system builders; partitioning into state and return blocks.
- [lifecycle/precompute.py](../lifecycle/precompute.py) — state grid, conditional return means, return quadrature, unconditional `Sigma_rr` used in the Ito drag.
- [lifecycle/solver.py](../lifecycle/solver.py) — uses `log R_bill = state[y_1]` and integrates `xr`, `xb`.
- [lifecycle/simulation.py](../lifecycle/simulation.py) — same real-yield return convention in simulation.
- [lifecycle/bootstrap/](../lifecycle/bootstrap/) — bootstrap inference for the entire pipeline above; see [BOOTSTRAP_VAR_INFERENCE_RESULTS.md](BOOTSTRAP_VAR_INFERENCE_RESULTS.md).
- [tests/test_bootstrap_identity.py](../tests/test_bootstrap_identity.py) — identity test that verifies the bootstrap pipeline reproduces the production CSVs to floating-point precision (atol=1e-12).
