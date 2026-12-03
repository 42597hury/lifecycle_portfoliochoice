# Term-Premium Scaling Proposal

## Purpose

The lifecycle model studies how real bills, long real bonds, and stocks fit into
a portfolio when expected returns and investment opportunities are predictable.
The baseline VAR uses three state variables,

```text
z_t = (cape_t, spr_t, y_1,t),
```

and two excess returns,

```text
x_t+1 = (xr_t+1, xb_t+1).
```

The one-year real bill yield `y_1,t` is the one-period safe real return from
year `t` to `t+1`. The long real bond is treated as an approximately 10-year
constant-maturity bond. Its excess return is not a primitive object: it is
constructed from the level and change of the 10-year real yield.

The proposed robustness experiment asks:

```text
How much of the lifecycle demand for long real bonds comes from the estimated
real term premium, as opposed to duration risk, short-rate hedging demand, and
stock/bond covariance?
```

The experiment should therefore adjust the long real yield before constructing
spreads and bond returns. This preserves the accounting link between yields,
spreads, and bond returns.

## Main Idea

Decompose the observed 10-year real yield into an expectations-hypothesis
component and a residual term-premium component:

```text
y_10_obs,t = y_10_EH,t + TP_t.
```

The expectations-hypothesis yield is the average expected path of future
one-year real bill yields:

```text
y_10_EH,t = (1 / 10) * sum_{j=0}^{9} E_t[y_1,t+j].
```

The residual is:

```text
TP_t = y_10_obs,t - y_10_EH,t.
```

Then construct a family of counterfactual long real yields:

```text
y_10_theta,t = y_10_EH,t + theta * TP_t
             = (1 - theta) * y_10_EH,t + theta * y_10_obs,t.
```

The parameter `theta` controls how much of the estimated term-premium residual
is retained:

```text
theta = 0     expectations-hypothesis yield, no estimated term premium
theta = 0.25  one quarter of the estimated term-premium residual
theta = 0.50  one half of the estimated term-premium residual
theta = 0.75  three quarters of the estimated term-premium residual
theta = 1     empirical observed 10-year real yield
```

This gives a parsimonious bridge from adjacent Campbell-Viceira-style models
with no term premium or one-factor short-rate dynamics to the empirical baseline
used in the thesis.

## Why This Is Preferable To Setting y_10 = y_1

Setting

```text
y_10,t = y_1,t
```

imposes a flat real yield curve. That is stronger than a zero-term-premium
assumption.

Under the expectations hypothesis, a long yield can differ from the current
short yield because future short rates are expected to change. If future real
short rates are expected to rise, the no-term-premium 10-year yield can be above
today's one-year yield. If future real short rates are expected to fall, it can
be below today's one-year yield.

Thus the zero-estimated-term-premium benchmark is:

```text
y_10,t = y_10_EH,t,
```

not:

```text
y_10,t = y_1,t.
```

## Step 1: Baseline Real Yields

The active baseline already constructs real yields from nominal Shiller data and
AR(1)-based inflation expectations. The current builder is:

```text
data/build_var_dataset_ar1_10y.py
```

For January year `t`, the inflation information set uses December `t-1`
inflation. This avoids using inflation realized during the return year.

The baseline real yields are:

```text
y_1,t       = y_1_nom,t  - E_t[pi_1,t]
y_10_obs,t = y_10_nom,t - E_t[pi_10,t].
```

The baseline spread is:

```text
spr_t = y_10_obs,t - y_1,t.
```

The baseline real long-bond return is constructed from `y_10_obs,t` using the
same 10-year constant-maturity approximation used by the active model.

## Step 2: Short-Rate Forecasting Model

To construct `y_10_EH,t`, the model needs forecasts of future one-year real
bill yields:

```text
E_t[y_1,t], E_t[y_1,t+1], ..., E_t[y_1,t+9].
```

The current short rate `y_1,t` is observed. The future short rates are not. The
main construction estimates a baseline state VAR once on the empirical
real-yield state:

```text
z_t = (cape_t, spr_obs,t, y_1,t).
```

The VAR is mean-pinned in the same style as the lifecycle return VAR:

```text
z_t+1 - z_bar = Phi * (z_t - z_bar) + eps_t+1.
```

The implied future real short-rate forecasts are:

```text
E_t[z_t+j] = z_bar + Phi^j * (z_t - z_bar),
E_t[y_1,t+j] = H_y * E_t[z_t+j],
```

where `H_y` selects the `y_1` entry. The expectations-hypothesis yield is:

```text
y_10_EH,t = (1 / 10) * sum_{j=0}^{9} H_y * E_t[z_t+j].
```

This forecasting VAR is estimated once using the empirical baseline state
`(cape, spr_obs, y_1)` and then held fixed for all theta values. This is
important: the expectations component is not re-estimated separately for each
counterfactual yield curve.

The state VAR is estimated on the full 1920-2011 VAR sample, matching the
active baseline's static full-sample AR(1) inflation-expectations treatment. It
should therefore be interpreted as a calibrated expectations rule, not as a
real-time out-of-sample forecast available to agents in early years.

There are two layers of expectations in the construction. First, the baseline
uses an inflation AR(1) to convert nominal yields into real yields. Second, the
term-premium scaling experiment uses a real-yield state VAR to forecast future
real short rates. The diagnostics report the state-VAR eigenvalues, the `y_1`
forecast equation, and the distance between `y_10_EH` and `y_1`.

In the current data build, the baseline state VAR has max `|eig(Phi)| = 0.9296`.
The `y_1` forecast row loads on `cape`, `spr`, and `y_1`; in particular, the
spread coefficient is positive (`+0.2477`). Thus a high empirical spread helps
forecast higher future real short rates in the EH component. The no-premium EH
yield is not empirically the same as a flat curve: `std(y_10_EH - y_1) =
1.50pp`, mean absolute difference is `1.18pp`, and the maximum absolute
difference is `5.09pp` over 1920-2011.

## Step 3: Term-Premium Residual

For each year, compute:

```text
TP_t = y_10_obs,t - y_10_EH,t.
```

This residual is interpreted as the estimated real term-premium component of
the observed long real yield. The word "estimated" is important. The residual
can include true real term premia, liquidity premia, measurement error,
inflation-expectation error, convexity effects, and short-rate model
misspecification.

The EH component is linearized. Convexity and Jensen terms are not separately
estimated; to the extent they matter, they are absorbed into `TP_t`. For this
reason the `theta = 0` case is best described as "no estimated real term
premium under the linearized EH construction."

## Step 4: Theta-Scaled Long Real Yields

For each value of `theta`, define:

```text
y_10_theta,t = y_10_EH,t + theta * TP_t.
```

The experiment can use a grid such as:

```text
theta in {0.00, 0.25, 0.50, 0.75, 1.00}.
```

The endpoints have clear interpretations:

```text
theta = 0:
  y_10_theta,t = y_10_EH,t.
  This is the expectations-hypothesis / no estimated real term premium case.

theta = 1:
  y_10_theta,t = y_10_obs,t.
  This exactly recovers the empirical baseline.
```

Intermediate values preserve part of the empirical term-premium residual while
remaining tied to the same short-rate expectations component.

## Step 5: Recompute The Spread

For each `theta`, recompute the VAR spread state:

```text
spr_theta,t = y_10_theta,t - y_1,t.
```

This is important. The spread in the VAR must come from the same long yield
used to price the bond. Otherwise the state variable and the bond return would
refer to different yield curves.

At `theta = 0`, the spread does not generally vanish. It becomes:

```text
spr_EH,t = y_10_EH,t - y_1,t,
```

which captures expected future short-rate movements.

Because the baseline EH forecast uses the empirical state VAR, the observed
spread can help forecast future real short rates. Thus, at `theta = 0`, the
counterfactual spread remains economically meaningful: it is the yield-curve
slope implied by expected future real short-rate movements, not compensation
for duration risk. The construction uses the empirical baseline spread only in
the once-estimated expectations model; after `y_10_theta` is created, the
lifecycle VAR is estimated on the theta-specific `spr_theta` and `xb_theta`
series.

## Step 6: Recompute Bond Returns

For each `theta`, compute long real bond returns from the adjusted long real
yield using the same constant-maturity formula as the baseline.

Let `D_theta,t` be the approximate duration of the 10-year bond at the
counterfactual yield. The one-year real log holding-period return is:

```text
r_10_theta,t = D_theta,t-1 * y_10_theta,t-1
               - (D_theta,t-1 - 1) * y_10_theta,t.
```

The excess long-bond return over the one-year real bill is:

```text
xb_theta,t = r_10_theta,t - y_1,t-1.
```

This keeps the bond risky even at `theta = 0`, because the long yield changes
when expected future short rates change.

If the bond were modeled as a pure zero-coupon 10-year bond, the corresponding
log-linear duration would be fixed at `D = 10`. The active model instead keeps
the existing Campbell-Lo-MacKinlay-style constant-maturity approximation used
for the Shiller long yield, where the duration is mildly yield-dependent.

## Step 7: Estimate Or Feed The VAR

For each `theta`, form a dataset with the same column schema as the active
baseline:

```text
year, cape, spr, y_1, xr, xb
```

where:

```text
spr = spr_theta
xb  = xb_theta.
```

The stock excess return `xr` is unchanged. The real bill yield `y_1` is
unchanged. The CAPE state is unchanged.

The lifecycle model can then be run on each theta-specific dataset. This gives
a sequence of return systems ranging from a no-estimated-term-premium
short-rate-driven real bond market to the empirical observed real bond market.

## Interpretation

The preferred thesis interpretation is:

```text
I construct a sequence of counterfactual real yield curves that interpolate
between an expectations-hypothesis 10-year real yield and the empirical
observed 10-year real yield. The interpolation parameter theta controls the
share of the estimated real term-premium residual retained in the long yield.
For each theta, I recompute the term spread and long-bond returns from the
same counterfactual yield curve before estimating the lifecycle return process.
```

The `theta = 0` case should be called:

```text
no estimated real term premium
```

or:

```text
expectations-hypothesis counterfactual.
```

It should not be called a full no-arbitrage term-structure model.

## What The Experiment Identifies

The theta experiment separates three roles of long real bonds:

1. The average and time-varying term-premium component of long yields.
2. Duration exposure to changes in expected future real short rates.
3. Covariance with stocks, valuation states, and the real bill rate in the VAR.

At `theta = 0`, the model removes the estimated term-premium residual but keeps
duration risk induced by movements in expected future short rates.

At `theta = 1`, the model returns to the empirical baseline.

Comparing lifecycle allocations across theta values shows how much long-bond
demand depends on the empirical term-premium component versus the hedging role
of real duration.

## Limitations

This is a semi-structural robustness experiment, not a full structural term
structure model.

The main limitations are:

1. The short-rate expectation model is a parsimonious baseline state VAR, not a
   full no-arbitrage affine model.
2. The residual `TP_t` is an estimated term-premium proxy, not a directly
   observed market price of duration risk.
3. Scaling `TP_t` is a partial-equilibrium counterfactual. It changes long
   yields and bond returns but does not endogenize stocks, labor income,
   monetary policy, or equilibrium risk prices.
4. The constant-maturity approximation is retained for all counterfactual
   yields.
5. The construction removes the estimated yield premium, not necessarily the
   finite-sample realized average excess return.
6. Persistent short-rate forecasts can be sensitive in small samples. The
   builder therefore writes a short-rate sensitivity table using one-factor
   AR(1) alternatives, fixed `rho` values, and a post-1980 fit.

These limitations are acceptable for a thesis robustness exercise if they are
stated clearly.

## Why This Is Coherent

The method is coherent because the long real yield, the spread state, and the
long-bond return are all constructed from the same counterfactual yield series.
This is more internally consistent than shifting the mean of `xb` directly
inside the VAR while leaving the yield curve unchanged.

It is also more appropriate than imposing a flat yield curve. Under the
expectations hypothesis, the spread remains meaningful as a predictor of future
short rates. What disappears at `theta = 0` is the estimated residual term
premium in the long yield, not the entire term spread.

## Code And Data Construction

The accompanying implementation is:

```text
data/build_var_dataset_term_premium_scale.py
```

It writes theta-specific datasets to:

```text
data/term_premium_scaling/
```

Each theta dataset has the same columns as the active baseline:

```text
year, cape, spr, y_1, xr, xb
```

Additional diagnostic files record the expectations-hypothesis yield, the
estimated term-premium residual, the theta-scaled yields, and moment summaries.

The model-level config interface is:

```python
from configs._canonical import resolve_var_csv_path

TERM_PREMIUM_THETA = 0.50
VAR_CSV_PATH = resolve_var_csv_path(TERM_PREMIUM_THETA)
```

or, for a complete config example:

```text
configs/run_term_premium_theta0.py
```

The generated theta datasets must exist before a theta run:

```text
python data/build_var_dataset_term_premium_scale.py
```

The baseline `data/var_dataset.csv` is not overwritten by this robustness
builder.

## Recommended Thesis Wording

```text
As a robustness exercise, I construct a sequence of counterfactual real yield
curves that interpolate between an expectations-hypothesis 10-year real yield
and the empirical observed 10-year real yield. The expectations-hypothesis
component is computed as the average expected path of future one-year real bill
yields, with expectations generated by a parsimonious baseline VAR for the
real-yield state `(cape, spr, y_1)`. The residual between the observed 10-year
real yield and this
expectations-hypothesis yield is interpreted as an estimated real term-premium
component. I scale this residual by theta and then recompute the term spread
and long-bond returns from the resulting counterfactual yield curve. The case
theta = 0 is a no estimated real term premium counterfactual, while theta = 1
recovers the empirical baseline.
```

And the caveat:

```text
This exercise is a semi-structural, partial-equilibrium robustness check rather
than a no-arbitrage term-structure model. The residual term-premium component
may include liquidity effects, measurement error, inflation-expectation error,
convexity effects, and short-rate forecast misspecification.
```

## Literature Guide

The closest portfolio-choice template is:

- Campbell, Chan, and Viceira (2003), "A Multivariate Model of Strategic Asset
  Allocation", Journal of Financial Economics.

For the long real bond hedging motive:

- Campbell and Viceira (2001), "Who Should Buy Long-Term Bonds?", American
  Economic Review.

For the expectations-hypothesis interpretation of yield spreads:

- Campbell and Shiller (1991), "Yield Spreads and Interest Rate Movements: A
  Bird's Eye View", Review of Economic Studies.

Additional references for the decomposition and caveats:

- Campbell, Lo, and MacKinlay (1997), "The Econometrics of Financial Markets",
  Chapters 10-11.
- Kim and Wright (2005), Federal Reserve FEDS, for the canonical definition of
  a term premium as yield minus expected average future short rates.
- Joslin, Singleton, and Zhu (2011), Review of Financial Studies, for the link
  between VAR factor dynamics and affine term-structure models.
- Pflueger and Viceira (2011), Annual Review of Financial Economics, for
  real-bond expectations-hypothesis and liquidity/risk-premium caveats.
- Stambaugh (1999), Journal of Financial Economics, for persistence-related
  finite-sample issues in predictive settings.
