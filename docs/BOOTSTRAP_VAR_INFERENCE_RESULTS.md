# Bootstrap inference for the lifecycle VAR system

**Run date:** 2026-05-25
**Pipeline:** [lifecycle/bootstrap/](../lifecycle/bootstrap/)
**Sample:** 1920-2011 annual (T=92 donor rows and T=92 final-VAR observations)

## Methodology

Because the real-yield and bond-return variables are generated through a
multi-stage construction, final-stage VAR standard errors understate
uncertainty. We therefore use an end-to-end stationary block bootstrap
(Politis-Romano 1994) of the annual primitive panel, with mean block
length 8. In each bootstrap draw we reconstruct proxy real yields,
re-estimate the 2-variable real-rate
construction VAR, recompute the EH real long yield and the term-premium
residual, and rebuild the lambda-specific return systems. In the headline
run the inflation AR(1) is held fixed to the production estimate; its
re-estimation is reserved for the stated robustness run. The final
lifecycle VAR is then re-estimated under the production restrictions
(EH-coherence at lambda=0; lagged-state-only at lambda>0). Draws are
**paired across lambda**, so uncertainty in comparative statics reflects
the common resampled history. Each sampled donor row carries its original
predecessor inputs for the annual stock and bond return, so a newly sampled
block does not create a return between unrelated years.

Two runs are reported:

- **Headline run** (`data/bootstrap_conditional/`): B=1000, AR(1) held at
  the production full-sample estimate (phi=0.388, mu=2.11%). This is
  closest to the implemented production estimator, because production
  uses the full-sample monthly inflation AR(1) (fit on Shiller's
  1872-present monthly CPI) in construction. Yields and returns are
  rebuilt per draw.
- **Conservative robustness** (`data/bootstrap/`): B=1000, AR(1) refit
  on the resampled annual `pi_info` sequence. Adds inflation-model
  sampling uncertainty using only the resampled annual panel, which
  is a different information set from production. Use this to bound
  how much extra uncertainty there would be if the inflation
  expectations model were re-estimated from the same sample as the
  rest of the pipeline.

The bootstrap assesses sampling stability of the constructed return
systems. It is **not** interpreted as identifying a structural real term
premium. Maintained-model uncertainty (AR(1) inflation specification,
EH decomposition, CLM duration, lambda-loading interpretation) is not
captured.

## Self-verification (Section 5 of handoff)

| Check | Conditional (headline) | Refit (robustness) |
|---|---|---|
| Identity test (`tests/test_bootstrap_identity.py`): 6/6 | PASS | PASS |
| Construction VAR `P(max\|eig\|<1)` | 1.000 | 1.000 |
| Final state VAR `P(max\|eig\|<1)` | 1.000 | 1.000 |
| Restricted-EH zero check at lambda=0 (50 random draws) | 0 violations | 0 violations |
| Pairing sanity `corr(E_xb_1, E_xb_0)` | 0.687 | 0.751 |
| Paired vs unpaired variance (`Var(diff) < Sum of marginals`) | 2.50e-5 < 4.62e-5 | 3.30e-5 < 5.97e-5 |
| Final-VAR failure rate | 0/1000 | 0/1000 |

All stable, no draws dropped.

## Table 1: Marginal moments and coefficients (headline run, B=1000, conditional AR(1))

90% intervals are [p05, p95]. All quantities other than `Phi*` and
`state_max_eig` are in log-decimal units (multiply by 100 for percentage
points). Returns are Jensen-adjusted where the Sharpe is computed.

### lambda = 0.0 (EH-restricted xb row)

| stat | point | boot mean | boot sd | p05 | p95 |
|---|---:|---:|---:|---:|---:|
| E[xb] | -0.0015 | -0.0008 | 0.0024 | -0.0051 | +0.0033 |
| sd(xb) | 0.0595 | 0.0410 | 0.0085 | 0.0282 | 0.0557 |
| Sharpe(xb) | +0.005 | -0.000 | 0.058 | -0.095 | +0.100 |
| state max\|eig\| | 0.930 | 0.798 | 0.067 | 0.679 | 0.896 |
| corr(v_y10, v_xb) | -0.987 | -0.803 | 0.074 | -0.915 | -0.669 |

At lambda=0 the EH restriction `Phi[xb,:]=0` and `E[xb]=0` is imposed
inside each bootstrap draw. The non-zero point `E[xb] = -0.15pp` and its
bootstrap interval report sample return moments; the zero restriction applies
to the VAR conditional-mean parameters `z_bar[xb]` and `Phi[xb,:]`.

### lambda = 0.5

| stat | point | boot mean | boot sd | p05 | p95 |
|---|---:|---:|---:|---:|---:|
| E[xb] | +0.0024 | +0.0027 | 0.0042 | -0.0042 | +0.0097 |
| sd(xb) | 0.0580 | 0.0484 | 0.0059 | 0.0389 | 0.0581 |
| Sharpe(xb) | +0.071 | +0.079 | 0.087 | -0.072 | +0.221 |
| Phi_xb_spr | +1.117 | +1.136 | 0.810 | -0.213 | +2.484 |
| Phi_xb_y1 | +0.449 | +0.485 | 0.518 | -0.385 | +1.391 |
| state max\|eig\| | 0.930 | 0.798 | 0.067 | 0.679 | 0.896 |
| corr(v_y10, v_xb) | -0.992 | -0.648 | 0.123 | -0.841 | -0.429 |

### lambda = 1.0

| stat | point | boot mean | boot sd | p05 | p95 |
|---|---:|---:|---:|---:|---:|
| E[xb] | +0.0061 | +0.0060 | 0.0064 | -0.0047 | +0.0163 |
| sd(xb) | 0.0635 | 0.0624 | 0.0092 | 0.0457 | 0.0774 |
| Sharpe(xb) | +0.129 | +0.125 | 0.103 | -0.048 | +0.288 |
| Phi_xb_spr | +1.505 | +1.459 | 0.677 | +0.355 | +2.634 |
| Phi_xb_y1 | +0.406 | +0.468 | 0.401 | -0.167 | +1.130 |
| state max\|eig\| | 0.930 | 0.798 | 0.067 | 0.679 | 0.896 |
| corr(v_y10, v_xb) | -0.989 | -0.549 | 0.160 | -0.804 | -0.267 |

## Table 2: Paired differences across lambda (main run)

Paired differences use the same resampled history within a draw. The
right-most column is the bootstrap probability that the difference is
positive.

### Conditional AR(1) (headline, B=1000)

| stat | lam_a - lam_b | point | sd | p05 | p95 | P(>0) |
|---|---|---:|---:|---:|---:|---:|
| E[xb] | 1.0 - 0.0 | +0.0076 | 0.0050 | -0.0019 | +0.0150 | **0.904** |
| E[xb] | 1.0 - 0.5 | +0.0037 | 0.0024 | -0.0010 | +0.0072 | 0.903 |
| E[xb] | 0.5 - 0.0 | +0.0039 | 0.0026 | -0.0009 | +0.0078 | 0.906 |
| Sharpe(xb) | 1.0 - 0.0 | +0.124 | 0.072 | -0.001 | +0.240 | **0.949** |
| Sharpe(xb) | 1.0 - 0.5 | +0.057 | 0.028 | +0.004 | +0.092 | 0.967 |
| Sharpe(xb) | 0.5 - 0.0 | +0.067 | 0.049 | -0.006 | +0.158 | 0.943 |
| Phi_xb_spr | 1.0 - 0.0 | +1.505 | 0.677 | +0.355 | +2.634 | **0.991** |
| Phi_xb_spr | 1.0 - 0.5 | +0.388 | 0.237 | -0.022 | +0.741 | 0.940 |
| Phi_xb_spr | 0.5 - 0.0 | +1.117 | 0.810 | -0.213 | +2.484 | 0.925 |

### Refit AR(1) (conservative robustness, B=1000)

| stat | lam_a - lam_b | point | sd | p05 | p95 | P(>0) |
|---|---|---:|---:|---:|---:|---:|
| E[xb] | 1.0 - 0.0 | +0.0076 | 0.0057 | -0.0063 | +0.0129 | **0.788** |
| E[xb] | 1.0 - 0.5 | +0.0037 | 0.0028 | -0.0031 | +0.0062 | 0.778 |
| E[xb] | 0.5 - 0.0 | +0.0039 | 0.0029 | -0.0031 | +0.0067 | 0.800 |
| Sharpe(xb) | 1.0 - 0.0 | +0.124 | 0.077 | -0.040 | +0.219 | **0.880** |
| Sharpe(xb) | 1.0 - 0.5 | +0.057 | 0.027 | -0.005 | +0.078 | 0.919 |
| Sharpe(xb) | 0.5 - 0.0 | +0.067 | 0.054 | -0.034 | +0.146 | 0.861 |
| Phi_xb_spr | 1.0 - 0.0 | +1.505 | 0.712 | +0.300 | +2.696 | **0.979** |
| Phi_xb_spr | 1.0 - 0.5 | +0.388 | 0.237 | -0.045 | +0.690 | 0.926 |
| Phi_xb_spr | 0.5 - 0.0 | +1.117 | 0.833 | -0.275 | +2.549 | 0.915 |

Refitting the annual AR(1) inside each draw injects extra
inflation-model uncertainty into the E[xb] comparative static:
`P(E[xb](1.0) > E[xb](0.0))` falls from 0.904 (conditional, headline)
to 0.788 (refit). The AR(1) refit noise is not part of the production
estimator, since production fits AR(1) on full Shiller monthly
inflation rather than the resampled annual panel. The positive
`Phi_xb_spr` result at `lambda=1` remains visible in both modes, but
the `lambda=0.5` interval includes zero.

## Stability fractions (headline, conditional B=1000)

| flag | lambda=0.0 | lambda=0.5 | lambda=1.0 |
|---|---:|---:|---:|
| P(state max\|eig\| < 1) | 1.000 | 1.000 | 1.000 |
| P(construction VAR max\|eig\| < 1) | 1.000 | 1.000 | 1.000 |
| P(Phi_xb_spr > 0) | 0/0 (zero by restriction) | 0.925 | 0.991 |
| P(final VAR failed) | 0.000 | 0.000 | 0.000 |
| P(E[xb](1.0) > E[xb](0.0)) | -- | -- | 0.904 |
| P(Sharpe[xb](1.0) > Sharpe[xb](0.0)) | -- | -- | 0.949 |

## Headline findings

1. **Positive spread loading is supported at lambda=1, not uniformly at
   lambda=0.5.** Under the headline run, `Phi_xb_spr` excludes zero at
   `lambda=1` (`[0.355, 2.634]`, `P(>0)=0.991`) but not at
   `lambda=0.5` (`[-0.213, 2.484]`, `P(>0)=0.925`).

2. **Magnitude of Phi_xb_spr is highly uncertain.** Point estimate is
   1.50 at lambda=1.0, with 90% interval `[0.355, 2.634]`. The
   thesis should emphasize the direction of the lambda=1 loading rather
   than a tightly estimated magnitude.

3. **Sharpe-ratio evidence is directional rather than decisive.**
   `P(Sharpe(1.0) > Sharpe(0.0))` is 0.949 in the headline run and
   0.880 under the refit robustness; the headline percentile interval
   for the difference narrowly includes zero.

4. **Level of E[xb] comparative static is moderately robust under the
   headline and fragile under the conservative robustness.**
   `P(E[xb](1.0) > E[xb](0.0))` is 0.904 in the headline
   (conditional) and 0.788 in the refit bootstrap. The point
   difference is +0.76 pp annually, but both 90% intervals include
   zero.

5. **`Phi_xb_y1` is no longer statistically distinguished from zero.**
   Its headline intervals are `[-0.385, 1.391]` at `lambda=0.5` and
   `[-0.167, 1.130]` at `lambda=1`.

6. **The near-minus-one point residual correlation is not tightly stable
   under the full construction bootstrap.** The point estimates remain
   close to -1, but the draw distributions widen materially once returns
   are reconstructed without artificial cross-block yield changes.

## What the bootstrap does NOT cover

- AR(1) inflation specification (e.g., trend-inflation models, time-varying
  persistence, monthly-vs-annual aggregation choice).
- EH decomposition validity (the construction VAR is assumed to identify
  expected future short rates; this is a model choice, not data).
- CLM duration approximation (linearization of bond returns around current
  yield).
- The `lambda` residual-loading interpretation itself: lambda mixes the
  EH-decomposed expected yield with a residual whose structural meaning
  is not pinned down by the data alone.
- Lifecycle policy-function uncertainty (consumption-savings rules,
  portfolio choices, welfare): these would require solving the full
  lifecycle model in every draw, which is computationally infeasible.
  Section 7 of the handoff describes a 3-scenario compromise if needed.

## Known finite-sample artifacts

- **Return construction at block boundaries.** Each sampled observation
  now carries the original predecessor yield and inflation inputs used
  to construct its annual `xr` and `xb` return. This removes artificial
  bond and stock returns at new block starts and retains the 1920 row
  through its available 1919 predecessor.
- **Persistence attenuation remains for dynamic regressions.** The
  concatenated bootstrap state sequence still contains block joins, as
  standard block bootstrap paths do. Persistent-state estimates can
  therefore have percentile intervals below the full-sample point
  estimate; for example, production `Phi_cape_cape = 0.876` while its
  headline interval is `[0.555, 0.850]`. This should be disclosed when
  interpreting state-persistence coefficients.
- **Earlier block-length sensitivity outputs are obsolete.** They used
  the pre-correction return construction and should not be cited as
  robustness evidence without rerunning them.
- **Lambda=0 mechanical zeros.** Under the `restricted_eh` estimator
  at lambda=0 the bond-row Phi entries (`Phi[xb, :]`) and the bond
  unconditional mean (`z_bar[xb]`) are imposed as exactly zero in
  every bootstrap draw. The bootstrap distribution for those four
  entries is a delta at zero. All other quantities at lambda=0 are
  freely estimated and have non-degenerate bootstrap distributions
  (including `E[xb]` as a sample mean, `sd[xb]`, `Sharpe[xb]`, and
  all `Omega[xb, ·]` entries). Paired comparisons across lambda
  involving the four restricted entries are mechanically
  `(theta(lam>0) - 0)`; this is a feature of the maintained EH model,
  not a bootstrap artifact.

## Files

- Headline draws (conditional): [data/bootstrap_conditional/var_bootstrap_draws.csv](../data/bootstrap_conditional/var_bootstrap_draws.csv)
- Headline summaries: [data/bootstrap_conditional/](../data/bootstrap_conditional/)
- Robustness draws (refit): [data/bootstrap/var_bootstrap_draws.csv](../data/bootstrap/var_bootstrap_draws.csv)
- Robustness summaries: [data/bootstrap/](../data/bootstrap/)
- Point estimates (identical across runs): `var_bootstrap_point.csv`

## Reproduction

```
# Headline (B=1000, conditional AR(1) -- closest to production estimator)
python -m lifecycle.bootstrap.run_bootstrap --B 1000 --ell-mean 8 --inflation-mode conditional --seed 0 --out data/bootstrap_conditional

# Conservative robustness (B=1000, refit AR(1) on resampled annual panel)
python -m lifecycle.bootstrap.run_bootstrap --B 1000 --ell-mean 8 --inflation-mode refit --seed 0 --out data/bootstrap

# Identity test
python -m pytest tests/test_bootstrap_identity.py -v
```

End-to-end runtime on a laptop (single-threaded): ~2 seconds for B=1000.
