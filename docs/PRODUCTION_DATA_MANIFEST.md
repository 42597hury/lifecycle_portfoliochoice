# Production Data Manifest — Current Run Cycle

> **Mission-critical: the single source of truth for the data used in the
> currently-launched production runs. Do not modify this document without
> regenerating the data and re-launching the affected runs.**

**Snapshot:** 2026-05-12 UTC
**Cycle:** "real_eh_lambda gamma+system sweep" (May 11–13, 2026)

---

## 1. Upstream raw inputs (Excel, immutable, on disk)

These are the **only** raw sources. Every downstream artifact traces to them.

| File | Size (bytes) | SHA-256 | mtime |
|---|---|---|---|
| `data/Thesisdata/chapt26 (2).xlsx` | 108,566 | `d255bb1230a9a94c450ee4738d914ec8c6c79ceae58f1cc89559c7f40fa7c9c0` | 2026-05-07 13:09:44 UTC |
| `data/Thesisdata/ie_data.xls` | 1,659,392 | `ded04739860a099379daa22fbb418adc0e5d5070724ba9fc1a796f1e80b9c039` | 2026-04-21 17:09:37 UTC |

**Content provenance:**
- `chapt26 (2).xlsx` — Shiller chap 26 dataset: annual `year, P, D, R, RLONG, CPI` (Shiller short rate, Shiller long bond, Shiller CPI)
- `ie_data.xls` — Shiller online monthly database: monthly `CPI, CAPE` (cyclically-adjusted P/E)

Hashes are pinned. If either file changes, this manifest is invalid.

---

## 2. Data pipeline (deterministic)

The pipeline from raw Excel to per-lambda VAR datasets is implemented in:

```
data/build_var_dataset_ar1_10y.py     # raw -> intermediate
data/build_var_dataset_real_eh_lambda.py   # intermediate -> per-lambda CSV
```

**Pipeline steps:**

1. `load_chap26()` + `load_shiller_monthly()` — read the two Excels
2. `build_full_table()` (in `build_var_dataset_ar1_10y.py`):
   - Fit AR(1) on Shiller December-over-December log CPI inflation (full-sample, static)
   - Compute `E_t[pi_1]` and `E_t[pi_10]` from the AR(1)
   - Real yields: `y_1 = y_1_nom - E_pi_1`,  `y_10_obs = y_10_nom - E_pi_10`
   - 2-variable mean-pinned VAR(1) on `(y_1, spr_obs)` extracts EH real long yield: `y_10_EH_t = (1/10) * sum_{j=0}^{9} E_t[y_1_{t+j}]`
   - Real long-yield residual (term-premium proxy): `TP^R = y_10_obs - y_10_EH`
3. `build_lambda_dataset(lam, ...)` (in `build_var_dataset_real_eh_lambda.py`):
   - `y_10(lam) = y_10_EH + lam * TP^R`
   - `spr(lam) = y_10(lam) - y_1`
   - `xb(lam) = r_bond(lam) - y_1_{t-1}` (CLM constant-maturity bond return, lagged real bill anchor)
   - `xr = log((P + D) / P.shift(1)) - pi_info - y_1_{t-1}` (real stock excess return, lambda-invariant)
   - Output columns: `year, cape, spr(lam), y_1, xr, xb(lam)`

**Sample window** (hard-coded in `build_var_dataset_ar1_10y.py`):
- `SAMPLE_START = 1920`, `SAMPLE_END = 2011`, `N_BOND = 10`
- All five per-λ CSVs have 92 rows (1920–2011 inclusive)

---

## 3. Built CSVs (per-lambda)

Built by `python data/build_var_dataset_real_eh_lambda.py`. **All five CSVs are
ON DISK and pinned. They have NOT been regenerated this cycle.**

Output dir: `data/real_eh_lambda_scaling/`

| Lambda | File | SHA-256 (first 16) | Rows | Sample window | cape mean | spr mean | y_1 mean | xr mean | xb mean |
|---|---|---|---|---|---|---|---|---|---|
| 0.00 | `var_dataset_lambda_0p00.csv` | `39f8841378e4eef2` | 92 | 1920–2011 | -2.7274 | 0.00000 | 0.02023 | 0.04826 | -0.001495 |
| 0.25 | `var_dataset_lambda_0p25.csv` | `e059de24e6e7b7f4` | 92 | 1920–2011 | -2.7274 | 0.00180 | 0.02023 | 0.04826 | 0.000504 |
| 0.50 | `var_dataset_lambda_0p50.csv` | `e203a7b9c5f570a9` | 92 | 1920–2011 | -2.7274 | 0.00359 | 0.02023 | 0.04826 | 0.002442 |
| 0.75 | `var_dataset_lambda_0p75.csv` | `71dd009d72015850` | 92 | 1920–2011 | -2.7274 | 0.00539 | 0.02023 | 0.04826 | 0.004321 |
| 1.00 | `var_dataset_lambda_1p00.csv` | `65f1a600684215bf` | 92 | 1920–2011 | -2.7274 | 0.00718 | 0.02023 | 0.04826 | 0.006143 |

**Internal consistency expected from these means:**
- `cape`, `y_1`, `xr` are **identical across all λ** (λ only enters via spr and xb construction) ✓
- `spr` mean scales linearly with λ (mean(TP^R) folds in proportional to λ) ✓
- `xb` mean scales linearly with λ; at λ=0 it is ≈ 0 (EH bonds have zero term premium by construction) ✓

These five CSVs are the canonical input to the lifecycle solver's VAR. They will be re-used unchanged across all systems and gammas in this run cycle.

---

## 4. Production runs in this cycle — all use these CSVs

Every run listed below is currently in-flight or has produced a bundle from the same per-λ CSV family. **There is no other dataset used.**

### 4.1 Full-system γ=5 sweep (H100 SXM5 fleet)

| Instance | IP | Lambda | CSV consumed | Bundle target |
|---|---|---|---|---|
| H100 #1 | 68.209.75.25 | 1.0 | `var_dataset_lambda_1p00.csv` | `lifecycle_real_eh_lambda_1p0/` |
| H100 #2 | 68.209.73.181 | 0.5 | `var_dataset_lambda_0p50.csv` | `lifecycle_real_eh_lambda_0p5/` |
| H100 #3 | 192.222.52.65 | 0.0 | `var_dataset_lambda_0p00.csv` | `lifecycle_real_eh_lambda_0p0/` |

State: (cape, spr, y_1), gamma=5, n_z=20, state_grid=(12,12,12).
VAR: 5 columns from CSV, `estimation="restricted_eh"` at λ=0, `"restricted_constrained"` at λ>0.

### 4.2 γ=3 and γ=10 single-cell runs (already complete)

| Bundle | Lambda | CSV consumed | Status |
|---|---|---|---|
| `lifecycle_real_eh_lambda_0p0_gamma3` | 0.0 | `var_dataset_lambda_0p00.csv` | ✅ in S3, 5.9 GB |
| `lifecycle_real_eh_lambda_0p0_gamma10` | 0.0 | `var_dataset_lambda_0p00.csv` | ✅ in S3, 5.9 GB |

### 4.3 H100 #1 / #2 queued runs (after γ=5 done)

| Instance | Lambda | CSV consumed | Bundle target |
|---|---|---|---|
| H100 #1 → γ=10 | 1.0 | `var_dataset_lambda_1p00.csv` | `lifecycle_real_eh_lambda_1p0_gamma10/` |
| H100 #2 → γ=3 | 1.0 | `var_dataset_lambda_1p00.csv` | `lifecycle_real_eh_lambda_1p0_gamma3/` |

### 4.4 Convergence sweep (GH200 #3 + H100 #3 recovery)

All steps use `var_dataset_lambda_0p00.csv`, γ=3, λ=0.0. Same data, different state grids:

| Step | Grid | n_z | Bundle | Hardware | Status |
|---|---|---|---|---|---|
| 1 | (7,7,7) | 16 | `convergence_..._g7_nz16/` | GH200 #3 | ✅ done |
| 2 | (8,8,8) | 17 | `convergence_..._g8_nz17/` | GH200 #3 | ✅ done |
| 3 | (9,9,9) | 18 | `convergence_..._g9_nz18/` | GH200 #3 | ✅ done |
| 4 | (10,10,10) | 19 | `convergence_..._g10_nz19/` | H100 #3 (recovery from GH200 OOM) | queued |
| 5 | (11,11,11) | 20 | `convergence_..._g11_nz20/` | GH200 #3 | in progress |

### 4.5 Ablation sweeps (GH200 #1, #2)

Both sweeps loop over γ ∈ {5, 3, 10} × λ ∈ {0.0, 0.5, 1.0} = 9 runs each. Same per-λ CSV family.

| Instance | System | State subset | CSV columns re-estimated |
|---|---|---|---|
| GH200 #1 (192.222.56.220) | System 1 | (y_1) | (y_1, xr, xb) — 3-col subset |
| GH200 #2 (192.222.51.7) | System 2 | (spr, y_1) | (spr, y_1, xr, xb) — 4-col subset |

Critical note: column subsets are by **name** (`df[columns].dropna()`, see `lifecycle/var.py:_load_var_dataset`). All ablations read from the same 5 per-λ CSVs and pick the subset they need. Result: the **underlying data is the same** for Full, System 1, and System 2 ablations; only the columns that enter the VAR estimation differ.

---

## 5. Column-by-column data consistency check

For every CSV the following invariants hold (verified at build time and at this manifest's snapshot):

| Column | Source | λ-dependent? | Reason |
|---|---|---|---|
| `year` | Excel `year` | No | Fixed sample 1920–2011 |
| `cape` | Shiller monthly January CAPE | No | Pure equity-yield predictor, λ doesn't touch |
| `spr` | `y_10(λ) - y_1` | **Yes** | y_10(λ) = y_10_EH + λ·TP^R |
| `y_1` | `y_1_nom - E_pi_1` | No | AR(1) inflation forecast; λ-invariant |
| `xr` | `log((P+D)/P.shift(1)) - pi_info - y_1_{t-1}` | No | Real stock excess return; λ-invariant |
| `xb` | `r_bond(λ) - y_1_{t-1}` | **Yes** | Bond return depends on y_10(λ) |

Confirmed empirically (§3 means table): `cape`, `y_1`, `xr` are byte-identical across the 5 CSVs; `spr` and `xb` scale linearly with λ.

---

## 6. Reproducibility recipe

If the upstream Excel files change, the entire CSV family must be rebuilt:

```bash
# From repo root
python data/build_var_dataset_real_eh_lambda.py
# Re-generates all five var_dataset_lambda_{0p00,0p25,0p50,0p75,1p00}.csv files
# in data/real_eh_lambda_scaling/.
```

After rebuilding:
1. Verify the SHA-256 hashes against this manifest (§3 table). If any hash changed, this manifest is **stale** and must be re-snapshotted.
2. All in-flight bundles produced from the previous CSVs are **invalidated** — they encode the old VAR.

**Hash verification:**
```bash
sha256sum data/real_eh_lambda_scaling/var_dataset_lambda_*.csv
sha256sum "data/Thesisdata/chapt26 (2).xlsx" data/Thesisdata/ie_data.xls
```

---

## 7. Runtime guards

The lifecycle solver records each bundle's data lineage in `metadata.json`:

- `var_csv_path` — exact CSV path consumed
- `term_premium_theta` — λ value
- `term_premium_dataset` — `"real_eh_lambda"` (string discriminator)
- `wealth_grid_hash` — sha256 of the wealth grid (sanity guard for resume)

These fields let a downstream analysis prove that a bundle and the manifest agree.

---

## 8. Failure modes that would invalidate this manifest

| Trigger | Consequence | Action |
|---|---|---|
| Excel files re-uploaded or edited | Hashes in §1 differ | Rebuild CSVs (§6), update §1 and §3, **discard ALL in-flight bundles** |
| CSV files regenerated (any cause) | Hashes in §3 differ | Update §3, **discard ALL in-flight bundles produced before regen** |
| `build_var_dataset_*.py` modified | Pipeline semantics changed | Rebuild CSVs, update everything below §1 |
| `lifecycle/var.py:_load_var_dataset` modified | Column selection changed | Verify which systems are affected; investigate before discarding |
| Different `term_premium_dataset` used (e.g., `ccv_nominal`) | Wrong CSV family | Bundle's metadata.json catches it — abort use |

---

## 9. Sign-off

The data lineage described here applies to **all production bundles produced
between 2026-05-11 12:00 UTC and 2026-05-13 12:00 UTC** (the current run cycle).
There is no alternate data source in use; every CSV consumed by a running
solver process trace through to the two Excel files in §1 via the deterministic
pipeline in §2.

This document is authoritative until any of the §8 triggers occur.
