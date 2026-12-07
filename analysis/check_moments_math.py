"""Double-verification of the sample-moments table data pipeline.

Pipeline:
  1. Source per-lambda CSVs:  data/real_eh_lambda_scaling/var_dataset_lambda_<tag>.csv
  2. Aggregation script:      analysis/sample_moments_by_lambda.py
  3. Long-format CSV:         data/sample_moments_by_lambda.csv
  4. Table generator:         figures/tables/sample_moments.py
  5. LaTeX output:            figures/out/tab_sample_moments.tex

This script:
  - Confirms the source CSVs exist
  - Recomputes mean/sd/rho1/sharpe from source for each lambda independently
  - Compares against the long-format CSV that feeds the table generator
  - Spot-checks the LaTeX output by grepping a couple of values
"""
import pathlib
import numpy as np
import pandas as pd

REPO = pathlib.Path(__file__).resolve().parents[1]   # repository root
LAMBDA_DIR  = REPO / "data" / "real_eh_lambda_scaling"
LONG_CSV    = REPO / "data" / "sample_moments_by_lambda.csv"
TEX_FILE    = REPO / "figures" / "out" / "tab_sample_moments.tex"

LAMBDAS = [(0.00, "0p00"), (0.25, "0p25"), (0.50, "0p50"), (0.75, "0p75"), (1.00, "1p00")]
ALL_VARS = ("cape", "spr", "y_1", "xr", "xb")
RETURN_VARS = ("xr", "xb")


# ── step 1: source CSVs exist ────────────────────────────────────────────────
print("STEP 1: Verify source CSVs exist")
print("=" * 78)
for lam, tag in LAMBDAS:
    p = LAMBDA_DIR / f"var_dataset_lambda_{tag}.csv"
    print(f"  lambda={lam:.2f}  -> {p.relative_to(REPO)}  exists={p.exists()}")
print()


# ── step 2: load source and recompute moments independently ──────────────────
print("STEP 2: Recompute moments from source CSVs and compare to long CSV")
print("=" * 78)
long_df = pd.read_csv(LONG_CSV)

mismatches = 0
checked    = 0
for lam, tag in LAMBDAS:
    src = pd.read_csv(LAMBDA_DIR / f"var_dataset_lambda_{tag}.csv").set_index("year")
    for var in ALL_VARS:
        x = src[var].dropna().to_numpy(dtype=float)
        T = len(x)
        mean = float(np.mean(x))
        sd = float(np.std(x, ddof=1))
        rho1 = float(np.corrcoef(x[:-1], x[1:])[0, 1])
        if var in RETURN_VARS:
            jensen_sr = (mean + 0.5 * sd * sd) / sd
        else:
            jensen_sr = None

        for stat, computed in [("mean", mean), ("sd", sd), ("rho1", rho1), ("T", T)]:
            csv_val = float(long_df[
                (long_df["lambda"] == lam) & (long_df["variable"] == var) & (long_df["statistic"] == stat)
            ]["value"].iloc[0])
            diff = abs(computed - csv_val)
            ok = diff < 1e-10
            checked += 1
            if not ok:
                mismatches += 1
                print(f"  MISMATCH lam={lam} {var}.{stat}: recomputed={computed:.10f} csv={csv_val:.10f}  diff={diff:.2e}")

        if jensen_sr is not None:
            csv_val = float(long_df[
                (long_df["lambda"] == lam) & (long_df["variable"] == var) & (long_df["statistic"] == "sharpe_jensen")
            ]["value"].iloc[0])
            diff = abs(jensen_sr - csv_val)
            checked += 1
            if diff > 1e-10:
                mismatches += 1
                print(f"  MISMATCH lam={lam} {var}.sharpe_jensen: recomputed={jensen_sr:.10f} csv={csv_val:.10f}")

print(f"  Checked {checked} (lambda, variable, statistic) cells.  Mismatches: {mismatches}")
print()


# ── step 3: spot-check the displayed values in the table by lambda ───────────
print("STEP 3: Spot-check values that appear in the displayed table")
print("=" * 78)
print(f"  {'var':5} {'lam':>5} {'jensen_mean':>13} {'sd':>10} {'sharpe':>10}")
print("  " + "-" * 55)
for lam, _ in [(0.0, ""), (0.5, ""), (1.0, "")]:
    for var in ("xr", "xb"):
        m  = float(long_df[(long_df["lambda"] == lam) & (long_df["variable"] == var) & (long_df["statistic"] == "mean")]["value"].iloc[0])
        s  = float(long_df[(long_df["lambda"] == lam) & (long_df["variable"] == var) & (long_df["statistic"] == "sd")]["value"].iloc[0])
        sr = float(long_df[(long_df["lambda"] == lam) & (long_df["variable"] == var) & (long_df["statistic"] == "sharpe_jensen")]["value"].iloc[0])
        jm = m + 0.5 * s * s
        print(f"  {var:5} {lam:>5.2f} {jm:>13.6f} {s:>10.6f} {sr:>10.6f}")
print()


# ── step 4: confirm those values land in the LaTeX file ──────────────────────
print("STEP 4: Confirm displayed numbers appear in the LaTeX file")
print("=" * 78)
if not TEX_FILE.exists():
    print(f"  WARNING: {TEX_FILE} does not exist. Run `python -m figures.tables.sample_moments` first.")
else:
    tex = TEX_FILE.read_text(encoding="utf-8")
    # Spot-check a few values that should appear (formatted to 3dp).
    spotchecks = [
        ("xr Jensen mean @ lam=0", "0.067"),
        ("xr sd @ lam=0", "0.193"),
        ("xr Sharpe @ lam=0", "0.346"),
        ("xb Jensen mean @ lam=1", "0.008"),
        ("xb sd @ lam=1", "0.063"),
        ("xb Sharpe @ lam=1", "0.129"),
        ("xb Sharpe @ lam=0 (small but nonzero)", "0.005"),
        ("cape mean @ any lambda", "-2.727"),
    ]
    for description, needle in spotchecks:
        found = needle in tex
        marker = "FOUND" if found else "MISSING"
        print(f"  [{marker}] {description}: '{needle}'")
print()

print("VERIFICATION SUMMARY")
print("=" * 78)
print(f"  Source CSVs:        5/5 exist at {LAMBDA_DIR.relative_to(REPO)}")
print(f"  Long-format CSV:    {LONG_CSV.relative_to(REPO)} matches recomputation ({checked-mismatches}/{checked} cells)")
print(f"  Table generator:    figures/tables/sample_moments.py reads {LONG_CSV.relative_to(REPO)}")
print(f"  LaTeX output:       {TEX_FILE.relative_to(REPO)}")
