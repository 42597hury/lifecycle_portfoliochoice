"""Compare AR(1) and constant-gain inflation adjustments.

Writes machine-readable comparison tables and a short markdown report under
docs/scans/.
"""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data"
for path in (REPO, DATA):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from build_var_dataset_ar1_10y import build as build_ar1
from build_var_dataset_cg_inflation_10y import (
    CG_DECAY,
    CG_WINDOW_MONTHS,
    build as build_cg,
)
from lifecycle.var import build_real_full_var_config, partition_var


OUT_DIR = REPO / "docs" / "scans"
ACTIVE_CSV = REPO / "data" / "var_dataset.csv"
CG_CSV = REPO / "data" / "var_dataset_cg_inflation_10y.csv"
COLUMNS = ["cape", "spr", "y_1", "xr", "xb"]


def sharpe_jensen(s: pd.Series) -> tuple[float, float, float]:
    x = s.dropna().astype(float)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    ej = mean + 0.5 * sd * sd
    return ej, sd, ej / sd if sd > 0.0 else float("nan")


def estimate(csv_path: Path, *, estimation: str = "restricted") -> tuple[dict, dict, pd.DataFrame]:
    with contextlib.redirect_stdout(io.StringIO()):
        cfg, _fit, data = build_real_full_var_config(
            csv_path=str(csv_path),
            estimation=estimation,
        )
    parts = partition_var(
        Phi_full=np.asarray(cfg["Phi"], dtype=float),
        Omega_full=np.asarray(cfg["Omega"], dtype=float),
        z_bar=np.asarray(cfg["z_bar"], dtype=float),
        state_idx=cfg["state_indices"],
        ret_idx=cfg["return_indices"],
        variable_names=cfg["variable_names"],
        verbose=False,
    )
    return cfg, parts, data


def moment_table() -> pd.DataFrame:
    ar1_out, ar1_diag, _ar1_info = build_ar1(return_diag=True)
    cg_out, cg_diag, _cg_info = build_cg(return_diag=True)

    rows = []
    for label, out, diag in [
        ("ar1", ar1_out, ar1_diag),
        ("constant_gain", cg_out, cg_diag),
    ]:
        y10 = diag["y_n_real"]
        for col, series, scale in [
            ("E_pi_1", diag["E_pi_1"], 100.0),
            ("E_pi_10", diag["E_pi_n"], 100.0),
            ("y_1", out["y_1"], 100.0),
            ("y_10_real", y10, 100.0),
            ("spr", out["spr"], 100.0),
            ("xr", out["xr"], 100.0),
            ("xb", out["xb"], 100.0),
        ]:
            ej, sd, sh = sharpe_jensen(series)
            rows.append({
                "method": label,
                "series": col,
                "mean": float(series.mean()) * scale,
                "sd": float(series.std(ddof=1)) * scale,
                "min": float(series.min()) * scale,
                "max": float(series.max()) * scale,
                "jensen_mean": ej * scale,
                "sharpe_jensen": sh,
            })

    table = pd.DataFrame(rows)
    wide = table.pivot(index="series", columns="method", values=["mean", "sd", "jensen_mean", "sharpe_jensen"])
    delta_rows = []
    for series in sorted(table["series"].unique()):
        a = table[(table["method"] == "ar1") & (table["series"] == series)].iloc[0]
        c = table[(table["method"] == "constant_gain") & (table["series"] == series)].iloc[0]
        delta_rows.append({
            "series": series,
            "mean_ar1": a["mean"],
            "mean_cg": c["mean"],
            "mean_delta_cg_minus_ar1": c["mean"] - a["mean"],
            "sd_ar1": a["sd"],
            "sd_cg": c["sd"],
            "sd_ratio_cg_over_ar1": c["sd"] / a["sd"] if abs(a["sd"]) > 0 else np.nan,
            "jensen_mean_ar1": a["jensen_mean"],
            "jensen_mean_cg": c["jensen_mean"],
            "jensen_delta_cg_minus_ar1": c["jensen_mean"] - a["jensen_mean"],
            "sharpe_ar1": a["sharpe_jensen"],
            "sharpe_cg": c["sharpe_jensen"],
            "sharpe_delta_cg_minus_ar1": c["sharpe_jensen"] - a["sharpe_jensen"],
        })
    return pd.DataFrame(delta_rows)


def var_key_table(estimation: str = "restricted") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cfg_ar1, parts_ar1, data_ar1 = estimate(ACTIVE_CSV, estimation=estimation)
    cfg_cg, parts_cg, data_cg = estimate(CG_CSV, estimation=estimation)
    labels = ["ar1", "constant_gain"]
    cfgs = [cfg_ar1, cfg_cg]
    parts_list = [parts_ar1, parts_cg]

    key_rows = []
    for label, cfg, parts in zip(labels, cfgs, parts_list):
        Phi = np.asarray(cfg["Phi"], dtype=float)
        Omega = np.asarray(cfg["Omega"], dtype=float)
        state_idx = np.asarray(cfg["state_indices"], dtype=int)
        Phi_ss = Phi[np.ix_(state_idx, state_idx)]
        eig = np.linalg.eigvals(Phi_ss)
        corr = np.asarray(cfg["residual_correlation"], dtype=float)
        max_offcorr = float(np.max(np.abs(corr - np.eye(corr.shape[0]))))
        key_rows.append({
            "method": label,
            "estimation": estimation,
            "max_abs_state_eig": float(np.max(np.abs(eig))),
            "cond_Omega": float(np.linalg.cond(Omega)),
            "min_eig_Omega": float(np.min(np.linalg.eigvalsh(0.5 * (Omega + Omega.T)))),
            "max_abs_resid_corr": max_offcorr,
            "r2_cape": cfg["equation_r2"]["cape"],
            "r2_spr": cfg["equation_r2"]["spr"],
            "r2_y_1": cfg["equation_r2"]["y_1"],
            "r2_xr": cfg["equation_r2"]["xr"],
            "r2_xb": cfg["equation_r2"]["xb"],
            "sigma_r_cond_xr": float(np.sqrt(parts["Sigma_r_cond"][0, 0])),
            "sigma_r_cond_xb": float(np.sqrt(parts["Sigma_r_cond"][1, 1])),
            "M_xb_cape": float(parts["M"][1, 0]),
            "M_xb_spr": float(parts["M"][1, 1]),
            "M_xb_y_1": float(parts["M"][1, 2]),
        })

    coeff_rows = []
    names = COLUMNS
    for label, cfg in zip(labels, cfgs):
        Phi = np.asarray(cfg["Phi"], dtype=float)
        const = np.asarray(cfg["const"], dtype=float)
        zbar = np.asarray(cfg["z_bar"], dtype=float)
        for i, eq in enumerate(names):
            coeff_rows.append({
                "method": label,
                "estimation": estimation,
                "equation": eq,
                "const": const[i],
                "z_bar": zbar[i],
                **{f"lag_{name}": Phi[i, j] for j, name in enumerate(names)},
            })

    key = pd.DataFrame(key_rows)
    coeff = pd.DataFrame(coeff_rows)

    diff_rows = []
    numeric_cols = [c for c in key.columns if c not in {"method", "estimation"}]
    ar1 = key[key["method"] == "ar1"].iloc[0]
    cg = key[key["method"] == "constant_gain"].iloc[0]
    for col in numeric_cols:
        diff_rows.append({
            "metric": col,
            "ar1": ar1[col],
            "constant_gain": cg[col],
            "delta_cg_minus_ar1": cg[col] - ar1[col],
            "ratio_cg_over_ar1": cg[col] / ar1[col] if abs(ar1[col]) > 1e-14 else np.nan,
        })
    key_diff = pd.DataFrame(diff_rows)
    return key, coeff, key_diff


def coefficient_diff_table(coeff: pd.DataFrame) -> pd.DataFrame:
    ar1 = coeff[coeff["method"] == "ar1"].set_index("equation")
    cg = coeff[coeff["method"] == "constant_gain"].set_index("equation")
    rows = []
    for eq in ar1.index:
        for col in [c for c in coeff.columns if c.startswith("lag_") or c in {"const", "z_bar"}]:
            a = float(ar1.loc[eq, col])
            c = float(cg.loc[eq, col])
            rows.append({
                "equation": eq,
                "coefficient": col,
                "ar1": a,
                "constant_gain": c,
                "delta_cg_minus_ar1": c - a,
                "abs_delta": abs(c - a),
            })
    return pd.DataFrame(rows).sort_values("abs_delta", ascending=False)


def flag_rows(moments: pd.DataFrame, key_diff: pd.DataFrame, coeff_diff: pd.DataFrame) -> list[str]:
    flags = []
    for row in moments.itertuples(index=False):
        if abs(row.mean_delta_cg_minus_ar1) >= 0.25 and row.series in {"E_pi_1", "E_pi_10", "y_1", "y_10_real", "spr", "xb"}:
            flags.append(
                f"{row.series}: mean shifts by {row.mean_delta_cg_minus_ar1:+.2f}pp"
            )
        if row.sd_ratio_cg_over_ar1 >= 1.25 or row.sd_ratio_cg_over_ar1 <= 0.80:
            flags.append(
                f"{row.series}: volatility ratio CG/AR1 = {row.sd_ratio_cg_over_ar1:.2f}"
            )
        if row.series == "xb" and abs(row.sharpe_delta_cg_minus_ar1) >= 0.05:
            flags.append(
                f"xb: Jensen Sharpe changes by {row.sharpe_delta_cg_minus_ar1:+.2f}"
            )

    for row in key_diff.itertuples(index=False):
        if row.metric in {"max_abs_state_eig", "r2_spr", "r2_y_1", "r2_xb", "M_xb_spr", "M_xb_y_1"} and abs(row.delta_cg_minus_ar1) >= 0.10:
            flags.append(
                f"{row.metric}: changes by {row.delta_cg_minus_ar1:+.3f}"
            )

    top = coeff_diff[coeff_diff["abs_delta"] >= 0.25].head(8)
    for row in top.itertuples(index=False):
        flags.append(
            f"VAR {row.equation}.{row.coefficient}: {row.ar1:+.3f} -> {row.constant_gain:+.3f}"
        )
    return flags


def write_report(
    moments: pd.DataFrame,
    key_restricted: pd.DataFrame,
    key_diff_restricted: pd.DataFrame,
    coeff_diff_restricted: pd.DataFrame,
    key_unrestricted: pd.DataFrame,
    key_diff_unrestricted: pd.DataFrame,
) -> Path:
    flags = flag_rows(moments, key_diff_restricted, coeff_diff_restricted)
    report = OUT_DIR / "CG_INFLATION_ADJUSTMENT_COMPARISON_2026-05-10.md"

    def fmt_table(df: pd.DataFrame, cols: list[str], n: int | None = None) -> str:
        d = df[cols].copy()
        if n is not None:
            d = d.head(n)
        rendered = d.copy()
        for col in rendered.columns:
            if pd.api.types.is_float_dtype(rendered[col]):
                rendered[col] = rendered[col].map(lambda x: "" if pd.isna(x) else f"{x:.4f}")
            else:
                rendered[col] = rendered[col].astype(str)
        header = "| " + " | ".join(rendered.columns) + " |"
        sep = "| " + " | ".join(["---"] * len(rendered.columns)) + " |"
        rows = [
            "| " + " | ".join(str(v) for v in row) + " |"
            for row in rendered.itertuples(index=False, name=None)
        ]
        return "\n".join([header, sep, *rows])

    lines = [
        "# Constant-Gain Inflation Adjustment Comparison",
        "",
        "Date: 2026-05-10",
        "",
        f"Constant-gain calibration: monthly year-over-year CPI, normalized DMA, `v={CG_DECAY}`, `N={CG_WINDOW_MONTHS}` months.",
        "January year `t` uses December `t-1`, matching the active timing convention.",
        "",
        "## Main Flags",
        "",
    ]
    if flags:
        lines.extend([f"- {flag}" for flag in flags])
    else:
        lines.append("- No changes crossed the heuristic flag thresholds.")

    lines.extend([
        "",
        "## Yield And Return Moments",
        "",
        fmt_table(
            moments,
            [
                "series", "mean_ar1", "mean_cg", "mean_delta_cg_minus_ar1",
                "sd_ar1", "sd_cg", "sd_ratio_cg_over_ar1",
                "jensen_mean_ar1", "jensen_mean_cg", "sharpe_ar1", "sharpe_cg",
            ],
        ),
        "",
        "## Restricted Portfolio VAR Key Metrics",
        "",
        fmt_table(
            key_restricted,
            [
                "method", "max_abs_state_eig", "r2_spr", "r2_y_1", "r2_xb",
                "sigma_r_cond_xb", "M_xb_spr", "M_xb_y_1",
            ],
        ),
        "",
        "Restricted key-metric deltas:",
        "",
        fmt_table(
            key_diff_restricted.sort_values("delta_cg_minus_ar1", key=lambda s: s.abs(), ascending=False),
            ["metric", "ar1", "constant_gain", "delta_cg_minus_ar1", "ratio_cg_over_ar1"],
            n=12,
        ),
        "",
        "Largest restricted VAR coefficient changes:",
        "",
        fmt_table(
            coeff_diff_restricted,
            ["equation", "coefficient", "ar1", "constant_gain", "delta_cg_minus_ar1"],
            n=15,
        ),
        "",
        "## Unrestricted All-Lag VAR Cross-Check",
        "",
        fmt_table(
            key_unrestricted,
            [
                "method", "max_abs_state_eig", "r2_spr", "r2_y_1", "r2_xb",
                "sigma_r_cond_xb", "M_xb_spr", "M_xb_y_1",
            ],
        ),
        "",
        "Unrestricted key-metric deltas:",
        "",
        fmt_table(
            key_diff_unrestricted.sort_values("delta_cg_minus_ar1", key=lambda s: s.abs(), ascending=False),
            ["metric", "ar1", "constant_gain", "delta_cg_minus_ar1", "ratio_cg_over_ar1"],
            n=12,
        ),
        "",
        "## Interpretation",
        "",
        "The constant-gain deflator materially changes the real-rate level and bond-return volatility. "
        "It uses one trend-inflation expectation for both horizons, so the real term spread is much closer "
        "to the nominal slope than under the active horizon-specific AR(1) deflator.",
        "",
        "The portfolio VAR remains stationary, but the bond-return equation and the Schur-complement "
        "`M[xb, state]` loadings move enough to matter economically. In lifecycle terms, this can change "
        "both the perceived hedging role of real bonds and the amount of bond leverage implied by the "
        "state-contingent return distribution.",
        "",
    ])
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    moments = moment_table()
    moments.to_csv(OUT_DIR / "cg_inflation_moment_comparison.csv", index=False)

    key_r, coeff_r, key_diff_r = var_key_table(estimation="restricted")
    key_r.to_csv(OUT_DIR / "cg_inflation_var_key_restricted.csv", index=False)
    coeff_r.to_csv(OUT_DIR / "cg_inflation_var_coefficients_restricted.csv", index=False)
    key_diff_r.to_csv(OUT_DIR / "cg_inflation_var_key_diff_restricted.csv", index=False)
    coeff_diff_r = coefficient_diff_table(coeff_r)
    coeff_diff_r.to_csv(OUT_DIR / "cg_inflation_var_coeff_diff_restricted.csv", index=False)

    key_u, coeff_u, key_diff_u = var_key_table(estimation="unrestricted")
    key_u.to_csv(OUT_DIR / "cg_inflation_var_key_unrestricted.csv", index=False)
    coeff_u.to_csv(OUT_DIR / "cg_inflation_var_coefficients_unrestricted.csv", index=False)
    key_diff_u.to_csv(OUT_DIR / "cg_inflation_var_key_diff_unrestricted.csv", index=False)

    report = write_report(moments, key_r, key_diff_r, coeff_diff_r, key_u, key_diff_u)

    print("=" * 78)
    print("CG INFLATION ADJUSTMENT COMPARISON")
    print("=" * 78)
    print(f"Wrote report: {report}")
    print()
    print("Top moment changes:")
    print(
        moments.assign(abs_mean_delta=moments["mean_delta_cg_minus_ar1"].abs())
        .sort_values("abs_mean_delta", ascending=False)
        .head(8)[["series", "mean_ar1", "mean_cg", "mean_delta_cg_minus_ar1", "sd_ratio_cg_over_ar1"]]
        .to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )
    print()
    print("Top VAR coefficient changes (restricted):")
    print(
        coeff_diff_r.head(10)[["equation", "coefficient", "ar1", "constant_gain", "delta_cg_minus_ar1"]]
        .to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )


if __name__ == "__main__":
    main()
