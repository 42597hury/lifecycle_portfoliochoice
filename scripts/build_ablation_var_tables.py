"""Generate appendix LaTeX tables for the System 1 and System 2 ablation VARs.

Layout matches figures/out/tab_var_estimates.tex (the Full-system headline
table) but restricted to each system's variables.

Inputs:
    data/bootstrap_conditional_system1/var_coefficients_with_intervals.csv
    data/bootstrap_conditional_system1/var_bootstrap_point.csv
    data/bootstrap_conditional_system2/var_coefficients_with_intervals.csv
    data/bootstrap_conditional_system2/var_bootstrap_point.csv

Outputs:
    figures/out/tab_var_estimates_system1.tex
    figures/out/tab_var_estimates_system2.tex

Run:
    python scripts/build_ablation_var_tables.py
"""
from __future__ import annotations

import io
import contextlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from lifecycle.var import (
    build_real_system1_var_config,
    build_real_system2_var_config,
)

LAMBDAS = (0.0, 0.5, 1.0)


def fmt_point(x: float) -> str:
    """Format a coefficient point estimate, with sign-alignment phantom."""
    if not np.isfinite(x):
        return "--"
    if x < 0:
        return f"${x:.3f}$"
    return f"$\\phantom{{-}}{x:.3f}$"


def fmt_interval(p05: float, p95: float) -> str:
    if not (np.isfinite(p05) and np.isfinite(p95)):
        return ""
    return f"$[{p05:.3f},\\,{p95:.3f}]$"


def cell_with_sig(point: float, p05: float, p95: float) -> str:
    """Build (point + significance) string.

    Asterisk requires both that the 90% interval exclude zero AND that the
    sign of the interval agree with the sign of the point estimate. This
    avoids spurious significance marks when block-boundary attenuation
    produces a bootstrap distribution on the opposite side of zero from the
    OLS point estimate.
    """
    if not np.isfinite(point):
        return "--"
    p_str = fmt_point(point)
    same_sign_significant = (
        np.isfinite(p05) and np.isfinite(p95) and (
            (point > 0 and p05 > 0) or (point < 0 and p95 < 0)
        )
    )
    sig = "$^{\\ast}$" if same_sign_significant else "\\phantom{$^{\\ast}$}"
    return p_str + sig


def fmt_corr(x: float) -> str:
    if not np.isfinite(x):
        return ""
    if x < 0:
        return f"${x:.2f}$"
    return f"$\\phantom{{-}}{x:.2f}$"


FULL_COLUMNS = ["cape", "spr", "y_1", "xr", "xb"]
FULL_STATE = ["cape", "spr", "y_1"]
FULL_RETURN = ["xr", "xb"]


def build_table(
    system_label: str,
    system_key: str,
    columns: list[str],
    state_predictors: list[str],
    return_predictors: list[str],
    coef_csv: Path,
    point_csv: Path,
    builder,
    out_path: Path,
    table_label: str,
    caption: str,
) -> None:
    """Build a Full-layout table (5 predictor columns, 5 equation rows) with
    cells outside the active system marked '--'.

    `columns`, `state_predictors`, `return_predictors` specify the active
    system's variables (subset of FULL_COLUMNS). All cells whose equation
    or predictor is not in the active system display '--'.
    """
    coef = pd.read_csv(coef_csv)
    point = pd.read_csv(point_csv)

    var_to_short = {c: c.replace("_", "") for c in FULL_COLUMNS}
    predictors = FULL_COLUMNS  # always cape, spr, y_1, xr, xb for layout
    n_pred = len(predictors)
    in_system_eqn = set(columns)
    in_system_state = set(state_predictors)

    # Column spec: equation name + predictor columns + R^2
    col_align = "l" + "c" * n_pred + " c"
    n_cols = 1 + n_pred + 1

    lines: list[str] = []
    lines.append(r"\begin{table}[!t]")
    lines.append(r"\vspace*{-1.5cm}")
    lines.append(r"\centering")
    lines.append(r"\footnotesize")
    lines.append(r"\setlength{\tabcolsep}{6pt}")
    lines.append(r"\renewcommand{\arraystretch}{0.85}")
    lines.append(f"\\caption{{{caption}}}")
    lines.append(f"\\label{{{table_label}}}")
    lines.append(r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}} " + col_align + "}")
    lines.append(r"\toprule")
    lines.append(r"\specialrule{\heavyrulewidth}{1.5pt}{2pt}")
    lines.append(f" & \\multicolumn{{{n_pred}}}{{c}}{{Predictor variables}} & \\\\")
    lines.append(f"\\cmidrule(lr){{2-{1 + n_pred}}}")
    pred_header = " & ".join([f"{var_to_short[p]}$_{{\\mathrm{{t}}}}$" for p in predictors])
    lines.append(f" & {pred_header} & $R^2$ \\\\")
    lines.append(r"\midrule")

    for lam in LAMBDAS:
        lam_str = f"{lam:g}"
        lines.append(f"\\multicolumn{{{n_cols}}}{{c}}{{\\textbf{{Panel: $\\lambda = {lam_str}$}}}} \\\\")
        lines.append(r"\midrule")

        # Get equation R^2 from the full production sample, matching the
        # corrected bootstrap identity estimator with attached predecessors.
        lam_tag = ("%.2f" % lam).replace(".", "p")
        prod_csv = REPO / "data" / "real_eh_lambda_scaling" / f"var_dataset_lambda_{lam_tag}.csv"
        est = "restricted_eh" if lam == 0.0 else "restricted"
        with contextlib.redirect_stdout(io.StringIO()):
            cfg, _, _ = builder(csv_path=str(prod_csv), estimation=est)
        eq_r2 = cfg["equation_r2"]

        sub = coef[coef["lambda_val"] == lam]

        for i, eqn in enumerate(FULL_COLUMNS):
            eqn_short = var_to_short[eqn]
            eqn_label = f"{eqn_short}$_{{\\mathrm{{t+1}}}}$"

            eqn_in_system = (eqn in in_system_eqn)
            # For lambda=0 and xb equation, mark all cells as restricted
            xb_restricted = (lam == 0.0 and eqn == "xb")

            cells: list[str] = []
            intervals: list[str] = []
            for j, pred in enumerate(predictors):
                if not eqn_in_system:
                    cells.append("--")
                    intervals.append("")
                    continue
                if pred in FULL_RETURN:
                    # Restricted to zero by (R1) lagged-return-exclusion
                    cells.append("--")
                    intervals.append("")
                    continue
                if pred not in in_system_state:
                    cells.append("--")
                    intervals.append("")
                    continue
                if xb_restricted:
                    cells.append("--")
                    intervals.append("")
                    continue
                short_e = var_to_short[eqn]
                short_p = var_to_short[pred]
                key = f"Phi_{short_e}_{short_p}"
                row = sub[sub["coefficient"] == key]
                if len(row) == 0:
                    cells.append("--")
                    intervals.append("")
                    continue
                p = float(row["point_estimate"].iloc[0])
                p05 = float(row["p05"].iloc[0])
                p95 = float(row["p95"].iloc[0])
                cells.append(cell_with_sig(p, p05, p95))
                intervals.append(fmt_interval(p05, p95))

            if not eqn_in_system or xb_restricted:
                r2_str = "--"
            else:
                r2_val = eq_r2.get(eqn, float("nan"))
                r2_str = "--" if not np.isfinite(r2_val) else f"${r2_val:.3f}$"
            # Top line (point + sig)
            lines.append(
                f"{eqn_label} & " + " & ".join(cells) + f" & {r2_str} \\\\[-2pt]"
            )
            # Second line (intervals)
            lines.append(
                " & " + " & ".join(intervals) + " &  \\\\[3pt]"
            )

        # max|eig| diagnostic from production Phi[state, state]
        prod_phi = np.asarray(cfg["Phi"], dtype=float)
        state_idx = list(cfg["state_indices"])
        Phi_state = prod_phi[np.ix_(state_idx, state_idx)]
        if Phi_state.size > 0:
            max_eig = float(np.max(np.abs(np.linalg.eigvals(Phi_state))))
        else:
            max_eig = float("nan")
        lines.append(r"\addlinespace[2pt]")
        lines.append(
            f"\\multicolumn{{{n_cols}}}{{l}}{{$\\max\\,|\\mathrm{{eig}}(\\Phi)| = {max_eig:.3f}$}} \\\\"
        )

        # Residual correlations: build a 5x5 (cape, spr, y_1, xr, xb) lower-triangular
        # block. Cells where either variable is not in the active system get "--".
        omega = np.asarray(cfg["Omega"], dtype=float)
        sds = np.sqrt(np.diag(omega))
        # corr[i, j] in the active system (size = len(columns))
        with np.errstate(divide="ignore", invalid="ignore"):
            corr_sys = omega / np.outer(sds, sds)
        sys_idx = {c: i for i, c in enumerate(columns)}
        lines.append(f"\\cmidrule(lr){{1-{n_cols}}}")
        lines.append(f"\\multicolumn{{{n_cols}}}{{l}}{{Residual correlations}} \\\\")
        for i_full, vi in enumerate(FULL_COLUMNS):
            row_cells: list[str] = []
            for j_full, vj in enumerate(FULL_COLUMNS):
                if j_full > i_full:
                    row_cells.append("")
                    continue
                if vi not in sys_idx or vj not in sys_idx:
                    row_cells.append("--")
                    continue
                row_cells.append(fmt_corr(corr_sys[sys_idx[vi], sys_idx[vj]]))
            # Pad to n_pred + 1 columns after the row label
            pad = n_cols - 1 - len(row_cells)
            row = f"{var_to_short[vi]} & " + " & ".join(row_cells) + " &" * pad + " \\\\"
            lines.append(row)

        if lam != LAMBDAS[-1]:
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular*}")

    notes = (
        r"\textit{Notes:} Point estimates with 90\% bootstrap percentile interval "
        r"$[p_{05},\,p_{95}]$ in square brackets. Stationary block bootstrap "
        r"(Politis and Romano 1994) of the annual primitive panel, mean block length 8, "
        r"paired across $\lambda$. $B = 1000$ draws under the headline (conditional "
        r"AR(1)) specification. Estimation sample: 1920--2011 ($T = 92$). "
        r"$^{\ast}$ marks coefficients whose 90\% interval excludes zero on the same "
        r"side as the point estimate. $\max\,|\mathrm{eig}(\Phi)|$ is the largest "
        r"absolute eigenvalue of $\Phi$; stationarity requires $< 1$. Dashed entries (--) "
        r"are zero by restriction: lagged-return columns are excluded from every equation; "
        r"at $\lambda = 0$ the xb equation is restricted to zero by EH-coherence "
        r"($\mathbb{E}_t[\mathrm{xb}_{t+1}] = 0$ in population). "
        r"For state-block persistence coefficients, the bootstrap percentile interval may "
        r"lie below the point estimate due to the documented block-boundary attenuation of "
        r"stationary block bootstrap on persistent series (Politis and Romano 1994); "
        r"the interval is the sampling-uncertainty band around the production OLS point, "
        r"not a Gaussian-style confidence interval centred on the bootstrap mean."
    )
    lines.append(r"\par\vspace{4pt}\noindent\parbox{\textwidth}{\footnotesize " + notes + "}")
    lines.append(r"\end{table}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


def main():
    out_dir = REPO / "figures" / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    build_table(
        system_label="System 1",
        system_key="system1",
        columns=["y_1", "xr", "xb"],
        state_predictors=["y_1"],
        return_predictors=["xr", "xb"],
        coef_csv=REPO / "data" / "bootstrap_conditional_system1" / "var_coefficients_with_intervals.csv",
        point_csv=REPO / "data" / "bootstrap_conditional_system1" / "var_bootstrap_point.csv",
        builder=build_real_system1_var_config,
        out_path=out_dir / "tab_var_estimates_system1.tex",
        table_label="tab:var_estimates_system1",
        caption="VAR(1) Estimates for System 1 (state = $y_1$) by Term Premium Intensity ($\\lambda$)",
    )

    build_table(
        system_label="System 2",
        system_key="system2",
        columns=["spr", "y_1", "xr", "xb"],
        state_predictors=["spr", "y_1"],
        return_predictors=["xr", "xb"],
        coef_csv=REPO / "data" / "bootstrap_conditional_system2" / "var_coefficients_with_intervals.csv",
        point_csv=REPO / "data" / "bootstrap_conditional_system2" / "var_bootstrap_point.csv",
        builder=build_real_system2_var_config,
        out_path=out_dir / "tab_var_estimates_system2.tex",
        table_label="tab:var_estimates_system2",
        caption="VAR(1) Estimates for System 2 (state = $\\mathrm{spr}, y_1$) by Term Premium Intensity ($\\lambda$)",
    )


if __name__ == "__main__":
    main()
