"""
figures/tables/var_estimates.py
Generate the headline VAR(1) table for the full real-yield system, three lambdas.

Estimation routing:
  lambda = 0    -> restricted_eh   (R1: lagged returns excluded;
                                    R2: mean-pinned; R3: xb_{t+1}=0 by EH-coherence)
  lambda > 0    -> restricted      (R1 + R2)

Layout: same equation-per-row structure as before. The 5 predictor columns
correspond to cape, spr, y_1, xr, xb at time t. Lagged-return columns (xr, xb)
are blank in every equation by R1; the xb row at lambda=0 is blank throughout
by R3. Footnote explains the restrictions.
"""

import pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]

DATA_DIR   = ROOT / "data" / "real_eh_lambda_scaling"
BOOT_CSV   = ROOT / "data" / "bootstrap_conditional" / "var_coefficients_with_intervals.csv"
OUT_DIR    = ROOT / "figures" / "out"

# Headline VAR: full real-yield system, 5 vars.
COLUMNS     = ["cape", "spr", "y_1", "xr", "xb"]
STATE_IDX   = [0, 1, 2]              # cape, spr, y_1  (the 3 state predictors)
RETURN_IDX  = [3, 4]                 # xr, xb          (mechanically zero predictors by R1)
XB_IDX      = 4

LAMBDAS     = [0.0, 0.5, 1.0]
SUFFIX      = {0.0: "0p00", 0.5: "0p50", 1.0: "1p00"}
PANEL_LBL   = {0.0: r"\lambda = 0", 0.5: r"\lambda = 0.5", 1.0: r"\lambda = 1"}
VAR_TEX     = {"cape": "cape", "spr": "spr", "y_1": r"y\_1", "xr": "xr", "xb": "xb"}


# ── estimation ────────────────────────────────────────────────────────────────
def _load_bootstrap() -> pd.DataFrame:
    return pd.read_csv(BOOT_CSV)


def _var_code(name: str) -> str:
    """Map variable name to the coefficient-naming convention (y_1 -> y1)."""
    return "y1" if name == "y_1" else name


def _lookup(boot_df: pd.DataFrame, lam: float, coef_name: str) -> dict | None:
    row = boot_df[(boot_df["lambda_val"] == lam) & (boot_df["coefficient"] == coef_name)]
    if row.empty:
        return None
    return {
        "point": float(row["point_estimate"].iloc[0]),
        "p05":   float(row["p05"].iloc[0]),
        "p95":   float(row["p95"].iloc[0]),
    }


def _equation_r2(src: pd.DataFrame, Phi: np.ndarray, z_bar: np.ndarray) -> dict[str, float]:
    """Match the demeaned constrained-VAR R2 calculation used in lifecycle.var."""
    Z = src[COLUMNS].to_numpy(dtype=float) - z_bar
    Y = Z[1:, :]
    X = Z[:-1, STATE_IDX]
    fitted = X @ Phi[:, STATE_IDX].T
    out = {}
    for i, name in enumerate(COLUMNS):
        sse = float(np.sum((Y[:, i] - fitted[:, i]) ** 2))
        sst = float(np.sum(Y[:, i] ** 2))
        out[name] = 1.0 - sse / max(sst, 1e-14)
    return out


def estimate(lam: float, boot_df: pd.DataFrame) -> dict:
    """Build all table inputs from the bootstrap CSV (headline source of truth).

    Phi, Omega, and 90% percentile intervals are read directly from the CSV.
    The residual correlation matrix is derived from Omega. R^2 is computed
    from the point-estimate fit on the per-lambda primitive panel.
    max|lambda(Phi)| is computed from the CSV's Phi point estimates.
    """
    n = len(COLUMNS)
    n_state = len(STATE_IDX)

    # 1. Phi (point estimates) from CSV. R1 cells (lagged-return regressors)
    #    are NOT in the file -- they are mechanically zero by construction.
    Phi = np.zeros((n, n))
    for j, eq in enumerate(COLUMNS):
        for k in STATE_IDX:
            reg = COLUMNS[k]
            coef = f"Phi_{_var_code(eq)}_{_var_code(reg)}"
            r = _lookup(boot_df, lam, coef)
            if r is not None:
                Phi[j, k] = r["point"]

    z_bar = np.zeros(n)
    for i, name in enumerate(COLUMNS):
        r = _lookup(boot_df, lam, f"z_bar_{_var_code(name)}")
        if r is not None:
            z_bar[i] = r["point"]

    # 2. 90% percentile intervals for the 3 state-predictor coefficients.
    P05 = np.zeros((n, n_state))
    P95 = np.zeros((n, n_state))
    for j, eq in enumerate(COLUMNS):
        for k_idx, k in enumerate(STATE_IDX):
            reg = COLUMNS[k]
            coef = f"Phi_{_var_code(eq)}_{_var_code(reg)}"
            r = _lookup(boot_df, lam, coef)
            if r is not None:
                P05[j, k_idx] = r["p05"]
                P95[j, k_idx] = r["p95"]

    # 3. Omega (symmetric) from CSV. Schema stores entries with i <= j.
    Omega = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            coef = f"Omega_{_var_code(COLUMNS[i])}_{_var_code(COLUMNS[j])}"
            r = _lookup(boot_df, lam, coef)
            if r is not None:
                Omega[i, j] = r["point"]
                Omega[j, i] = r["point"]

    # 4. Residual correlation matrix from Omega.
    sd_arr = np.sqrt(np.diag(Omega))
    corr = np.zeros_like(Omega)
    for i in range(n):
        for j in range(n):
            denom = sd_arr[i] * sd_arr[j]
            corr[i, j] = Omega[i, j] / denom if denom > 0 else 0.0
    np.fill_diagonal(corr, 1.0)

    # 5. R^2 per equation from the same point-estimate inputs and sample.
    src = pd.read_csv(DATA_DIR / f"var_dataset_lambda_{SUFFIX[lam]}.csv")
    r2 = _equation_r2(src, Phi, z_bar)

    # 6. max |lambda(Phi)|.
    max_eig = float(np.max(np.abs(np.linalg.eigvals(Phi))))

    return {
        "Phi": Phi, "P05": P05, "P95": P95,
        "Omega": Omega, "corr": corr, "r2": r2,
        "max_eig": max_eig, "n_obs": int(len(src)),
    }


# ── formatting ────────────────────────────────────────────────────────────────
def _signed(x: float, dp: int = 3) -> str:
    """Math-mode formatted number with phantom-minus alignment."""
    sign = "-" if x < 0 else r"\phantom{-}"
    return rf"{sign}{abs(x):.{dp}f}"


def _coef(x: float, p05: float, p95: float) -> str:
    """Point estimate; significance star if 0 lies outside the 90% interval."""
    star = r"$^{\ast}$" if (p05 > 0 or p95 < 0) else r"\phantom{$^{\ast}$}"
    return rf"${_signed(x)}$" + star


def _interval(p05: float, p95: float) -> str:
    def num(x):
        return f"-{abs(x):.3f}" if x < 0 else f"{x:.3f}"
    return rf"$[{num(p05)},\,{num(p95)}]$"


def _corr(x: float) -> str:
    return rf"${_signed(x, dp=2)}$"


# ── one panel ────────────────────────────────────────────────────────────────
def write_panel(lam: float, res: dict) -> str:
    Phi = res["Phi"]
    P05 = res["P05"]
    P95 = res["P95"]
    r2 = res["r2"]
    corr = res["corr"]
    mxe = res["max_eig"]
    n = len(COLUMNS)
    lambda_is_zero = (lam == 0.0)

    out = []
    out.append(r"\midrule")
    out.append(
        rf"\multicolumn{{7}}{{c}}{{\textbf{{Panel: ${PANEL_LBL[lam]}$}}}} \\"
    )
    out.append(r"\midrule")

    # Equation-per-row layout. Each row is one equation y_i(t+1) = ...
    # Column k corresponds to predictor COLUMNS[k] at time t.
    # Below each estimated coefficient: 90% bootstrap percentile interval.
    for i, dep in enumerate(COLUMNS):
        xb_row_restricted = (i == XB_IDX and lambda_is_zero)

        coefs    = []
        intvs    = []
        for k in range(n):
            if xb_row_restricted:
                # R3: entire xb equation suppressed at lambda=0.
                coefs.append(r"--")
                intvs.append("")
            elif k in STATE_IDX:
                # Estimated state-predictor coefficient + 90% bootstrap CI.
                state_k = STATE_IDX.index(k)
                coefs.append(_coef(Phi[i, k], P05[i, state_k], P95[i, state_k]))
                intvs.append(_interval(P05[i, state_k], P95[i, state_k]))
            else:
                # R1: lagged returns excluded from every equation.
                coefs.append(r"--")
                intvs.append("")

        # R² cell
        if xb_row_restricted:
            r2_cell = r"--"
        else:
            r2_cell = rf"${r2[dep]:.3f}$"

        out.append(
            rf"{VAR_TEX[dep]}$_{{\mathrm{{t+1}}}}$ & "
            + " & ".join(coefs) + rf" & {r2_cell} \\[-2pt]"
        )
        gap = r" \\[3pt]" if i < n - 1 else r" \\"
        out.append(" & " + " & ".join(intvs) + " &" + gap)

    out.append(r"\addlinespace[2pt]")

    # max eigenvalue line
    out.append(
        rf"\multicolumn{{7}}{{l}}{{$\max\,|\mathrm{{eig}}(\Phi)| = {mxe:.3f}$}} \\"
    )

    out.append(r"\cmidrule(lr){1-7}")
    out.append(
        r"\multicolumn{7}{l}{Residual correlations} \\"
    )

    # 5-row lower triangle
    for i, row_var in enumerate(COLUMNS):
        cells = []
        for j in range(n):
            if j > i:
                cells.append("")
            elif j == i:
                cells.append(r"$\phantom{-}1.00$")
            else:
                cells.append(_corr(corr[i, j]))
        out.append(rf"{VAR_TEX[row_var]} & " + " & ".join(cells) + r" & \\")

    return "\n".join(out)


# ── full table ────────────────────────────────────────────────────────────────
def build_table(results: dict) -> str:
    out = []
    out.append(r"\begin{table}[!t]")
    out.append(r"\vspace*{-1.5cm}")
    out.append(r"\centering")
    out.append(r"\footnotesize")
    out.append(r"\setlength{\tabcolsep}{6pt}")
    out.append(r"\renewcommand{\arraystretch}{0.85}")
    out.append(r"\caption{VAR(1) Estimates by Term Premium Intensity ($\lambda$)}")
    out.append(r"\label{tab:var_estimates}")
    out.append(r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}} l c c c c c c}")
    # Classic regression-table double rule at top
    out.append(r"\toprule")
    out.append(r"\specialrule{\heavyrulewidth}{1.5pt}{2pt}")
    out.append(r" & \multicolumn{5}{c}{Predictor variables} & \\")
    out.append(r"\cmidrule(lr){2-6}")
    out.append(
        r" & cape$_{\mathrm{t}}$ & spr$_{\mathrm{t}}$ & y\_1$_{\mathrm{t}}$ "
        r"& xr$_{\mathrm{t}}$ & xb$_{\mathrm{t}}$ & $R^2$ \\"
    )

    for lam in LAMBDAS:
        out.append(write_panel(lam, results[lam]))

    out.append(r"\bottomrule")
    out.append(r"\end{tabular*}")
    out.append(
        r"\par\vspace{4pt}\noindent\parbox{\textwidth}{\footnotesize "
        r"\textit{Notes:} Point estimates with 90\% bootstrap percentile interval "
        r"$[p_{05},\,p_{95}]$ in square brackets. "
        r"Stationary block bootstrap (Politis and Romano 1994) of the annual primitive panel, "
        r"mean block length 8, paired across $\lambda$. $B = 1000$ draws under the headline "
        r"(conditional AR(1)) specification. "
        rf"Estimation sample: 1920--2011 ($T = {results[0.0]['n_obs']}$). "
        r"$^{\ast}$ marks coefficients whose 90\% interval excludes zero. "
        r"$\max\,|\mathrm{eig}(\Phi)|$ is the largest absolute eigenvalue of $\Phi$; "
        r"stationarity requires $< 1$. "
        r"Dashed entries (--) are zero by restriction: "
        r"lagged-return columns ($\mathrm{xr}_{\mathrm{t}}$, $\mathrm{xb}_{\mathrm{t}}$) are excluded "
        r"from every equation; at $\lambda = 0$ the xb equation is restricted to zero "
        r"by EH-coherence ($\mathbb{E}_t[\mathrm{xb}_{t+1}] = 0$ in population). "
        r"For persistent state coefficients, block-bootstrap percentile intervals may lie below "
        r"the full-sample estimate because block joins attenuate persistence in finite samples.}"
    )
    out.append(r"\end{table}")
    return "\n".join(out) + "\n"


def main():
    boot_df = _load_bootstrap()
    print(f"Loaded bootstrap CSV: {len(boot_df)} rows from {BOOT_CSV.name}")
    results = {}
    for lam in LAMBDAS:
        results[lam] = estimate(lam, boot_df)

    print("\nSummary (all values sourced from bootstrap CSV):")
    for lam in LAMBDAS:
        r = results[lam]
        print(
            f"  lambda={lam}  max|lambda(Phi)|={r['max_eig']:.3f}  "
            "R^2: " + ", ".join(f"{c}={r['r2'][c]:.3f}" for c in COLUMNS)
        )

    tex = build_table(results)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "tab_var_estimates.tex"
    out_path.write_text(tex, encoding="utf-8")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
