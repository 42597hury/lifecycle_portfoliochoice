"""
figures/tables/sample_moments.py
CCV-style "Table 1: Sample Statistics" with numbered rows.

Rows: 12 numbered sample moments (Jensen-adjusted means, SDs, Sharpe ratios for
returns; raw means and SDs for state variables).
Columns: 5 term-premium-intensity values lambda in {0, 0.25, 0.5, 0.75, 1}.
"""

import pathlib
import pandas as pd

ROOT     = pathlib.Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "data" / "sample_moments_by_lambda.csv"
OUT_DIR  = ROOT / "figures" / "out"

LAMBDAS    = [0.0, 0.5, 1.0]
LAMBDA_LBL = {
    0.0:  r"$\lambda = 0$",
    0.5:  r"$\lambda = 0.5$",
    1.0:  r"$\lambda = 1$",
}


def _moment(df: pd.DataFrame, var: str, lam: float, stat: str) -> float:
    return float(
        df[(df["variable"] == var) & (df["lambda"] == lam) & (df["statistic"] == stat)]
          ["value"].iloc[0]
    )


def jensen_mean(df: pd.DataFrame, var: str, lam: float) -> float:
    """E[x] + sigma^2(x) / 2  — the Jensen-adjusted mean."""
    m = _moment(df, var, lam, "mean")
    s = _moment(df, var, lam, "sd")
    return m + 0.5 * s**2


def sharpe(df: pd.DataFrame, var: str, lam: float) -> float:
    return _moment(df, var, lam, "sharpe_jensen")


def sd(df: pd.DataFrame, var: str, lam: float) -> float:
    return _moment(df, var, lam, "sd")


def raw_mean(df: pd.DataFrame, var: str, lam: float) -> float:
    return _moment(df, var, lam, "mean")


# ── row spec: grouped by asset, each group is a list of (label, fn) tuples ──
GROUPS = [
    [  # xr
        (r"$E[\mathrm{xr}] + \sigma^2(\mathrm{xr})/2$", lambda df, l: jensen_mean(df, "xr", l)),
        (r"$\sigma(\mathrm{xr})$",                       lambda df, l: sd(df, "xr", l)),
        (r"$\mathrm{SR} = (1)/(2)$",                     lambda df, l: sharpe(df, "xr", l)),
    ],
    [  # xb
        (r"$E[\mathrm{xb}] + \sigma^2(\mathrm{xb})/2$", lambda df, l: jensen_mean(df, "xb", l)),
        (r"$\sigma(\mathrm{xb})$",                       lambda df, l: sd(df, "xb", l)),
        (r"$\mathrm{SR} = (4)/(5)$",                     lambda df, l: sharpe(df, "xb", l)),
    ],
    [  # y_1
        (r"$E[y_1]$",                                    lambda df, l: raw_mean(df, "y_1", l)),
        (r"$\sigma(y_1)$",                               lambda df, l: sd(df, "y_1", l)),
    ],
    [  # cape
        (r"$E[\mathrm{cape}]$",                          lambda df, l: raw_mean(df, "cape", l)),
        (r"$\sigma(\mathrm{cape})$",                     lambda df, l: sd(df, "cape", l)),
    ],
    [  # spr
        (r"$E[\mathrm{spr}]$",                           lambda df, l: raw_mean(df, "spr", l)),
        (r"$\sigma(\mathrm{spr})$",                      lambda df, l: sd(df, "spr", l)),
    ],
]


def _fmt(x: float) -> str:
    """3 decimal places, sign-aligned via \\phantom{-}."""
    rounded = round(float(x), 3)
    if rounded == 0:
        return r"$\phantom{-}0.000$"
    if rounded < 0:
        return rf"$-{abs(rounded):.3f}$"
    return rf"$\phantom{{-}}{rounded:.3f}$"


def build_table(df: pd.DataFrame, n_obs: int) -> str:
    notes = (
        rf"\textit{{Notes:}} N = {n_obs} annual observations (1920--2011). "
        r"All variables in log units. "
        r"$\mathrm{xr}$ is the excess log stock return; $\mathrm{xb}$ is the excess log "
        r"long-bond return (both net of the log short rate). $y_1$ is the log short yield, "
        r"$\mathrm{cape}$ is the log cyclically-adjusted price-earnings ratio, and "
        r"$\mathrm{spr}$ is the term spread. "
        r"Sharpe ratios are Jensen-adjusted: $\mathrm{SR} = (E[x] + \tfrac{1}{2}\hat{\sigma}_x^{2})/\hat{\sigma}_x$. "
        r"By construction, $\mathrm{xr}$ moments are invariant to $\lambda$ and "
        r"$E[\mathrm{spr}] = 0$ at $\lambda = 0$ (the EH-coherent restriction)."
    )

    out = []
    out.append(r"\begin{table}[!htbp]")
    out.append(r"\centering")
    out.append(r"\small")
    out.append(r"\setlength{\tabcolsep}{14pt}")
    out.append(r"\renewcommand{\arraystretch}{1.45}")
    out.append(r"\caption{Sample Statistics}")
    out.append(r"\label{tab:sample_moments}")
    # Save the table in a box so the notes can match its natural width.
    out.append(r"\newsavebox{\momentsbox}")
    out.append(r"\sbox{\momentsbox}{%")
    out.append(r"\begin{tabular}{l r r r}")
    out.append(r"\toprule")
    out.append(r"\specialrule{\heavyrulewidth}{1.5pt}{2pt}")
    out.append(
        r"Sample moment & "
        + " & ".join(LAMBDA_LBL[l] for l in LAMBDAS) + r" \\"
    )
    out.append(r"\midrule")

    row_num = 1
    for g, group in enumerate(GROUPS):
        for (label, fn) in group:
            vals = [_fmt(fn(df, l)) for l in LAMBDAS]
            out.append(rf"({row_num})\ {label} & " + " & ".join(vals) + r" \\")
            row_num += 1
        if g < len(GROUPS) - 1:
            out.append(r"\addlinespace[4pt]")

    out.append(r"\bottomrule")
    out.append(r"\end{tabular}%")
    out.append(r"}")
    out.append(r"\usebox{\momentsbox}")
    out.append(r"\par\vspace{4pt}")
    out.append(r"\parbox{\wd\momentsbox}{\footnotesize " + notes + r"}")
    out.append(r"\end{table}")

    return "\n".join(out) + "\n"


def main():
    df = pd.read_csv(CSV_PATH)
    n_obs = int(df[df["statistic"] == "T"]["value"].iloc[0])

    tex = build_table(df, n_obs)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "tab_sample_moments.tex"
    out_path.write_text(tex, encoding="utf-8")
    print(f"Wrote {out_path}")

    # Sanity echo
    print("\nKey moments by lambda:")
    for lam in LAMBDAS:
        print(
            f"  lambda={lam}:  "
            f"E[xb]+sigma^2/2={jensen_mean(df,'xb',lam):+.3f}  "
            f"sigma(xb)={sd(df,'xb',lam):.3f}  "
            f"SR(xb)={sharpe(df,'xb',lam):+.3f}"
        )


if __name__ == "__main__":
    main()
