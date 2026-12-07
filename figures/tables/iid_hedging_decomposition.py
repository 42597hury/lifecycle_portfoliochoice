"""
figures/tables/iid_hedging_decomposition.py
Three-panel LaTeX table: total demand decomposed into IID and hedging
components for each of three lambda values.

Layout:
  Panel A: lambda = 0
  Panel B: lambda = 0.5
  Panel C: lambda = 1

Within each panel (6 rows):
  IID demand:     stocks, bonds, bills
  Hedging demand: stocks, bonds, bills    (= total - IID by definition)

Columns:
  Age in 5-year steps from 30 to 90 (13 columns).

Policy evaluation point (matches figures/scripts/make_gamma_compare.py convention):
  z      : multilinear midpoint over indices (n_z // 2 - 1, n_z // 2)
  state  : multilinear midpoint over 2x2x2 corners (cape, spr, y_1)
           around (n // 2 - 1, n // 2) in each axis.
  wealth : grid index closest to the median simulated wealth at each age,
           read from the cached gamma=5 / lambda=0 forward simulation.
"""

import json
import pathlib
import gc

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]

FULL_BUNDLES = {
    0.0: ROOT / "saved_runs" / "lifecycle_real_eh_lambda_0p0",
    0.5: ROOT / "saved_runs" / "lifecycle_real_eh_lambda_0p5",
    1.0: ROOT / "saved_runs" / "lifecycle_real_eh_lambda_1p0",
}
IID_BUNDLES = {
    0.0: ROOT / "saved_runs" / "lifecycle_iid_real_eh_lambda_0p0",
    0.5: ROOT / "saved_runs" / "lifecycle_iid_real_eh_lambda_0p5",
    1.0: ROOT / "saved_runs" / "lifecycle_iid_real_eh_lambda_1p0",
}

SIM_CACHE = ROOT / "figures" / "out" / "_pyramid_sim_lifecycle_real_eh_lambda_0p0_N10000_s42.npz"
OUT_PATH  = ROOT / "figures" / "out" / "tab_iid_hedging.tex"

LAMBDAS = [0.0, 0.5, 1.0]
PANEL_LBL = {0.0: r"\lambda = 0", 0.5: r"\lambda = 0.5", 1.0: r"\lambda = 1"}
AGES_COL  = list(range(30, 91, 5))   # 30, 35, ..., 90  (13 columns)
START_AGE = 22                        # model start age


# ── policy lookup ────────────────────────────────────────────────────────────
def median_wealth_path():
    if not SIM_CACHE.exists():
        raise FileNotFoundError(f"Missing sim cache {SIM_CACHE.name}; run figures/scripts/make_pyramid.py first.")
    d = np.load(SIM_CACHE, allow_pickle=False)
    alive = d["alive"].astype(bool)
    x = d["x"]
    n_age = x.shape[1]
    med = np.zeros(n_age)
    for t in range(n_age):
        m = alive[:, t]
        if not m.any():
            continue
        v = x[m, t]
        v = v[np.isfinite(v)]
        if v.size:
            med[t] = float(np.median(v))
    return med


def policy_at_mean(bundle: pathlib.Path, median_wealth: np.ndarray, iid: bool):
    """Return (alpha_s, alpha_b, alpha_bill) arrays of length n_age, evaluated
    at the mean of (z, financial-state) and at the age-specific median wealth.

    For the IID bundle there is only one state point (N_state = 1), so we
    average only over the 2 z-corners; for the full bundle we average over
    the 2x8 = 16 (z, state) corners.
    """
    with open(bundle / "metadata.json") as f:
        meta = json.load(f)
    n_age, n_z, N_state, n_w = meta["shape"]
    z_corners = [n_z // 2 - 1, n_z // 2]

    if iid:
        state_corners = [0]
    else:
        state_grid_sizes = meta["run_config"]["discretization_config"]["state_grid_sizes"]
        n_cape, n_spr, n_y1 = state_grid_sizes
        stride_cape = n_spr * n_y1
        stride_spr  = n_y1
        state_corners = [
            i * stride_cape + j * stride_spr + k
            for i in [n_cape // 2 - 1, n_cape // 2]
            for j in [n_spr  // 2 - 1, n_spr  // 2]
            for k in [n_y1   // 2 - 1, n_y1   // 2]
        ]

    wealth_grid = np.load(bundle / "wealth_grid.npy")
    w_idx = np.array([
        int(np.argmin(np.abs(wealth_grid - w))) if np.isfinite(w) else 0
        for w in median_wealth
    ], dtype=np.int64)

    print(f"  loading {bundle.name} ...", flush=True)
    with np.load(bundle / "policy_arrays.npz", allow_pickle=False) as f:
        S = f["S_mat"]
        B = f["B_mat"]
        S_avg = np.zeros((n_age, n_w))
        B_avg = np.zeros((n_age, n_w))
        n_combos = len(z_corners) * len(state_corners)
        for zi in z_corners:
            for sc in state_corners:
                S_avg += S[:, zi, sc, :]
                B_avg += B[:, zi, sc, :]
        S_avg /= n_combos
        B_avg /= n_combos

    alpha_s    = S_avg[np.arange(n_age), w_idx]
    alpha_b    = B_avg[np.arange(n_age), w_idx]
    alpha_bill = 1.0 - alpha_s - alpha_b
    return alpha_s, alpha_b, alpha_bill


# ── number formatting ────────────────────────────────────────────────────────
def _fmt(x: float) -> str:
    """Two-decimal fraction, sign-aligned via \\phantom{-}."""
    rounded = round(float(x), 2)
    if rounded == 0:
        return r"$\phantom{-}0.00$"
    sign = "-" if rounded < 0 else r"\phantom{-}"
    return rf"${sign}{abs(rounded):.2f}$"


# ── table generation ─────────────────────────────────────────────────────────
ASSETS = [("Stocks", 0), ("Bonds", 1), ("Bills", 2)]


def write_panel(lam: float, iid_demand: tuple, hedge_demand: tuple,
                age_indices: np.ndarray) -> str:
    """One panel: 6 rows (IID stock/bond/bill, Hedge stock/bond/bill)."""
    out = []
    n_cols = 1 + len(AGES_COL)
    out.append(r"\midrule")
    out.append(rf"\multicolumn{{{n_cols}}}{{c}}{{\textbf{{Panel: ${PANEL_LBL[lam]}$}}}} \\")
    out.append(r"\midrule")

    out.append(rf"\multicolumn{{{n_cols}}}{{l}}{{\textit{{IID demand}}}} \\")
    for name, asset_idx in ASSETS:
        vals = [_fmt(iid_demand[asset_idx][a]) for a in age_indices]
        out.append(rf"\quad {name} & " + " & ".join(vals) + r" \\")

    out.append(r"\addlinespace[2pt]")
    out.append(rf"\multicolumn{{{n_cols}}}{{l}}{{\textit{{Hedging demand}}}} \\")
    for name, asset_idx in ASSETS:
        vals = [_fmt(hedge_demand[asset_idx][a]) for a in age_indices]
        out.append(rf"\quad {name} & " + " & ".join(vals) + r" \\")

    return "\n".join(out)


def build_table(data: dict, age_indices: np.ndarray) -> str:
    out = []
    out.append(r"\begin{table}[!t]")
    out.append(r"\centering")
    out.append(r"\footnotesize")
    out.append(r"\setlength{\tabcolsep}{4pt}")
    out.append(r"\renewcommand{\arraystretch}{0.95}")
    out.append(r"\caption{IID and hedging demand by age, by term-premium intensity $\lambda$}")
    out.append(r"\label{tab:iid_hedging}")
    col_spec = "l " + " ".join(["r"] * len(AGES_COL))
    out.append(rf"\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}} {col_spec}}}")
    out.append(r"\toprule")
    out.append(r"\specialrule{\heavyrulewidth}{1.5pt}{2pt}")
    out.append(r"Age & " + " & ".join(str(a) for a in AGES_COL) + r" \\")

    for lam in LAMBDAS:
        out.append(write_panel(lam, data[lam]["iid"], data[lam]["hedge"], age_indices))

    out.append(r"\bottomrule")
    out.append(r"\end{tabular*}")
    out.append(
        r"\par\vspace{4pt}\noindent\parbox{\textwidth}{\footnotesize "
        r"\textit{Notes:} Policy portfolio shares evaluated at the joint mean of "
        r"the persistent-income state $z$ and the financial state $(\mathrm{cape}, "
        r"\mathrm{spr}, y_1)$, and at the age-specific median simulated wealth "
        r"(from a 10{,}000-agent simulation of the $\gamma = 5$, $\lambda = 0$ bundle, "
        r"seed $= 42$). The IID demand is the policy from a lifecycle solve with "
        r"i.i.d.\ returns (no VAR predictability), evaluated at the same conditioning "
        r"point. Hedging demand is the residual: total demand minus IID demand. "
        r"By construction, the three asset rows within each block sum to one "
        r"(IID) and zero (hedging) at every age.}"
    )
    out.append(r"\end{table}")
    return "\n".join(out) + "\n"


def main():
    print("Loading median wealth path from sim cache ...", flush=True)
    med_w = median_wealth_path()

    age_indices = np.array([a - START_AGE for a in AGES_COL], dtype=np.int64)

    data = {}
    for lam in LAMBDAS:
        print(f"\nlambda = {lam}")
        a_s_full, a_b_full, a_bi_full = policy_at_mean(FULL_BUNDLES[lam], med_w, iid=False)
        a_s_iid,  a_b_iid,  a_bi_iid  = policy_at_mean(IID_BUNDLES[lam],  med_w, iid=True)
        data[lam] = {
            "iid":   (a_s_iid, a_b_iid, a_bi_iid),
            "hedge": (a_s_full - a_s_iid, a_b_full - a_b_iid, a_bi_full - a_bi_iid),
        }
        gc.collect()

    tex = build_table(data, age_indices)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(tex, encoding="utf-8")
    print(f"\nWrote {OUT_PATH}")

    # Sanity echo
    print("\nSpot check (lambda=0, age 40):")
    t40 = 40 - START_AGE
    s_iid, b_iid, bi_iid = data[0.0]["iid"]
    s_hd, b_hd, bi_hd    = data[0.0]["hedge"]
    print(f"  IID:    stocks={s_iid[t40]:+.3f}  bonds={b_iid[t40]:+.3f}  bills={bi_iid[t40]:+.3f}  (sum = {s_iid[t40]+b_iid[t40]+bi_iid[t40]:.3f})")
    print(f"  Hedge:  stocks={s_hd[t40]:+.3f}   bonds={b_hd[t40]:+.3f}   bills={bi_hd[t40]:+.3f}   (sum = {s_hd[t40]+b_hd[t40]+bi_hd[t40]:.3f})")


if __name__ == "__main__":
    main()
