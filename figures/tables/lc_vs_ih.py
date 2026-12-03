"""
figures/tables/lc_vs_ih.py — Section 5.3 table: lifecycle allocation
relative to the infinite-horizon benchmark.

Three sub-tables (one per lambda in {0, 0.5, 1}). Each lists alpha_IH (the
IH portfolio share at the unconditional mean financial state) plus the
lifecycle deviation at ages 25, 45, 65, 80. Rows: stocks, bonds, bills.

Aggregation:
  - Mean financial state: 8-corner average over the 2^3 grid corners around
    the joint mean (same convention as 5.1.1 and 5.1.3). On the 12^3 Cholesky
    grid no single grid point sits at the joint mean.
  - IH: alpha_IH = 8-corner average of S/B at median wealth (verified
    wealth-invariant; std across wealth axis printed for sanity).
  - Lifecycle: for each alive agent at age t, look up the 8-corner-averaged
    policy at the agent's realised (z_idx, wealth), then average over agents.
    Financial state is held at the joint mean for both LC and IH.

Sims are cached to figures/out/_lc_vs_ih_sim_lambda_{X}_N{N}_s{seed}.npz.

Run: python figures/tables/lc_vs_ih.py
Output: figures/out/tab_lc_vs_ih.tex
"""

import gc
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# ── config ────────────────────────────────────────────────────────────────────
LAMBDAS  = [0.0, 0.5, 1.0]
SUFFIX   = {0.0: "0p0", 0.5: "0p5", 1.0: "1p0"}
REF_AGES = [25, 35, 45, 55, 65, 75, 85]
N_SIM    = 10000
SEED     = 42

LC_BUNDLE = {
    lam: ROOT / "saved_runs" / f"lifecycle_real_eh_lambda_{SUFFIX[lam]}"
    for lam in LAMBDAS
}
IH_BUNDLE = {
    lam: ROOT / "saved_runs" / "inf_horizon" / f"test_ih_g12_real_eh_lambda_{SUFFIX[lam]}"
    for lam in LAMBDAS
}
SIM_CACHE = {
    lam: ROOT / "figures" / "out" / f"_lc_vs_ih_sim_lambda_{SUFFIX[lam]}_N{N_SIM}_s{SEED}.npz"
    for lam in LAMBDAS
}
TEX_OUT = ROOT / "figures" / "out" / "tab_lc_vs_ih.tex"


# ── 8-corner index helper (cape × spr × y_1, all at central pair of nodes) ────
def _centre_corners_3d(sizes: tuple[int, int, int]) -> list[int]:
    """Flat C-order indices of the 2x2x2 centre corners of a 12x12x12 grid."""
    n_cape, n_spr, n_y1 = sizes
    stride_cape = n_spr * n_y1
    stride_spr  = n_y1
    return [
        i * stride_cape + j * stride_spr + k
        for i in [n_cape // 2 - 1, n_cape // 2]
        for j in [n_spr  // 2 - 1, n_spr  // 2]
        for k in [n_y1   // 2 - 1, n_y1   // 2]
    ]


# ── IH policy at mean state, with wealth-invariance check ─────────────────────
def ih_alpha_mean(bundle: pathlib.Path):
    """Returns (alpha_s_IH, alpha_b_IH, wealth_invariance_diag)."""
    with open(bundle / "metadata.json") as f:
        meta = json.load(f)
    sizes = tuple(meta["run_config"]["discretization_config"]["state_grid_sizes"])
    n_z, N_state, n_w = meta["shape"]
    assert n_z == 1, f"IH bundle should have n_z=1, got {n_z}"
    assert len(sizes) == 3 and sizes == (12, 12, 12), f"unexpected IH state sizes {sizes}"

    corners = _centre_corners_3d(sizes)
    with np.load(bundle / "policy_arrays.npz", allow_pickle=False) as f:
        S = f["S_mat"]  # shape (n_z=1, N_state, n_w)
        B = f["B_mat"]
        # Centre-corner average over state, keep wealth axis.
        S_avg = np.mean([S[0, sc, :] for sc in corners], axis=0)   # (n_w,)
        B_avg = np.mean([B[0, sc, :] for sc in corners], axis=0)   # (n_w,)

    # Sanity: IH policy should be wealth-invariant on a CRRA, no-labor-income
    # benchmark. Report std across wealth.
    s_std = float(np.std(S_avg))
    b_std = float(np.std(B_avg))
    s_range = float(S_avg.max() - S_avg.min())
    b_range = float(B_avg.max() - B_avg.min())

    mid_w = n_w // 2
    return float(S_avg[mid_w]), float(B_avg[mid_w]), {
        "S_std": s_std, "B_std": b_std,
        "S_range": s_range, "B_range": b_range,
        "S_mean": float(S_avg.mean()), "B_mean": float(B_avg.mean()),
    }


# ── lifecycle simulation (cached) ─────────────────────────────────────────────
def _simulate_lc(lam: float) -> dict:
    cache = SIM_CACHE[lam]
    if cache.exists():
        print(f"  cache hit: {cache.name}", flush=True)
        d = np.load(cache, allow_pickle=False)
        return {k: d[k] for k in d.files}

    from lifecycle.policy_io import load_policy_bundle
    from lifecycle.precompute import build_model, build_precompute
    from lifecycle.simulation import simulate_lifecycle
    from lifecycle.wealth_grid import disc_config_with_bundle_wealth_grid
    from lifecycle.model import DiscretizationConfig
    from verify._diag_helpers import build_bundle_var_config

    bundle = LC_BUNDLE[lam]
    print(f"\n  lambda={lam}: loading bundle ...", flush=True)
    C, S, B, _, meta = load_policy_bundle(bundle)

    rc = meta["run_config"]
    dd = rc["discretization_config"]
    disc = DiscretizationConfig(
        n_wealth=int(dd["n_wealth"]),
        wealth_min=float(dd["wealth_min"]),
        wealth_max=float(dd["wealth_max"]),
        n_savings=int(dd["n_savings"]),
        state_grid_sizes=tuple(dd["state_grid_sizes"]),
        state_grid_mode=dd["state_grid_mode"],
        state_n_stds=tuple(dd["state_n_stds"]),
        n_z=int(dd["n_z"]),
        n_stds=float(dd["n_stds"]),
        n_eps_nodes=int(dd["n_eps_nodes"]),
        n_eta_nodes=int(dd["n_eta_nodes"]),
        n_ret_nodes_1d=tuple(dd["n_ret_nodes_1d"]),
        ret_lobatto_Z=dd.get("ret_lobatto_Z"),
        n_state_quad_nodes=tuple(dd["n_state_quad_nodes"]),
        state_lobatto_Z=dd.get("state_lobatto_Z"),
    )
    disc = disc_config_with_bundle_wealth_grid(disc, bundle, meta)
    var_config = build_bundle_var_config(meta, bundle)
    model = build_model(rc["base_config"], var_config, verbose=False)
    pc = build_precompute(model, disc, verbose=False)

    print(f"  lambda={lam}: simulating {N_SIM:,} agents ...", flush=True)
    t0 = time.time()
    sim = simulate_lifecycle(
        C, S, B, pc, model,
        n_simulations=N_SIM,
        initial_wealth=0.1,
        initial_z="stationary",
        initial_state="median",
        seed=SEED,
        wealth_dynamics_spec="ccv_log",
        verbose=False,
    )
    print(f"    sim wall: {time.time()-t0:.1f}s", flush=True)

    out = {
        "alive": sim["alive"].astype(bool),
        "x":     sim["x"].astype(np.float64),
        "z_idx": sim["z_idx"].astype(np.int32),
        "ages":  np.asarray(pc.ages).astype(np.int64),
    }
    SIM_CACHE[lam].parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)
    print(f"  cached: {cache.name}", flush=True)
    return out


# ── lifecycle cross-section: mean over alive agents of policy(z_idx, mean_state, w) ──
def lc_alpha_at_ages(lam: float, ref_ages: list[int]):
    """Returns {age: (alpha_s_LC, alpha_b_LC)}.

    For each alive agent at age t, average policy over 8 mean-state corners
    (linear in S/B), then linearly interpolate in wealth at the agent's
    realised wealth. Mean over alive agents gives alpha_LC[t].
    """
    sim = _simulate_lc(lam)
    bundle = LC_BUNDLE[lam]
    with open(bundle / "metadata.json") as f:
        meta = json.load(f)
    n_age, n_z, N_state, n_w = meta["shape"]
    sizes = tuple(meta["run_config"]["discretization_config"]["state_grid_sizes"])
    corners = _centre_corners_3d(sizes)
    wealth_grid = np.load(bundle / "wealth_grid.npy")
    start_age = int(meta["run_config"]["base_config"]["start_age"])

    print(f"  loading LC policy from {bundle.name} ...", flush=True)
    with np.load(bundle / "policy_arrays.npz", allow_pickle=False) as f:
        S_avg = np.zeros((n_age, n_z, n_w))
        B_avg = np.zeros((n_age, n_z, n_w))
        for sc in corners:
            S_avg += f["S_mat"][:, :, sc, :]
            B_avg += f["B_mat"][:, :, sc, :]
        S_avg /= len(corners)
        B_avg /= len(corners)

    alive = sim["alive"]
    x_all = sim["x"]
    z_all = sim["z_idx"]

    out = {}
    for age in ref_ages:
        t = age - start_age
        if t < 0 or t >= n_age:
            raise ValueError(f"age {age} (t={t}) out of model range [0, {n_age})")
        mask = alive[:, t]
        if not mask.any():
            out[age] = (np.nan, np.nan)
            continue
        z_t = z_all[mask, t].astype(np.int64)   # (N_alive,)
        w_t = x_all[mask, t]                    # (N_alive,) float

        # Look up the policy in wealth for each (z, w) row, vectorised.
        # Per-agent (over wealth) profile:
        S_row = S_avg[t, z_t, :]   # (N_alive, n_w)
        B_row = B_avg[t, z_t, :]   # (N_alive, n_w)

        # Vectorised linear interpolation in wealth.
        idx = np.searchsorted(wealth_grid, w_t).clip(1, n_w - 1)
        i0 = idx - 1
        w0 = wealth_grid[i0]; w1 = wealth_grid[idx]
        frac = np.clip((w_t - w0) / (w1 - w0), 0.0, 1.0)
        rows = np.arange(len(z_t))
        s_per = (1.0 - frac) * S_row[rows, i0] + frac * S_row[rows, idx]
        b_per = (1.0 - frac) * B_row[rows, i0] + frac * B_row[rows, idx]

        out[age] = (float(s_per.mean()), float(b_per.mean()))
    return out


# ── LaTeX rendering ───────────────────────────────────────────────────────────
def _fmt_pct(x: float, signed: bool = False) -> str:
    """Format x (a 0..1 fraction) as a one-decimal percentage. If signed,
    show + for positives and - for negatives; otherwise pad positives with
    \\phantom{-} for column alignment."""
    val = x * 100.0
    if signed:
        sign = "+" if val >= 0 else "-"
        return rf"${sign}{abs(val):.1f}$"
    else:
        if val < 0:
            return rf"$-{abs(val):.1f}$"
        else:
            return rf"$\phantom{{-}}{val:.1f}$"


def _render_panel(lam: float, ih_s: float, ih_b: float,
                  lc: dict, diag: dict) -> str:
    """Render one panel (a panel header + 3 data rows)."""
    ih_bill = 1.0 - ih_s - ih_b
    n_cols = 2 + len(REF_AGES)
    rows = []
    rows.append(rf"\multicolumn{{{n_cols}}}{{c}}{{\textbf{{Panel: $\lambda = {lam:g}$}}}} \\")
    rows.append(r"\midrule")
    for asset, name, ih_val, lc_idx in [
        ("S", "Stocks", ih_s, 0),
        ("B", "Bonds",  ih_b, 1),
        ("Bill", "Bills", ih_bill, None),
    ]:
        cells = [name, _fmt_pct(ih_val)]
        for age in REF_AGES:
            lc_s, lc_b = lc[age]
            if asset == "S":
                delta = lc_s - ih_s
            elif asset == "B":
                delta = lc_b - ih_b
            else:
                lc_bill = 1.0 - lc_s - lc_b
                delta = lc_bill - ih_bill
            cells.append(_fmt_pct(delta, signed=True))
        rows.append("  " + " & ".join(cells) + r" \\")
    return "\n".join(rows)


def render_table(per_lambda: dict) -> str:
    panels = []
    for lam in LAMBDAS:
        d = per_lambda[lam]
        panels.append(_render_panel(lam, d["ih_s"], d["ih_b"], d["lc"], d["ih_diag"]))
    panels_tex = "\n\\midrule\n".join(panels)

    n_ages   = len(REF_AGES)
    n_cols   = 2 + n_ages                                  # Asset + alpha_IH + N age deltas
    colspec  = "l r" + " r" * n_ages
    age_hdr  = " & ".join([rf"$\Delta$ age {a}" for a in REF_AGES])
    cmid_lo  = 3
    cmid_hi  = 2 + n_ages

    return rf"""\begin{{table}}[!t]
\centering
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\renewcommand{{\arraystretch}}{{1.0}}
\caption{{Lifecycle allocation relative to the infinite-horizon benchmark by term-premium intensity $\lambda$}}
\label{{tab:lc_vs_ih}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}} {colspec}}}
\toprule
\specialrule{{\heavyrulewidth}}{{1.5pt}}{{2pt}}
& & \multicolumn{{{n_ages}}}{{c}}{{Lifecycle deviation $\Delta = \alpha_{{\mathrm{{LC}}}} - \alpha_{{\mathrm{{IH}}}}$ (percentage points)}} \\
\cmidrule(lr){{{cmid_lo}-{cmid_hi}}}
Asset & $\alpha_{{\mathrm{{IH}}}}$ (\%) & {age_hdr} \\
\midrule
{panels_tex}
\bottomrule
\end{{tabular*}}
\par\vspace{{4pt}}\noindent\parbox{{\textwidth}}{{\footnotesize \textit{{Notes:}} Lifecycle allocation relative to the infinite-horizon (IH) benchmark, all at $\gamma = 5$ and the unconditional mean financial state. $\alpha_{{\mathrm{{IH}}}}$ is the IH portfolio share evaluated at the mean state and the median wealth-grid point (wealth-invariant on a CRRA, no-labor-income benchmark; the std across wealth is reported in the run log). The lifecycle entries are averaged over the simulated cross-section of alive agents at each age, using their realised persistent-income state and wealth, with the financial state held at the joint unconditional mean (8-corner average across the 2x2x2 grid corners around the joint mean of cape, spr, $y_{{1}}$). Both IH and lifecycle simulations use a 10{{,}}000-agent panel with seed $= 42$.}}
\end{{table}}
"""


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    per_lambda = {}
    for lam in LAMBDAS:
        print(f"\n=== lambda = {lam} ===")
        ih_s, ih_b, ih_diag = ih_alpha_mean(IH_BUNDLE[lam])
        print(f"  IH alpha_s = {ih_s:+.4f}   alpha_b = {ih_b:+.4f}   alpha_bill = {1-ih_s-ih_b:+.4f}")
        print(f"  IH wealth-invariance check: S range = {ih_diag['S_range']:.2e}, "
              f"B range = {ih_diag['B_range']:.2e}  (std S = {ih_diag['S_std']:.2e}, "
              f"std B = {ih_diag['B_std']:.2e})")
        lc = lc_alpha_at_ages(lam, REF_AGES)
        for age in REF_AGES:
            ls, lb = lc[age]
            ds = ls - ih_s
            db = lb - ih_b
            print(f"  age {age}:  LC alpha_s = {ls:+.4f}  alpha_b = {lb:+.4f}   "
                  f"delta_s = {ds:+.4f}  delta_b = {db:+.4f}")
        per_lambda[lam] = {"ih_s": ih_s, "ih_b": ih_b, "ih_diag": ih_diag, "lc": lc}

        # Free memory before next iteration.
        gc.collect()
        try:
            import jax
            jax.clear_caches()
        except Exception:
            pass

    tex = render_table(per_lambda)
    TEX_OUT.parent.mkdir(parents=True, exist_ok=True)
    TEX_OUT.write_text(tex)
    print(f"\nSaved -> {TEX_OUT}")


if __name__ == "__main__":
    main()
