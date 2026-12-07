"""
figures/scripts/make_state_dep.py — Figure 4 of the thesis: tactical state-dependence of
portfolio allocation.

3x3 grid (rows = swept variable, columns = lambda):
  Row 0:  vary raw cape, hold spr=mu_spr,  y_1=mu_y1.
  Row 1:  vary raw spr,  hold cape=mu_cape, y_1=mu_y1.
  Row 2:  vary raw y_1,  hold cape=mu_cape, spr=mu_spr.
Columns: lambda in {0, 0.5, 1}. Each panel plots stocks/bonds/bills shares.

Policy is stored on a cholesky-orthogonalised state grid; to evaluate at a
raw (cape, spr, y_1) target we map back via u = L_inv @ (target - mu_s) and
trilinear-interpolate in u-space. This gives a true ceteris-paribus sweep in
the natural state variables — moving one variable leaves the other two
exactly at their unconditional means.

Caches per-lambda outputs to figures/out/_state_dep_cache_lam{X}_v3raw3x3.npz.

Run: python figures/scripts/make_state_dep.py
Output: figures/out/fig_state_dep.pdf + .png
"""

import gc
import sys
import time
import pathlib

import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

ROOT = pathlib.Path(__file__).resolve().parents[2]   # repository root
sys.path.insert(0, str(ROOT))

from figures.style import apply, COLORS, TEXTWIDTH_IN

apply()

BUNDLE_DIRS = {
    0.0: ROOT / "saved_runs" / "lifecycle_real_eh_lambda_0p0",
    0.5: ROOT / "saved_runs" / "lifecycle_real_eh_lambda_0p5",
    1.0: ROOT / "saved_runs" / "lifecycle_real_eh_lambda_1p0",
}

VAR_DATA_DIR = ROOT / "data" / "real_eh_lambda_scaling"
SUFFIX       = {0.0: "0p00", 0.5: "0p50", 1.0: "1p00"}
LAMBDAS      = [0.0, 0.5, 1.0]
# Raw-marginal Gaussian percentiles. Targets are constructed in the natural
# (cape, spr, y_1) coordinates: the swept variable is moved to its marginal
# p20..p80 while the other two are pinned at their unconditional means.
PERCENTILES      = [20, 35, 50, 65, 80]
P_LABELS         = ["p20", "p35", "p50", "p65", "p80"]
PERCENTILES_FRAC = np.array([0.20, 0.35, 0.50, 0.65, 0.80])
Z_PCTS           = norm.ppf(PERCENTILES_FRAC)
N_SIM            = 5000
SEED             = 42
CACHE_DIR        = ROOT / "figures" / "out"


def _bracket(axis_nodes: np.ndarray, u: float):
    """Locate u in monotone-increasing axis_nodes. Returns (i0, w) with
    interpolated value = (1-w) * f[i0] + w * f[i0+1]. Clamps at boundaries."""
    n = len(axis_nodes)
    if u <= axis_nodes[0]:
        return 0, 0.0
    if u >= axis_nodes[-1]:
        return n - 2, 1.0
    i0 = int(np.searchsorted(axis_nodes, u) - 1)
    return i0, float((u - axis_nodes[i0]) / (axis_nodes[i0 + 1] - axis_nodes[i0]))


def _trilinear(P3: np.ndarray, axes_xyz, u_target: np.ndarray) -> float:
    """Trilinear interpolation of P3 (shape: n0 x n1 x n2) at orthogonalised
    coordinate u_target (shape: 3) using per-axis nodes axes_xyz."""
    idxs_weights = [_bracket(axes_xyz[d], float(u_target[d])) for d in range(3)]
    val = 0.0
    for c0 in (0, 1):
        w0 = idxs_weights[0][1] if c0 else (1.0 - idxs_weights[0][1])
        for c1 in (0, 1):
            w1 = idxs_weights[1][1] if c1 else (1.0 - idxs_weights[1][1])
            for c2 in (0, 1):
                w2 = idxs_weights[2][1] if c2 else (1.0 - idxs_weights[2][1])
                val += (w0 * w1 * w2) * P3[
                    idxs_weights[0][0] + c0,
                    idxs_weights[1][0] + c1,
                    idxs_weights[2][0] + c2,
                ]
    return float(val)


def _rehydrate_disc(dd, bundle, meta):
    from lifecycle.wealth_grid import disc_config_with_bundle_wealth_grid
    from lifecycle.model import DiscretizationConfig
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
    return disc_config_with_bundle_wealth_grid(disc, bundle, meta)


def compute_or_load(lam: float) -> dict:
    """Heavy phase: load bundle, build pc, simulate, compute all 390 dot positions
    for BOTH panels of this lambda's column. Cache to disk.
    """
    cache = CACHE_DIR / f"_state_dep_cache_lam{SUFFIX[lam]}_v3raw3x3.npz"
    if cache.exists():
        print(f"  cache hit: {cache.name}")
        d = np.load(cache, allow_pickle=True)
        return {k: d[k] for k in d.files}

    from lifecycle.policy_io import load_policy_bundle
    from lifecycle.precompute import build_model, build_precompute
    from lifecycle.simulation import simulate_lifecycle
    from verify._diag_helpers import build_bundle_var_config

    bundle = BUNDLE_DIRS[lam]
    print(f"\n  lambda={lam}: loading bundle ...", flush=True)
    C, S, B, _, meta = load_policy_bundle(bundle)

    print(f"  lambda={lam}: rebuilding model+pc ...", flush=True)
    rc = meta["run_config"]
    disc = _rehydrate_disc(rc["discretization_config"], bundle, meta)
    var_config = build_bundle_var_config(meta, bundle)
    model = build_model(rc["base_config"], var_config, verbose=False)
    pc = build_precompute(model, disc, verbose=False)

    # State grid info — cholesky-ordered (1728, 3); i_cape varies slowest, i_y1 fastest.
    state_sizes = tuple(int(s) for s in pc.state_grid_sizes)
    n_cape, n_spr, n_y1 = state_sizes
    wealth_grid = np.asarray(pc.wealth_grid)
    n_age = pc.n_age
    n_z = pc.n_z
    z_med_idx = n_z // 2

    # Cholesky factor + per-axis nodes (orthogonalised z-coordinates).
    mu_s    = np.asarray(pc.state_grid_mu_s, dtype=float)        # (3,) raw means
    sigma_z = np.asarray(pc.state_grid_sigma_z, dtype=float)     # (3,) raw stds
    L_inv   = np.asarray(pc.state_bracket_L_inv, dtype=float)    # (3, 3)
    axes_xyz = [np.asarray(g, dtype=float) for g in pc.state_bracket_grids]

    # Marginal-Gaussian raw targets at p20..p80, one row per swept variable.
    cape_targets = mu_s[0] + sigma_z[0] * Z_PCTS    # (5,) raw cape values
    spr_targets  = mu_s[1] + sigma_z[1] * Z_PCTS    # (5,) raw spr  values
    y_targets    = mu_s[2] + sigma_z[2] * Z_PCTS    # (5,) raw y_1  values

    # Orthogonalised coordinates of each raw target. Only the swept axis has
    # a nonzero raw deviation; L_inv spreads it across all three z-axes.
    def _u_for_axis(targets: np.ndarray, axis: int) -> np.ndarray:
        out_u = np.zeros((len(targets), 3))
        for k, t in enumerate(targets):
            delta = np.zeros(3); delta[axis] = float(t - mu_s[axis])
            out_u[k] = L_inv @ delta
        return out_u
    sweep_specs = {
        "cape": {"axis": 0, "targets": cape_targets, "u": _u_for_axis(cape_targets, 0)},
        "spr":  {"axis": 1, "targets": spr_targets,  "u": _u_for_axis(spr_targets,  1)},
        "y":    {"axis": 2, "targets": y_targets,    "u": _u_for_axis(y_targets,    2)},
    }

    # X-axis tick POSITIONS are integers 0..4 (relabelled p20..p80 in plot);
    # the same positions are used for every row.
    x_vals = np.arange(len(PERCENTILES), dtype=float)

    # Sample percentiles preserved for caption reference.
    var_csv = VAR_DATA_DIR / f"var_dataset_lambda_{SUFFIX[lam]}.csv"
    df = pd.read_csv(var_csv)
    cape_pcts = np.percentile(df["cape"], PERCENTILES)
    spr_pcts  = np.percentile(df["spr"],  PERCENTILES)
    y_pcts    = np.percentile(df["y_1"],  PERCENTILES)

    # Simulate (for median wealth path and survival weights).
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

    alive = sim["alive"].astype(bool)
    x = sim["x"]
    ages = np.asarray(pc.ages)
    median_wealth = np.zeros(n_age)
    for t in range(n_age):
        m = alive[:, t]
        if m.sum() > 0:
            v = x[m, t]
            v = v[np.isfinite(v)]
            median_wealth[t] = float(np.median(v)) if v.size else np.nan
        else:
            median_wealth[t] = np.nan

    survival = alive.mean(axis=0).astype(float)  # fraction alive at each age

    # Wealth index per age (nearest grid point to median).
    w_idx_per_age = np.array([int(np.argmin(np.abs(wealth_grid - w))) if np.isfinite(w) else 0
                              for w in median_wealth], dtype=np.int64)

    # ── compute the 78 x 5 dot arrays for all 3 rows × 3 assets ───────────────
    # Reshape policies so the three orthogonalised state axes are addressable.
    n_w = wealth_grid.shape[0]
    S5 = np.asarray(S).reshape(n_age, n_z, n_cape, n_spr, n_y1, n_w)
    B5 = np.asarray(B).reshape(n_age, n_z, n_cape, n_spr, n_y1, n_w)

    sweep_results = {}  # key: "cape" / "spr" / "y" -> (S_dots, B_dots, Bill_dots)
    for sname, spec in sweep_specs.items():
        u_arr = spec["u"]                                       # (5, 3)
        Sd = np.zeros((n_age, len(PERCENTILES)))
        Bd = np.zeros((n_age, len(PERCENTILES)))
        for t in range(n_age):
            wi = w_idx_per_age[t]
            S_slice = S5[t, z_med_idx, :, :, :, wi]
            B_slice = B5[t, z_med_idx, :, :, :, wi]
            for q in range(len(PERCENTILES)):
                Sd[t, q] = _trilinear(S_slice, axes_xyz, u_arr[q])
                Bd[t, q] = _trilinear(B_slice, axes_xyz, u_arr[q])
        sweep_results[sname] = (Sd, Bd, 1.0 - Sd - Bd)

    # Survival-weighted summary lines.
    w_total = survival.sum()
    def _line(arr):
        return (survival[:, None] * arr).sum(axis=0) / w_total

    out = {
        "ages": ages.astype(np.int64),
        "x_vals": x_vals,
        "mu_s":     mu_s,
        "sigma_z":  sigma_z,
        # Empirical marginal percentiles (caption reference).
        "cape_pcts": cape_pcts,
        "spr_pcts":  spr_pcts,
        "y_pcts":    y_pcts,
        # Theoretical-Gaussian raw targets actually fed to the interpolation.
        "cape_targets": cape_targets,
        "spr_targets":  spr_targets,
        "y_targets":    y_targets,
        "survival":      survival,
        "median_wealth": median_wealth,
    }
    for sname, (Sd, Bd, Billd) in sweep_results.items():
        out[f"{sname}_S_dots"]    = Sd
        out[f"{sname}_B_dots"]    = Bd
        out[f"{sname}_Bill_dots"] = Billd
        out[f"{sname}_S_line"]    = _line(Sd)
        out[f"{sname}_B_line"]    = _line(Bd)
        out[f"{sname}_Bill_line"] = _line(Billd)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)
    print(f"  cached: {cache.name}")
    return out


def main():
    print("Step 1: compute (or load cached) per-lambda dot positions ...", flush=True)
    # Process one lambda at a time, force cleanup, then move on.
    # Each bundle is 6.5GB+ in memory; holding 3 at once OOMs on most machines.
    for lam in LAMBDAS:
        _ = compute_or_load(lam)
        del _
        gc.collect()
        try:
            import jax
            jax.clear_caches()
        except Exception:
            pass

    # Now load all caches (small .npz files; minimal memory).
    data = {lam: dict(np.load(CACHE_DIR / f"_state_dep_cache_lam{SUFFIX[lam]}_v3raw3x3.npz",
                              allow_pickle=True))
            for lam in LAMBDAS}

    # ── figure ────────────────────────────────────────────────────────────────
    print("\nStep 2: render 3x3 figure ...", flush=True)
    fig_h = TEXTWIDTH_IN * 0.92
    fig, axes = plt.subplots(
        3, 3, figsize=(TEXTWIDTH_IN, fig_h),
        sharey=True, sharex='row',
        gridspec_kw={"wspace": 0.08, "hspace": 0.42},
    )

    DOT_SIZE   = 5
    DOT_ALPHA  = 0.25
    LINE_LW    = 1.6
    # Asset colour scheme (matches the lifecycle figures).
    ASSETS = [
        ("S",    COLORS["stocks"], "Stocks"),
        ("B",    COLORS["bonds"],  "Bonds"),
        ("Bill", COLORS["bills"],  "Bills"),
    ]
    # Row spec: (key in cache, LaTeX-formatted name for xlabel).
    ROWS = [
        ("cape", r"cape"),
        ("spr",  r"spr"),
        ("y",    r"$y_{1}$"),
    ]

    # ── populate panels ───────────────────────────────────────────────────────
    for row, (sname, _) in enumerate(ROWS):
        for col, lam in enumerate(LAMBDAS):
            d = data[lam]
            ax = axes[row, col]
            xs = d["x_vals"]
            ages_arr = d["ages"]
            for short, color, _label in ASSETS:
                dots = d[f"{sname}_{short}_dots"]
                line = d[f"{sname}_{short}_line"]
                for q in range(len(PERCENTILES)):
                    ax.scatter(
                        np.full(len(ages_arr), xs[q]), dots[:, q],
                        color=color, s=DOT_SIZE, alpha=DOT_ALPHA, edgecolors="none",
                    )
                ax.plot(xs, line, color=color, lw=LINE_LW,
                        marker="o", markersize=3.5, zorder=10)
            ax.set_xticks(xs)
            ax.set_xticklabels(P_LABELS, fontsize=8)

    # ── shared y-axis cosmetics ───────────────────────────────────────────────
    for ax in axes.flat:
        ax.set_ylim(-3.0, 4.5)
        ax.yaxis.grid(True); ax.xaxis.grid(False)
        ax.axhline(0, color="#999999", lw=0.4)
        ax.yaxis.set_major_locator(mticker.MultipleLocator(1.0))
        ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda y, _: rf"{int(round(y*100))}\%")
        )

    # Column titles only on the top row.
    for col, lam in enumerate(LAMBDAS):
        axes[0, col].set_title(rf"$\lambda = {lam:g}$", fontsize=10)

    # X-axis label: one per row, on the middle column only.
    for row, (_sname, label_tex) in enumerate(ROWS):
        axes[row, 1].set_xlabel(rf"{label_tex} percentile", fontsize=9)

    # Y-axis label: single, on the middle-row left panel (vertically centred).
    axes[1, 0].set_ylabel(r"Portfolio share")

    # Legend (one, top-right panel) covering all 3 assets.
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color=color, lw=LINE_LW, marker="o", markersize=3.5, label=label)
        for _, color, label in ASSETS
    ]
    axes[0, -1].legend(handles=handles, loc="best",
                       frameon=False, fontsize=8, handlelength=1.4, ncol=3)

    out_dir = ROOT / "figures" / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig_state_dep.pdf")
    fig.savefig(out_dir / "fig_state_dep.png")
    plt.close()
    print(f"\nSaved -> {out_dir / 'fig_state_dep.pdf'}")
    print(f"         {out_dir / 'fig_state_dep.png'}")


if __name__ == "__main__":
    main()
