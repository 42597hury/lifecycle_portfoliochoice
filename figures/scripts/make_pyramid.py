"""
figures/scripts/make_pyramid.py — Figure 1 of the thesis: trio of stacked life-cycle panels
(wealth, income, portfolio) with tercile bands. Designed to fit in thesis
text (no full page).

Bundle: saved_runs/lifecycle_real_eh_lambda_0p0 (gamma=5, lambda=0)
Pipeline:
  1. Load metadata, rebuild model + Precompute.
  2. Load policy bundle (C, S, B).
  3. Forward-simulate 10K agents.
  4. Compute p33 / p50 / p67 across alive agents at each age.
  5. Stack three panels vertically (wealth, income, portfolio) with shared x-axis.

Run: python figures/scripts/make_pyramid.py
Output: figures/out/lab_lc_pyramid.pdf + .png
"""

import sys
import time
import pathlib

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

ROOT = pathlib.Path(__file__).resolve().parents[2]   # repository root
sys.path.insert(0, str(ROOT))

from figures.style import apply, COLORS, TEXTWIDTH_IN

apply()

BUNDLE = ROOT / "saved_runs" / "lifecycle_real_eh_lambda_0p0"   # γ=5, λ=0
N_SIM  = 10_000
SEED   = 42

# Cache the raw sim output so re-plotting (different stats, different bands)
# is seconds, not minutes. Keyed on the bundle directory name + N_SIM + seed.
SIM_CACHE = ROOT / "figures" / "out" / f"_pyramid_sim_{BUNDLE.name}_N{N_SIM}_s{SEED}.npz"


# ── load bundle + rebuild model+pc ────────────────────────────────────────────
def _load_sim_from_cache():
    """If a sim cache exists, return (sim_dict, ages, retire_age, start_age)."""
    if not SIM_CACHE.exists():
        return None
    print(f"Loading sim from cache: {SIM_CACHE.name}", flush=True)
    d = np.load(SIM_CACHE, allow_pickle=False)
    sim = {
        "alive":      d["alive"],
        "x":          d["x"],
        "income":     d["income"],
        "c":          d["c"],
        "alpha_s":    d["alpha_s"],
        "alpha_b":    d["alpha_b"],
        "alpha_bill": d["alpha_bill"],
    }
    return sim, d["ages"], int(d["retire_age"]), int(d["start_age"])


def _save_sim_cache(sim, ages, retire_age, start_age):
    SIM_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        SIM_CACHE,
        alive=sim["alive"], x=sim["x"], income=sim["income"], c=sim["c"],
        alpha_s=sim["alpha_s"], alpha_b=sim["alpha_b"], alpha_bill=sim["alpha_bill"],
        ages=ages, retire_age=retire_age, start_age=start_age,
    )
    print(f"Saved sim cache: {SIM_CACHE.name}", flush=True)


def load_and_simulate():
    from lifecycle.policy_io import load_policy_bundle
    from lifecycle.precompute import build_model, build_precompute
    from lifecycle.wealth_grid import disc_config_with_bundle_wealth_grid
    from lifecycle.simulation import simulate_lifecycle
    from verify._diag_helpers import build_bundle_var_config
    from lifecycle.model import DiscretizationConfig

    print(f"Loading bundle {BUNDLE.name} ...", flush=True)
    C, S, B, diag, meta = load_policy_bundle(BUNDLE)

    print("Rebuilding model + Precompute ...", flush=True)
    run_config = meta["run_config"]
    base_config = run_config["base_config"]
    disc_dict   = run_config["discretization_config"]

    # Rehydrate DiscretizationConfig from saved dict
    disc = DiscretizationConfig(
        n_wealth=int(disc_dict["n_wealth"]),
        wealth_min=float(disc_dict["wealth_min"]),
        wealth_max=float(disc_dict["wealth_max"]),
        n_savings=int(disc_dict["n_savings"]),
        state_grid_sizes=tuple(disc_dict["state_grid_sizes"]),
        state_grid_mode=disc_dict["state_grid_mode"],
        state_n_stds=tuple(disc_dict["state_n_stds"]),
        n_z=int(disc_dict["n_z"]),
        n_stds=float(disc_dict["n_stds"]),
        n_eps_nodes=int(disc_dict["n_eps_nodes"]),
        n_eta_nodes=int(disc_dict["n_eta_nodes"]),
        n_ret_nodes_1d=tuple(disc_dict["n_ret_nodes_1d"]),
        ret_lobatto_Z=disc_dict.get("ret_lobatto_Z"),
        n_state_quad_nodes=tuple(disc_dict["n_state_quad_nodes"]),
        state_lobatto_Z=disc_dict.get("state_lobatto_Z"),
    )
    disc = disc_config_with_bundle_wealth_grid(disc, BUNDLE, meta)

    var_config = build_bundle_var_config(meta, BUNDLE)
    model = build_model(base_config, var_config, verbose=False)
    pc = build_precompute(model, disc, verbose=False)

    print(f"Simulating {N_SIM:,} agents (this takes ~1-2 min for JIT + sim) ...", flush=True)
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
    print(f"  Sim wall: {time.time() - t0:.1f}s", flush=True)
    # Extract just the slim panels we need for plotting/caching.
    sim_slim = {k: sim[k] for k in
                ("alive", "x", "income", "c", "alpha_s", "alpha_b", "alpha_bill")}
    return sim_slim, model, pc


def quantiles_by_age(arr2d: np.ndarray, alive: np.ndarray):
    """For each age, return (p25, p50, p75) over alive agents."""
    n_age = arr2d.shape[1]
    out = np.full((3, n_age), np.nan)
    for t in range(n_age):
        m = alive[:, t]
        if m.sum() == 0:
            continue
        v = arr2d[m, t]
        v = v[np.isfinite(v)]
        if v.size == 0:
            continue
        out[:, t] = [np.percentile(v, 25), np.percentile(v, 50), np.percentile(v, 75)]
    return out


# Back-compat alias for any external readers / older comments.
terciles_by_age = quantiles_by_age


def main():
    # Try cache first; fall back to full sim pipeline.
    cached = _load_sim_from_cache()
    if cached is not None:
        sim, ages, retire_age, start_age = cached
    else:
        sim, model, pc = load_and_simulate()
        ages = np.asarray(pc.ages)
        retire_age = int(model.retire_age)
        start_age  = int(model.start_age)
        _save_sim_cache(sim, ages, retire_age, start_age)

    alive  = sim["alive"].astype(bool)
    x      = sim["x"]
    income = sim["income"]
    alpha_s = sim["alpha_s"]
    alpha_b = sim["alpha_b"]
    alpha_bill = sim["alpha_bill"]

    qx = terciles_by_age(x,      alive)
    qi = terciles_by_age(income, alive)
    qs = terciles_by_age(alpha_s, alive)
    qb = terciles_by_age(alpha_b, alive)
    qbill = terciles_by_age(alpha_bill, alive)

    # ── figure ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(
        3, 1, figsize=(TEXTWIDTH_IN, 5.6),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.0, 1.15], "hspace": 0.18},
    )
    ax_w, ax_i, ax_p = axes
    # Bordered (all 4 spines visible) -- often more appropriate for stacked panels.
    for ax in axes:
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)

    band_alpha = 0.18

    # ── Panel 1: wealth ──
    ax_w.fill_between(ages, qx[0], qx[2], color=COLORS["stocks"], alpha=band_alpha, lw=0)
    ax_w.plot(ages, qx[1], color=COLORS["stocks"], lw=1.5)
    ax_w.set_ylabel("Wealth\n(AWI)")
    ax_w.yaxis.grid(True); ax_w.xaxis.grid(False)
    ax_w.axvline(retire_age, color="#999999", lw=0.5, ls="--")

    # ── Panel 2: income (labor pre-retire, SS post-retire) + consumption ──
    # Extend labor segment to the retirement line by repeating the last
    # working-age value at x = retire_age; SS starts at the same x so the two
    # segments meet at the dashed line (no visual gap).
    pre  = ages < retire_age
    post = ages >= retire_age
    lab_x  = np.append(ages[pre], retire_age)
    lab_lo = np.append(qi[0][pre], qi[0][pre][-1])
    lab_md = np.append(qi[1][pre], qi[1][pre][-1])
    lab_hi = np.append(qi[2][pre], qi[2][pre][-1])
    ax_i.fill_between(lab_x, lab_lo, lab_hi,
                      color=COLORS["bonds"], alpha=band_alpha, lw=0)
    ax_i.plot(lab_x, lab_md, color=COLORS["bonds"], lw=1.5, label="Labour")
    ax_i.fill_between(ages[post], qi[0][post], qi[2][post],
                      color=COLORS["bills"], alpha=band_alpha, lw=0)
    ax_i.plot(ages[post], qi[1][post], color=COLORS["bills"], lw=1.5, label="Social Security")
    ax_i.set_ylabel("Income\n(AWI)")
    ax_i.yaxis.grid(True); ax_i.xaxis.grid(False)
    ax_i.axvline(retire_age, color="#999999", lw=0.5, ls="--")
    ax_i.legend(loc="best", frameon=False, fontsize=8, handlelength=1.2)

    # ── Panel 3: portfolio allocation (medians as lines; light tercile band) ──
    for q, color, label in [
        (qs,    COLORS["stocks"], "Stocks"),
        (qb,    COLORS["bonds"],  "Bonds"),
        (qbill, COLORS["bills"],  "Bills"),
    ]:
        ax_p.fill_between(ages, q[0], q[2], color=color, alpha=band_alpha, lw=0)
        ax_p.plot(ages, q[1], color=color, lw=1.5, label=label)
    ax_p.set_ylabel("Portfolio\nshare")
    ax_p.set_xlabel("Age")
    ax_p.set_ylim(-1.5, 1.5)
    ax_p.yaxis.grid(True); ax_p.xaxis.grid(False)
    ax_p.axhline(0, color="#999999", lw=0.5)
    ax_p.axvline(retire_age, color="#999999", lw=0.5, ls="--")
    # Skip the edge ticks at ylim boundaries -- they crash into the box border.
    ax_p.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax_p.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda y, _: rf"{int(round(y * 100))}\%")
    )
    ax_p.legend(loc="best", frameon=False, fontsize=8, handlelength=1.2, ncol=3)

    # Start at age 25 (drop early-life extreme leverage artifact); trim terminal.
    ax_p.set_xlim(25, int(ages.max()) - 1)

    out = ROOT / "figures" / "out"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "lab_lc_pyramid.pdf")
    fig.savefig(out / "lab_lc_pyramid.png")
    plt.close()
    print(f"\nSaved -> {out / 'lab_lc_pyramid.pdf'}")
    print(f"         {out / 'lab_lc_pyramid.png'}")


if __name__ == "__main__":
    main()
