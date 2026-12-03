"""Cross-bundle median-wealth-by-age comparison.

Tests whether the no-drawdown-in-retirement pattern is gamma-specific,
portfolio-specific, or universal across the saved thesis bundles.

Loads three bundles (full gamma=3, full gamma=10, system1 gamma=5 lambda=0),
simulates each on CPU JAX with 10K agents (chunked to avoid OOM on full
1728-state bundles), and computes cross-sectional median wealth by age.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

# Limit JAX/XLA host RAM use before importing.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.7")

import numpy as np

REPO = Path(r"c:/Users/carlh/Projekt/thesisscripts_JAX")
sys.path.insert(0, str(REPO))

from verify.analyze_lifecycle_bundle import _rebuild_model_and_pc
from lifecycle.policy_io import load_policy_bundle
from lifecycle.simulation import simulate_lifecycle


BUNDLES = {
    "system1_gamma3_lambda0":
        REPO / "saved_runs/thesis_bundles/lifecycle/system1/gamma3_lambda0p0",
    "system1_gamma5_lambda0":
        REPO / "saved_runs/thesis_bundles/lifecycle/system1/gamma5_lambda0p0",
    "system1_gamma10_lambda0":
        REPO / "saved_runs/thesis_bundles/lifecycle/system1/gamma10_lambda0p0",
}

# 10K total, chunked into 4×2500 for full bundles to dodge OOM
# (1728 states × 100 wealth × 20 z × 78 ages is large; CPU JAX won't fit
# 10K agents in a single jitted call).
N_SIM_TOTAL = 10_000
CHUNK_SIZE = {"full": 2_500, "system1": 10_000}  # system1 only has 12 states -> fits easily
REPORT_AGES = [22, 65, 67, 70, 75, 80, 90, 99]


def simulate_chunked(C, S, B, pc, model, spec, n_total: int, chunk: int,
                     base_seed: int = 42, label: str = ""):
    """Run simulate_lifecycle in chunks of size `chunk`. Concatenate x, alive."""
    if chunk >= n_total:
        sim = simulate_lifecycle(
            C, S, B, pc, model,
            n_simulations=n_total,
            initial_wealth=0.1,
            initial_z="stationary",
            initial_state="median",
            seed=base_seed,
            wealth_dynamics_spec=spec,
            verbose=False,
        )
        return np.asarray(sim["x"]), np.asarray(sim["alive"]), np.asarray(sim["ages"])

    xs = []
    alives = []
    ages_arr = None
    n_done = 0
    chunk_idx = 0
    while n_done < n_total:
        this_chunk = min(chunk, n_total - n_done)
        # Different seed per chunk so we're not just replicating one chunk.
        seed = base_seed + chunk_idx
        t0 = time.time()
        print(f"[{label}]   chunk {chunk_idx+1}: n={this_chunk}, seed={seed}",
              flush=True)
        sim = simulate_lifecycle(
            C, S, B, pc, model,
            n_simulations=this_chunk,
            initial_wealth=0.1,
            initial_z="stationary",
            initial_state="median",
            seed=seed,
            wealth_dynamics_spec=spec,
            verbose=False,
        )
        xs.append(np.asarray(sim["x"]))
        alives.append(np.asarray(sim["alive"]))
        if ages_arr is None:
            ages_arr = np.asarray(sim["ages"])
        print(f"[{label}]     chunk done in {time.time()-t0:.1f}s",
              flush=True)
        n_done += this_chunk
        chunk_idx += 1

    return np.concatenate(xs, axis=0), np.concatenate(alives, axis=0), ages_arr


def run_one(label: str, bundle_path: Path) -> dict:
    print(f"\n{'='*70}\n[{label}] bundle: {bundle_path}\n{'='*70}", flush=True)
    if not bundle_path.exists():
        raise SystemExit(f"missing bundle: {bundle_path}")

    metadata = json.load(open(bundle_path / "metadata.json"))
    spec = metadata.get("wealth_dynamics_spec", "ccv_log")

    t0 = time.time()
    print(f"[{label}] rebuilding model...", flush=True)
    model, pc, disc, sc, delta = _rebuild_model_and_pc(bundle_path, metadata)
    print(f"[{label}]   rebuilt in {time.time()-t0:.1f}s  "
          f"n_age={pc.n_age} n_z={pc.n_z} N_state={pc.N_state} n_w={pc.n_w}",
          flush=True)

    t0 = time.time()
    C, S, B, diag, _meta = load_policy_bundle(bundle_path)
    print(f"[{label}] policy loaded in {time.time()-t0:.1f}s  "
          f"C.shape={C.shape}", flush=True)

    # Pick chunk size based on state grid size — system1 has N_state=12, full=1728.
    is_full = pc.N_state > 100
    chunk = CHUNK_SIZE["full"] if is_full else CHUNK_SIZE["system1"]
    print(f"[{label}] simulating {N_SIM_TOTAL} agents (spec={spec}, chunk={chunk})...",
          flush=True)
    x, alive, ages = simulate_chunked(
        C, S, B, pc, model, spec, N_SIM_TOTAL, chunk, base_seed=42, label=label,
    )
    # x.shape = (n_sim, n_age)
    print(f"[{label}]   x.shape={x.shape}  ages={ages[0]}..{ages[-1]}",
          flush=True)

    n_sim, n_age = x.shape
    median_by_age = np.full(n_age, np.nan)
    p25 = np.full(n_age, np.nan)
    p75 = np.full(n_age, np.nan)
    n_alive = np.zeros(n_age, dtype=int)
    for t in range(n_age):
        mask = alive[:, t].astype(bool)
        n_alive[t] = int(mask.sum())
        if n_alive[t] > 0:
            wt = x[:, t][mask]
            median_by_age[t] = float(np.median(wt))
            p25[t] = float(np.percentile(wt, 25))
            p75[t] = float(np.percentile(wt, 75))

    peak_idx = int(np.nanargmax(median_by_age))
    peak_age = int(ages[peak_idx])
    peak_w = float(median_by_age[peak_idx])
    print(f"[{label}]   peak age={peak_age}  median={peak_w:.2f} AWI",
          flush=True)

    return {
        "label": label,
        "ages": ages,
        "median": median_by_age,
        "p25": p25,
        "p75": p75,
        "n_alive": n_alive,
        "peak_age": peak_age,
        "peak_w": peak_w,
    }


def main():
    results = {}
    for label, path in BUNDLES.items():
        try:
            results[label] = run_one(label, path)
        except Exception as e:
            print(f"[{label}] FAILED: {type(e).__name__}: {e}", flush=True)
            import traceback
            traceback.print_exc()
            results[label] = {"error": str(e)}

    # ---- Report table ----
    print("\n\n" + "="*78)
    print("MEDIAN WEALTH BY AGE (AWI units), n_simulations=" + str(N_SIM_TOTAL))
    print("="*78)
    hdr = "Bundle".ljust(28) + "  " + "  ".join(f"a={a:>3}" for a in REPORT_AGES) + "  | peak"
    print(hdr)
    print("-" * len(hdr))
    table_rows = []
    for label, r in results.items():
        if "error" in r:
            line = label.ljust(28) + "  ERROR: " + r["error"]
            print(line)
            table_rows.append({"label": label, "error": r["error"]})
            continue
        ages = r["ages"]
        med = r["median"]
        cells = []
        row_data = {"label": label, "peak_age": r["peak_age"],
                    "peak_w": r["peak_w"], "by_age": {}}
        for a in REPORT_AGES:
            idx = int(np.argmin(np.abs(ages - a)))
            if abs(int(ages[idx]) - a) > 0:
                cells.append("  -  ")
            else:
                v = med[idx]
                cells.append(f"{v:7.2f}")
                row_data["by_age"][a] = float(v)
        line = label.ljust(28) + "  " + "  ".join(c.rjust(7) for c in cells)
        line += f"  | a={r['peak_age']}, {r['peak_w']:.2f}"
        print(line)
        table_rows.append(row_data)

    # ---- Plot ----
    print("\n[plot] rendering comparison figure...", flush=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = {"full_gamma3_lambda0": "tab:blue",
              "full_gamma10_lambda0": "tab:red",
              "system1_gamma5_lambda0": "tab:green"}
    for label, r in results.items():
        if "error" in r:
            continue
        ax.plot(r["ages"], r["median"], color=colors.get(label, None),
                lw=2.2, label=f"{label} (peak a={r['peak_age']}, {r['peak_w']:.1f})")
        ax.fill_between(r["ages"], r["p25"], r["p75"],
                        color=colors.get(label, None), alpha=0.12)
    ax.axvline(67, ls="--", color="grey", lw=1, label="retire age (67)")
    ax.set_xlabel("Age")
    ax.set_ylabel("Wealth (AWI units)")
    ax.set_title(f"Cross-bundle median wealth by age (N={N_SIM_TOTAL} agents, p25-p75 shaded)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    out_fig = REPO / "docs/scans/figures/cross_bundle_wealth_comparison.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=130)
    print(f"[plot] wrote {out_fig}", flush=True)

    # JSON dump
    out_json = REPO / "docs/scans/figures/cross_bundle_wealth_comparison.json"
    with open(out_json, "w") as f:
        json.dump({"n_simulations": N_SIM_TOTAL, "rows": table_rows}, f, indent=2)
    print(f"[json] wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
