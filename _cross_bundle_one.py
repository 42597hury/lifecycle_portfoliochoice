"""Single-bundle median-wealth-by-age simulator.

Designed to be called once per bundle in its own Python process so the
6.5 GB JIT-baked policy doesn't accumulate across bundles.

Usage:
    python _cross_bundle_one.py <bundle_path> <out_json> [--n N]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Limit JAX/XLA host RAM use before importing.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.85")
# Suppress the captured-constants warning (we know it's 6.5 GB).
os.environ.setdefault("JAX_CAPTURED_CONSTANTS_WARN_BYTES", "-1")

import numpy as np

REPO = Path(r"c:/Users/carlh/Projekt/thesisscripts_JAX")
sys.path.insert(0, str(REPO))

from verify.analyze_lifecycle_bundle import _rebuild_model_and_pc
from lifecycle.policy_io import load_policy_bundle
from lifecycle.simulation import simulate_lifecycle


def run(bundle_path: Path, n_sim: int, seed: int = 42) -> dict:
    metadata = json.load(open(bundle_path / "metadata.json"))
    spec = metadata.get("wealth_dynamics_spec", "ccv_log")

    t0 = time.time()
    print(f"[one] rebuilding model from {bundle_path.name}...", flush=True)
    model, pc, disc, sc, delta = _rebuild_model_and_pc(bundle_path, metadata)
    print(f"[one]   rebuilt in {time.time()-t0:.1f}s  "
          f"n_age={pc.n_age} n_z={pc.n_z} N_state={pc.N_state} n_w={pc.n_w}",
          flush=True)

    t0 = time.time()
    C, S, B, diag, _meta = load_policy_bundle(bundle_path)
    print(f"[one] policy loaded in {time.time()-t0:.1f}s  C.shape={C.shape} "
          f"dtype={C.dtype}", flush=True)
    # Downcast to float32 to halve JIT-baked constant size (the simulator
    # accepts any float dtype; precision loss in median statistics is
    # negligible at AWI-unit scale).
    if C.dtype == np.float64:
        C = C.astype(np.float32)
        S = S.astype(np.float32)
        B = B.astype(np.float32)
        import gc; gc.collect()
        print(f"[one]   downcast to float32; C now ~{C.nbytes/1e9:.2f} GB",
              flush=True)

    t0 = time.time()
    print(f"[one] simulating {n_sim} agents (spec={spec})...", flush=True)
    sim = simulate_lifecycle(
        C, S, B, pc, model,
        n_simulations=n_sim,
        initial_wealth=0.1,
        initial_z="stationary",
        initial_state="median",
        seed=seed,
        wealth_dynamics_spec=spec,
        verbose=False,
    )
    print(f"[one]   sim done in {time.time()-t0:.1f}s", flush=True)

    x = np.asarray(sim["x"])
    alive = np.asarray(sim["alive"])
    ages = np.asarray(sim["ages"])
    print(f"[one]   x.shape={x.shape}  ages={ages[0]}..{ages[-1]}", flush=True)

    n_sim_actual, n_age = x.shape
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
    print(f"[one]   peak age={peak_age}  median={peak_w:.2f} AWI", flush=True)

    return {
        "bundle": str(bundle_path),
        "n_simulations": n_sim_actual,
        "ages": ages.tolist(),
        "median_by_age": median_by_age.tolist(),
        "p25_by_age": p25.tolist(),
        "p75_by_age": p75.tolist(),
        "n_alive_by_age": n_alive.tolist(),
        "peak_age": peak_age,
        "peak_median_wealth_AWI": peak_w,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle", help="Bundle directory path")
    ap.add_argument("out_json", help="Where to write the result JSON")
    ap.add_argument("--n", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    bundle_path = Path(args.bundle)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    result = run(bundle_path, args.n, args.seed)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[one] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
