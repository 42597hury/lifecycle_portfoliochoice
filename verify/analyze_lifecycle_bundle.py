"""verify/analyze_lifecycle_bundle.py -- Preliminary analysis of a single lifecycle bundle.

Implements the handoff at docs/handoff/HANDOFF_ANALYZE_LIFECYCLE_BUNDLE.md
end-to-end:

  Task 4.1  Load & sanity-check
  Task 4.2  Diagnostics review (Newton fails, wall time, NaN/Inf)
  Task 4.3  Localise Newton-failure proxies in (z, state, wealth)
  Task 4.4  Lifecycle policy shape at the probe point
  Task 4.5  100K-agent forward simulation + fan charts
  Task 4.6  Policy sensitivity to cape (mean vs p75)
  Task 4.7  Policy sensitivity to wealth at age 35 and age 75
  Task 4.8  Euler-equation residual test via verify/ee_simpath.py (subprocess)
  Task 4.9  Edge-case spot checks (terminal age, retire boundary, lambda=0)

Outputs
-------
  docs/scans/BUNDLE_REVIEW_<bundle_name>_<YYYY-MM-DD>.md   (markdown report)
  docs/scans/figures/<bundle_name>/*.png                    (plots)
  saved_runs/<bundle_name>/analysis_summary.json            (machine-readable)

Modes
-----
  --preflight   File integrity + metadata rehydration only (no JIT, ~10s).
                Run this the moment a download finishes to confirm the
                bundle is loadable before the full ~2h analysis.
  --dry-run     Preflight + policy load + Tasks 4.1-4.4 + 4.7 + 4.9
                (no sim, no EE). ~3 min.
  default       Everything (~2h with sim and EE).
  --skip-sim    Skip the 100K simulation and the cape sensitivity check
                (the latter is policy-only so cheap; we skip it together
                with the sim only when --skip-sim is passed).
  --skip-ee     Don't call verify/ee_simpath.py (the canonical EE test).

Bundle integrity
----------------
If saved_runs/<bundle>/policy_arrays.npz is missing but a partial-S3-transfer
file like `policy_arrays.npz.<hash>` exists, the script offers to rename it.
Pass --auto-rename to skip the prompt.

Usage
-----
    python verify/analyze_lifecycle_bundle.py <bundle> [--preflight] [--dry-run] \\
        [--skip-sim] [--skip-ee] [--auto-rename] [--n-simulations 100000] \\
        [--out-dir docs/scans]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
import warnings
from datetime import date as _date
from pathlib import Path
from typing import Any

sys.path.insert(0, ".")

import numpy as np

# Matplotlib uses the Agg backend so headless runs (CI / remote) don't try to
# open a window.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =============================================================================
# Bundle file-integrity helpers
# =============================================================================

def _resolve_bundle_path(bundle_arg: str) -> Path:
    p = Path(bundle_arg)
    if p.is_dir():
        return p
    p2 = Path("saved_runs") / bundle_arg
    if p2.is_dir():
        return p2
    raise FileNotFoundError(f"Bundle not found. Tried: {p}, {p2}")


def _check_and_repair_policy_arrays(
    bundle: Path, auto_rename: bool = False
) -> tuple[bool, str]:
    """Ensure policy_arrays.npz exists at the canonical path.

    Some bundles arrive with a multipart-transfer suffix
    (`policy_arrays.npz.<hex>`) because `aws s3 sync` writes chunked uploads
    with a randomized temp name and only renames on success. If we see exactly
    one such candidate and the canonical name is absent, offer to rename it.
    """
    canonical = bundle / "policy_arrays.npz"
    if canonical.exists():
        return True, "ok: policy_arrays.npz present"
    candidates = sorted(
        p for p in bundle.glob("policy_arrays.npz.*")
        if not p.name.endswith(".tmp")
    )
    if not candidates:
        return False, "missing: no policy_arrays.npz or transfer artifact"
    if len(candidates) > 1:
        return False, (
            f"ambiguous: multiple candidates {[c.name for c in candidates]}; "
            "delete the stale ones and retry"
        )
    src = candidates[0]
    if not auto_rename:
        return False, (
            f"present-as-{src.name}: looks like an in-progress / unmoved S3 "
            f"transfer. Rerun with --auto-rename, or manually:\n"
            f"  mv {src} {canonical}"
        )
    src.replace(canonical)
    return True, f"renamed {src.name} -> policy_arrays.npz"


def _verify_wealth_grid_hash(
    bundle: Path, metadata: dict
) -> tuple[bool, str]:
    """Confirm the loaded wealth grid matches the hash recorded at solve time."""
    wg_path = bundle / metadata.get("wealth_grid_file", "wealth_grid.npy")
    if not wg_path.exists():
        return False, f"missing: {wg_path.name}"
    wg = np.load(wg_path, allow_pickle=False).astype(np.float64, copy=False)
    have = hashlib.sha256(
        np.ascontiguousarray(wg, dtype=np.float64).tobytes()
    ).hexdigest()
    expect = metadata.get("wealth_grid_hash")
    if expect and have != expect:
        return False, f"mismatch: have={have[:12]}... expect={expect[:12]}..."
    return True, "ok"


# =============================================================================
# Metadata rehydration
# =============================================================================

def _list_to_tuple_recursive(v: Any) -> Any:
    if isinstance(v, list):
        return tuple(_list_to_tuple_recursive(x) for x in v)
    return v


_TUPLE_DISC_FIELDS = {
    "state_grid_sizes",
    "n_state_quad_nodes",
    "n_ret_nodes_1d",
    "state_n_stds",
    "ret_lobatto_Z",
    "state_lobatto_Z",
}


def _rehydrate_disc_config(d: dict):
    from lifecycle.model import DiscretizationConfig
    valid = set(DiscretizationConfig._fields)
    kwargs = {
        k: (_list_to_tuple_recursive(v) if k in _TUPLE_DISC_FIELDS else v)
        for k, v in d.items() if k in valid
    }
    return DiscretizationConfig(**kwargs)


def _rehydrate_solver_config(d: dict | None):
    from lifecycle.model import SolverConfig
    if d is None:
        return SolverConfig()
    valid = set(SolverConfig._fields)
    return SolverConfig(**{k: v for k, v in d.items() if k in valid})


def _load_metadata(bundle: Path) -> dict:
    with (bundle / "metadata.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_diagnostics_pickle(bundle: Path) -> dict | None:
    p = bundle / "diagnostics.pkl"
    if not p.exists():
        return None
    try:
        with p.open("rb") as f:
            return pickle.load(f)
    except Exception as exc:
        warnings.warn(f"diagnostics.pkl unreadable: {exc}")
        return None


def _diag_array(diag: dict | None, meta_diag: dict | None, key: str):
    """Return the named diagnostic as a numpy array, preferring the lossless
    pickle. Fall back to the JSON metadata summary which inlines arrays only
    when size <= 256.
    """
    if diag is not None and key in diag:
        return np.asarray(diag[key])
    if meta_diag is None:
        return None
    val = meta_diag.get(key)
    if isinstance(val, dict) and "values" in val:
        return np.asarray(val["values"])
    return np.asarray(val) if val is not None else None


def _diag_scalar(diag: dict | None, meta_diag: dict | None, key: str, default=None):
    if diag is not None and key in diag:
        return diag[key]
    if meta_diag is not None and key in meta_diag:
        return meta_diag[key]
    return default


# =============================================================================
# Model rebuild
# =============================================================================

def _rebuild_model_and_pc(bundle: Path, metadata: dict):
    """Rebuild (model, pc, disc_solver, solver_config) from saved metadata."""
    from lifecycle.precompute import build_model, build_precompute
    from lifecycle.wealth_grid import disc_config_with_bundle_wealth_grid
    from lifecycle.model import DELTA_BEQUEST
    from verify._diag_helpers import build_bundle_var_config

    run_config = metadata.get("run_config")
    if run_config is None:
        raise RuntimeError(
            f"Bundle {bundle.name} metadata has no top-level 'run_config'. "
            "This is a legacy bundle layout; rehydration is not supported."
        )

    base_config = run_config["base_config"]
    disc = _rehydrate_disc_config(run_config["discretization_config"])
    disc = disc_config_with_bundle_wealth_grid(disc, bundle, metadata)
    sc = _rehydrate_solver_config(run_config.get("solver_config"))
    delta = sc.delta_bequest if sc.delta_bequest >= 0.0 else DELTA_BEQUEST

    var_config = build_bundle_var_config(metadata, bundle)
    model = build_model(base_config, var_config, verbose=False)
    pc = build_precompute(model, disc, verbose=False)
    return model, pc, disc, sc, delta


# =============================================================================
# Probe-point indices
# =============================================================================

def _probe_state_index(pc) -> int:
    """Centre joint-state index for the probe point.

    For 12^3 the natural centre is (6,6,6) — index 6*144 + 6*12 + 6 = 942.
    For other grids, fall through to a centre flatten computed via strides.
    """
    sizes = tuple(int(s) for s in pc.state_grid_sizes)
    centre_coords = tuple(s // 2 for s in sizes)
    strides = []
    acc = 1
    for s in reversed(sizes):
        strides.append(acc)
        acc *= s
    strides = list(reversed(strides))
    return int(sum(c * st for c, st in zip(centre_coords, strides)))


def _wealth_idx_for_value(wealth_grid: np.ndarray, w: float) -> int:
    return int(np.argmin(np.abs(np.asarray(wealth_grid) - w)))


def _scf_median_wealth_by_age(ages: np.ndarray, wealth_grid: np.ndarray) -> np.ndarray:
    """Mirror solver._build_progress_wealth_schedule with source='scf_median'.

    Returns wealth-by-age (model units, AWI-normalized), clipped into the
    bundle's wealth grid bounds.
    """
    from lifecycle.solver import _build_progress_wealth_schedule
    sched, _ = _build_progress_wealth_schedule(ages, wealth_grid, "scf_median")
    return sched


# =============================================================================
# Task 4.1: sanity check
# =============================================================================

def task_load_and_sanity(C, S, B, diag, meta, bundle: Path) -> dict:
    out = {"task": "4.1_load_and_sanity"}
    out["shape_C"] = list(C.shape)
    out["shape_S"] = list(S.shape)
    out["shape_B"] = list(B.shape)
    out["shapes_match"] = (C.shape == S.shape == B.shape)

    meta_diag = meta.get("diagnostics_summary", {}) or {}
    mask = _diag_array(diag, meta_diag, "solved_age_mask")
    if mask is None:
        # Fallback: any age with all-finite C is "solved".
        mask = np.asarray(
            [bool(np.isfinite(C[t]).all()) for t in range(C.shape[0])], dtype=bool
        )
    out["n_ages_solved"] = int(np.sum(mask))
    out["n_ages_total"] = int(mask.size)
    out["solved_full_lifecycle"] = bool(np.all(mask))
    if not out["solved_full_lifecycle"]:
        first = int(np.argmax(mask)) if mask.any() else None
        out["first_solved_age_idx"] = first
        out["partial_bundle"] = True
        out["WARNING"] = (
            f"Partial bundle: only {out['n_ages_solved']}/{out['n_ages_total']} "
            "ages solved. Many tasks below will be skipped or produce degenerate "
            "plots; the EE test will skip unsolved ages anyway."
        )
    else:
        out["partial_bundle"] = False

    # NaN/Inf counts (over solved ages only — partial bundles intentionally
    # have NaN policies on the unsolved slabs).
    nan_total = 0
    inf_total = 0
    for t in range(C.shape[0]):
        if not mask[t]:
            continue
        for name, A in (("C", C), ("S", S), ("B", B)):
            nan_total += int(np.isnan(A[t]).sum())
            inf_total += int(np.isinf(A[t]).sum())
    out["nan_count_solved_ages"] = nan_total
    out["inf_count_solved_ages"] = inf_total

    # Wealth-grid integrity
    ok, msg = _verify_wealth_grid_hash(bundle, meta)
    out["wealth_grid_hash_ok"] = bool(ok)
    out["wealth_grid_msg"] = msg

    return out


# =============================================================================
# Task 4.2: diagnostics review + plot
# =============================================================================

def task_diagnostics_review(C, diag, meta, bundle_name: str, fig_dir: Path) -> dict:
    out = {"task": "4.2_diagnostics_review"}
    meta_diag = meta.get("diagnostics_summary", {}) or {}

    wall = _diag_scalar(diag, meta_diag, "wall_time_sec")
    total_fails = _diag_scalar(diag, meta_diag, "total_newton_failures")
    worst_foc = _diag_scalar(diag, meta_diag, "worst_foc_resid")
    # Histograms may be dicts (pre-aggregated stats) or arrays — fetch the raw
    # value, not the ndarray-wrapped form, so the dict branch below works.
    n_iter_hist = (diag.get("newton_iter_histogram") if diag is not None else None)
    if n_iter_hist is None:
        n_iter_hist = meta_diag.get("newton_iter_histogram")
    bt_hist = (diag.get("backtrack_iter_histogram") if diag is not None else None)
    if bt_hist is None:
        bt_hist = meta_diag.get("backtrack_iter_histogram")
    age_fail = _diag_array(diag, meta_diag, "age_newton_fail")

    out["wall_time_sec"] = None if wall is None else float(wall)
    out["wall_time_hours"] = None if wall is None else float(wall) / 3600.0
    out["total_newton_failures"] = None if total_fails is None else int(total_fails)
    out["worst_foc_resid"] = None if worst_foc is None else float(worst_foc)

    # Failure rate over total cells of the SOLVED-age policy slab.
    cells_per_age = int(np.prod(C.shape[1:]))
    n_age = int(C.shape[0])
    total_cells = cells_per_age * n_age
    if total_fails is not None and total_cells > 0:
        out["newton_fail_rate"] = float(total_fails) / float(total_cells)
    else:
        out["newton_fail_rate"] = None

    # Per-age failures (if present): identify spikes.
    if age_fail is not None and age_fail.size == n_age:
        # Threshold = 0.1% of cells per age (handoff §4.2).
        thresh = 0.001 * cells_per_age
        spike_age_idx = np.where(np.asarray(age_fail) > thresh)[0].tolist()
        out["age_newton_fail"] = [int(x) for x in np.asarray(age_fail).tolist()]
        out["spike_age_idx"] = spike_age_idx
        out["spike_ages"] = [int(t + 22) for t in spike_age_idx]
        # Plot
        try:
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.bar(np.arange(n_age) + 22, np.asarray(age_fail))
            ax.axhline(thresh, color="r", linestyle="--", alpha=0.6,
                       label=f"0.1% of cells/age = {int(thresh)}")
            ax.set_xlabel("Age")
            ax.set_ylabel("Newton failures at age")
            ax.set_title(f"Per-age Newton failures — {bundle_name}")
            ax.legend()
            fig.tight_layout()
            fp = fig_dir / "newton_fail_per_age.png"
            fig.savefig(fp, dpi=120)
            plt.close(fig)
            out["plot_newton_fail_per_age"] = str(fp)
        except Exception as e:
            out["plot_error"] = repr(e)

    # Newton/backtrack histograms can be either:
    #  - dict with pre-aggregated {'p50','p95','p99','max', 'per_age_p99','per_age_max'}
    #  - 1-D array of counts indexed by iteration
    def _hist_quantiles(h, prefix):
        if h is None:
            return
        if isinstance(h, dict):
            for q in ("p50", "p95", "p99", "max"):
                if q in h:
                    out[f"{prefix}_{q}"] = float(h[q])
            return
        arr = np.asarray(h).flatten()
        total = int(arr.sum())
        if total > 0 and arr.ndim == 1 and arr.size <= 64:
            cum = np.cumsum(arr) / total
            out[f"{prefix}_p50"] = int(np.searchsorted(cum, 0.5))
            out[f"{prefix}_p99"] = int(np.searchsorted(cum, 0.99))
            out[f"{prefix}_max"] = int(np.max(np.where(arr > 0)[0]) if (arr > 0).any() else 0)

    _hist_quantiles(n_iter_hist, "newton_iter")
    _hist_quantiles(bt_hist, "backtrack")
    return out


# =============================================================================
# Task 4.3: Localise Newton failures (extreme-alpha proxy)
# =============================================================================

def task_localise_failures(C, S, B, diag, meta, wealth_grid, fig_dir: Path) -> dict:
    out = {"task": "4.3_localise_failures"}
    meta_diag = meta.get("diagnostics_summary", {}) or {}
    age_fail = _diag_array(diag, meta_diag, "age_newton_fail")
    cells_per_age = int(np.prod(C.shape[1:]))
    if age_fail is None:
        out["skipped"] = "no age_newton_fail array"
        return out
    n_age = C.shape[0]
    thresh = 0.001 * cells_per_age
    spike_t = [int(t) for t in np.where(np.asarray(age_fail) > thresh)[0]]
    out["spike_ages"] = [t + 22 for t in spike_t]

    if not spike_t:
        out["note"] = "no per-age failure spikes above 0.1% threshold"
        return out

    # Handoff §4.3 thresholds: extreme leverage on (alpha_s, alpha_b) and
    # extreme consumption-RATE (c/W) corners. The c/W ratio is what flags
    # corner solutions — comparing c against absolute thresholds would
    # mis-fire on small-wealth cells where c naturally tracks W.
    w_grid = np.asarray(wealth_grid, dtype=np.float64)
    # Broadcast: shape (n_z, N_state, n_w); divide by w_grid along last axis.
    rows = []
    for t in spike_t[:6]:  # cap at 6 ages to bound report size
        st = S[t]; bt = B[t]; ct = C[t]
        n_alpha_s_extreme = int(np.sum((st < -3.0) | (st > 3.0)))
        n_alpha_b_extreme = int(np.sum((bt < -7.0) | (bt > 7.0)))
        finite = np.isfinite(ct)
        # c/W computed cell-wise; w_grid has shape (n_w,), broadcasts last axis.
        cw = np.where(w_grid[None, None, :] > 0,
                      ct / np.maximum(w_grid[None, None, :], 1e-12), np.nan)
        n_cW_corner = int(np.sum(finite & np.isfinite(cw) & ((cw < 1e-3) | (cw > 5.0))))
        rows.append({
            "age": int(t + 22),
            "age_newton_fail": int(age_fail[t]),
            "n_alpha_s_extreme": n_alpha_s_extreme,
            "n_alpha_b_extreme": n_alpha_b_extreme,
            "n_cW_corner": n_cW_corner,
            "total_cells_in_slab": int(np.prod(st.shape)),
        })
    out["per_age_summary"] = rows
    return out


# =============================================================================
# Task 4.4: Lifecycle policy shape at probe point
# =============================================================================

def task_policy_shape_at_probe(C, S, B, pc, wealth_grid, ages_arr,
                                bundle_name: str, fig_dir: Path) -> dict:
    out = {"task": "4.4_policy_shape_at_probe"}
    iz = int(pc.n_z // 2)
    js = _probe_state_index(pc)
    scf = _scf_median_wealth_by_age(np.asarray(ages_arr), wealth_grid)
    iw_per_age = np.array(
        [_wealth_idx_for_value(wealth_grid, w) for w in scf], dtype=int
    )

    cT = np.array([C[t, iz, js, iw_per_age[t]] for t in range(C.shape[0])])
    sT = np.array([S[t, iz, js, iw_per_age[t]] for t in range(S.shape[0])])
    bT = np.array([B[t, iz, js, iw_per_age[t]] for t in range(B.shape[0])])
    wT = np.array([wealth_grid[iw_per_age[t]] for t in range(C.shape[0])])

    out["probe_iz"] = iz
    out["probe_js"] = js
    out["wealth_grid_idx_per_age"] = iw_per_age.tolist()
    out["mean_c_at_probe"] = float(np.nanmean(cT))
    out["mean_alpha_s_at_probe"] = float(np.nanmean(sT))
    out["mean_alpha_b_at_probe"] = float(np.nanmean(bT))

    # Monotonicity / boundary diagnostics
    finite_s = sT[np.isfinite(sT)]
    if finite_s.size:
        out["alpha_s_min"] = float(np.min(finite_s))
        out["alpha_s_max"] = float(np.max(finite_s))

    # Plot: 4-panel
    try:
        fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
        x = np.asarray(ages_arr)
        axes[0, 0].plot(x, cT, label="c", color="C0")
        axes[0, 0].set_title("Consumption (AWI units)")
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 1].plot(x, sT, label="alpha_s", color="C1")
        axes[0, 1].axhline(0.0, color="k", lw=0.5)
        axes[0, 1].set_title("Stock share alpha_s")
        axes[0, 1].grid(True, alpha=0.3)
        axes[1, 0].plot(x, bT, label="alpha_b", color="C2")
        axes[1, 0].axhline(0.0, color="k", lw=0.5)
        axes[1, 0].set_title("Bond share alpha_b")
        axes[1, 0].set_xlabel("Age")
        axes[1, 0].grid(True, alpha=0.3)
        bill = 1.0 - sT - bT
        axes[1, 1].plot(x, bill, label="alpha_bill", color="C3")
        axes[1, 1].axhline(0.0, color="k", lw=0.5)
        axes[1, 1].set_title("Bill share = 1 - alpha_s - alpha_b")
        axes[1, 1].set_xlabel("Age")
        axes[1, 1].grid(True, alpha=0.3)
        fig.suptitle(f"Policy at probe point (iz={iz}, js={js}, SCF-median wealth) — {bundle_name}")
        fig.tight_layout()
        fp = fig_dir / "probe_policy_lifecycle.png"
        fig.savefig(fp, dpi=120)
        plt.close(fig)
        out["plot"] = str(fp)
    except Exception as e:
        out["plot_error"] = repr(e)
    return out


# =============================================================================
# Task 4.5: 100K-agent simulation + fan charts
# =============================================================================

def task_simulate_and_fan(C, S, B, pc, model, n_simulations: int,
                           wealth_dynamics_spec: str,
                           bundle_name: str, fig_dir: Path) -> dict:
    """100K-agent forward simulation.

    The wealth_dynamics_spec MUST match the value recorded in the bundle
    metadata (and used by the solver). The simulator only accepts 'ccv_log'
    today, but we still pass the metadata value through so any future
    spec divergence raises a clear error at simulate_lifecycle's gate
    rather than producing silently inconsistent paths.
    """
    out = {"task": "4.5_simulate_and_fan",
           "n_simulations": n_simulations,
           "wealth_dynamics_spec": wealth_dynamics_spec}
    from lifecycle.simulation import simulate_lifecycle

    t0 = time.time()
    sim = simulate_lifecycle(
        C, S, B, pc, model,
        n_simulations=int(n_simulations),
        initial_wealth=0.1,
        initial_z="stationary",
        initial_state="median",
        seed=42,
        wealth_dynamics_spec=wealth_dynamics_spec,
        verbose=False,
    )
    out["sim_wall_sec"] = float(time.time() - t0)

    alive = sim["alive"].astype(bool)
    x = sim["x"]
    c = sim["c"]
    income = sim["income"]
    ages = np.asarray(pc.ages)

    # Mortality check: alive fraction by age
    alive_frac = alive.mean(axis=0)
    out["alive_at_80"] = float(alive_frac[np.argmin(np.abs(ages - 80))])
    out["alive_at_95"] = float(alive_frac[np.argmin(np.abs(ages - 95))])

    # Cross-sectional percentiles
    def _quantiles(arr2d):
        n_age = arr2d.shape[1]
        q = np.zeros((4, n_age))
        for t in range(n_age):
            m = alive[:, t]
            if m.sum() == 0:
                q[:, t] = np.nan
                continue
            vals = arr2d[m, t]
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                q[:, t] = np.nan
                continue
            q[:, t] = [
                np.percentile(vals, 10.0),
                np.percentile(vals, 50.0),
                np.mean(vals),
                np.percentile(vals, 90.0),
            ]
        return q  # rows: p10, p50, mean, p90

    qx = _quantiles(x)
    qc = _quantiles(c)
    qi = _quantiles(income)

    # Consumption smoothing
    log_c = np.where((c > 0) & alive, np.log(c), np.nan)
    dlog_c = np.diff(log_c, axis=1)
    # Mask: both periods alive AND positive c
    both_alive = alive[:, :-1] & alive[:, 1:]
    valid = np.isfinite(dlog_c) & both_alive
    if valid.any():
        out["sigma_dlog_c"] = float(np.nanstd(dlog_c[valid]))
    else:
        out["sigma_dlog_c"] = None

    out["wealth_p50_at_age_65"] = float(qx[1, np.argmin(np.abs(ages - 65))])
    out["wealth_p50_at_age_22"] = float(qx[1, np.argmin(np.abs(ages - 22))])
    peak_idx = int(np.nanargmax(qx[1]))
    out["wealth_p50_peak_age"] = int(ages[peak_idx])
    out["wealth_p50_peak_value"] = float(qx[1, peak_idx])
    out["consumption_p50_at_age_65"] = float(qc[1, np.argmin(np.abs(ages - 65))])

    # Fan plot
    try:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        for ax, q, label in zip(axes, [qx, qc, qi], ["Wealth", "Consumption", "Income"]):
            ax.fill_between(ages, q[0], q[3], alpha=0.25, color="C0", label="p10-p90")
            ax.plot(ages, q[1], color="C0", lw=2, label="median")
            ax.plot(ages, q[2], color="C0", lw=1, linestyle="--", label="mean")
            ax.set_title(label + " (AWI units)")
            ax.set_xlabel("Age")
            ax.grid(True, alpha=0.3)
            ax.legend()
        fig.suptitle(f"Lifecycle fan charts (N={n_simulations}) — {bundle_name}")
        fig.tight_layout()
        fp = fig_dir / "simulation_fan.png"
        fig.savefig(fp, dpi=120)
        plt.close(fig)
        out["plot"] = str(fp)

        # Alive fraction sanity check
        fig2, ax2 = plt.subplots(figsize=(8, 4))
        ax2.plot(ages, alive_frac, "C2-")
        ax2.set_xlabel("Age")
        ax2.set_ylabel("Alive fraction")
        ax2.set_title(f"Alive fraction by age — {bundle_name}")
        ax2.grid(True, alpha=0.3)
        ax2.axhline(0.5, color="k", lw=0.5)
        fp2 = fig_dir / "alive_fraction.png"
        fig2.tight_layout()
        fig2.savefig(fp2, dpi=120)
        plt.close(fig2)
        out["plot_alive"] = str(fp2)
    except Exception as e:
        out["plot_error"] = repr(e)

    return out


# =============================================================================
# Task 4.6: Policy sensitivity to cape
# =============================================================================

def task_cape_sensitivity(C, S, B, pc, wealth_grid, ages_arr,
                           bundle_name: str, fig_dir: Path) -> dict:
    out = {"task": "4.6_cape_sensitivity"}
    sizes = tuple(int(s) for s in pc.state_grid_sizes)
    iz = pc.n_z // 2

    # Real-yields convention (configs/_canonical.py): state vector is
    # (cape, spr, y_1) so axis 0 is the cape-dominant direction.
    # Note on Cholesky entanglement: when state_grid_mode='cholesky'
    # (the canonical setting), moving along axis 0 of the bracket grid
    # changes state[0] (cape) MOST but also nudges state[1] (spr) and
    # state[2] (y_1) by L[1,0] and L[2,0] (the off-diagonal entries of
    # the stationary-covariance Cholesky factor). We surface the physical
    # state vectors at both probe points so the reviewer can interpret
    # the policy delta in light of this entanglement.
    cape_axis = 0
    out["state_axis_names"] = ["cape", "spr", "y_1"]
    n_cape = sizes[cape_axis]
    mean_cape_coord = n_cape // 2
    p75_cape_coord = int(round(0.75 * (n_cape - 1)))

    strides = []
    acc = 1
    for s in reversed(sizes):
        strides.append(acc)
        acc *= s
    strides = list(reversed(strides))
    centre_other = tuple(s // 2 for s in sizes)

    def _coords_to_flat(coords):
        return int(sum(c * st for c, st in zip(coords, strides)))

    coords_mean = list(centre_other); coords_mean[cape_axis] = mean_cape_coord
    coords_p75 = list(centre_other); coords_p75[cape_axis] = p75_cape_coord
    js_mean = _coords_to_flat(coords_mean)
    js_p75 = _coords_to_flat(coords_p75)

    # Physical state at the two probe points (cape, spr, y_1).
    state_grid = np.asarray(pc.state_grid)
    out["js_mean"] = int(js_mean)
    out["js_p75"] = int(js_p75)
    out["state_at_js_mean"] = state_grid[js_mean].tolist()
    out["state_at_js_p75"] = state_grid[js_p75].tolist()
    delta_state = state_grid[js_p75] - state_grid[js_mean]
    out["delta_state_p75_minus_mean"] = delta_state.tolist()
    # Relative motion in spr and y_1 vs cape — flag if not dominated by cape.
    abs_d = np.abs(delta_state)
    if abs_d[0] > 0:
        out["spr_motion_relative_to_cape"] = float(abs_d[1] / abs_d[0])
        out["y1_motion_relative_to_cape"] = float(abs_d[2] / abs_d[0])

    scf = _scf_median_wealth_by_age(np.asarray(ages_arr), wealth_grid)
    iw_per_age = np.array(
        [_wealth_idx_for_value(wealth_grid, w) for w in scf], dtype=int
    )

    s_mean = np.array([S[t, iz, js_mean, iw_per_age[t]] for t in range(S.shape[0])])
    s_p75 = np.array([S[t, iz, js_p75, iw_per_age[t]] for t in range(S.shape[0])])
    b_mean = np.array([B[t, iz, js_mean, iw_per_age[t]] for t in range(B.shape[0])])
    b_p75 = np.array([B[t, iz, js_p75, iw_per_age[t]] for t in range(B.shape[0])])
    c_mean = np.array([C[t, iz, js_mean, iw_per_age[t]] for t in range(C.shape[0])])
    c_p75 = np.array([C[t, iz, js_p75, iw_per_age[t]] for t in range(C.shape[0])])

    out["cape_axis"] = cape_axis
    out["mean_cape_coord"] = mean_cape_coord
    out["p75_cape_coord"] = p75_cape_coord
    # Sign of the change at working ages (22-65)
    mask = (np.asarray(ages_arr) >= 22) & (np.asarray(ages_arr) <= 65)
    finite_mask = np.isfinite(s_mean) & np.isfinite(s_p75)
    use = mask & finite_mask
    if use.any():
        delta_s = s_p75[use] - s_mean[use]
        out["mean_delta_alpha_s_p75_minus_mean"] = float(np.mean(delta_s))
        out["alpha_s_decreased_with_cape"] = bool(np.mean(delta_s) < 0.0)
    else:
        out["mean_delta_alpha_s_p75_minus_mean"] = None

    try:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        x = np.asarray(ages_arr)
        axes[0].plot(x, s_mean, label="cape=mean"); axes[0].plot(x, s_p75, label="cape=p75")
        axes[0].set_title("alpha_s vs age")
        axes[1].plot(x, b_mean, label="cape=mean"); axes[1].plot(x, b_p75, label="cape=p75")
        axes[1].set_title("alpha_b vs age")
        axes[2].plot(x, c_mean / np.maximum(scf, 1e-12), label="cape=mean")
        axes[2].plot(x, c_p75 / np.maximum(scf, 1e-12), label="cape=p75")
        axes[2].set_title("c/W vs age")
        for ax in axes:
            ax.grid(True, alpha=0.3); ax.legend(); ax.set_xlabel("Age")
        fig.suptitle(f"CAPE sensitivity (mean vs p75) — {bundle_name}")
        fig.tight_layout()
        fp = fig_dir / "cape_sensitivity.png"
        fig.savefig(fp, dpi=120)
        plt.close(fig)
        out["plot"] = str(fp)
    except Exception as e:
        out["plot_error"] = repr(e)
    return out


# =============================================================================
# Task 4.7: Policy sensitivity to wealth at age 35 and 75
# =============================================================================

def task_wealth_sensitivity(C, S, B, pc, wealth_grid, ages_arr,
                             bundle_name: str, fig_dir: Path) -> dict:
    out = {"task": "4.7_wealth_sensitivity"}
    iz = pc.n_z // 2
    js = _probe_state_index(pc)

    target_ages = [35, 75]
    summaries = {}
    figs_per_age = []
    for age in target_ages:
        if age not in [int(a) for a in ages_arr]:
            continue
        t = int(np.argmin(np.abs(np.asarray(ages_arr) - age)))
        s_slice = np.asarray(S[t, iz, js, :])
        b_slice = np.asarray(B[t, iz, js, :])
        c_slice = np.asarray(C[t, iz, js, :])
        w = np.asarray(wealth_grid)

        # If the policy slice is entirely NaN (e.g. unsolved age in a partial
        # bundle), report the slice as 'no data' rather than fabricating a
        # 'clamp not active' verdict from NaN < 1e-3 logic.
        all_nan = bool(np.all(~np.isfinite(s_slice)))
        if all_nan:
            summaries[age] = {
                "skipped": "policy slice is all-NaN (unsolved age?)",
                "alpha_s_monotone_dec_fraction": None,
                "wealth_floor_clamp_active": None,
                "alpha_s_at_wmin": None,
                "alpha_s_at_wmax": None,
                "c_at_wmin": None,
            }
            continue

        # Monotonicity of alpha_s in the "relevant range" (above the corner clamp)
        valid = np.isfinite(s_slice)
        if valid.sum() >= 3:
            ds = np.diff(s_slice[valid])
            mono_dec = float(np.mean(ds < 0))
        else:
            mono_dec = None
        # Wealth-floor clamp behaviour at w[0]: solver._lift_to_wealth_grid
        # sets c=W, alpha_s=alpha_b=0 below the implied minimum wealth.
        clamp_active = bool(
            np.isfinite(c_slice[0]) and np.isfinite(s_slice[0]) and np.isfinite(b_slice[0])
            and abs(c_slice[0] - w[0]) < 1e-3
            and abs(s_slice[0]) < 1e-3 and abs(b_slice[0]) < 1e-3
        )
        summaries[age] = {
            "alpha_s_monotone_dec_fraction": mono_dec,
            "wealth_floor_clamp_active": clamp_active,
            "alpha_s_at_wmin": float(s_slice[0]),
            "alpha_s_at_wmax": float(s_slice[-1]),
            "c_at_wmin": float(c_slice[0]),
        }

        try:
            fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
            axes[0].plot(w, s_slice); axes[0].set_title(f"alpha_s vs W (age {age})")
            axes[1].plot(w, b_slice); axes[1].set_title(f"alpha_b vs W (age {age})")
            axes[2].plot(w, c_slice); axes[2].set_title(f"c vs W (age {age})")
            for ax in axes:
                ax.set_xscale("log")
                ax.grid(True, alpha=0.3)
                ax.set_xlabel("Wealth (log scale, AWI units)")
            fig.suptitle(f"Wealth sensitivity at age {age} (iz={iz}, js={js}) — {bundle_name}")
            fig.tight_layout()
            fp = fig_dir / f"wealth_sensitivity_age_{age}.png"
            fig.savefig(fp, dpi=120)
            plt.close(fig)
            figs_per_age.append(str(fp))
        except Exception as e:
            summaries[age]["plot_error"] = repr(e)

    out["per_age"] = summaries
    out["plots"] = figs_per_age
    return out


# =============================================================================
# Task 4.8: EE sim-path via subprocess
# =============================================================================

def task_ee_simpath(bundle: Path, n_simulations: int = 5000,
                     eval_mode: str = "next_finer") -> dict:
    out = {"task": "4.8_ee_simpath", "eval_mode": eval_mode,
           "n_simulations": n_simulations}
    cmd = [
        sys.executable, "verify/ee_simpath.py", str(bundle),
        "--eval-mode", eval_mode,
        "--n-simulations", str(int(n_simulations)),
        "--seed", "42",
    ]
    out["cmd"] = " ".join(cmd)
    try:
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        out["wall_sec"] = float(time.time() - t0)
        out["returncode"] = int(proc.returncode)
        # Trim stdout/stderr (only keep the last 4 KB each — the gate summary
        # is at the end).
        out["stdout_tail"] = proc.stdout[-4000:]
        out["stderr_tail"] = proc.stderr[-4000:]
    except Exception as e:
        out["subprocess_error"] = repr(e)
        return out

    # Load the JSON the subprocess wrote.
    ee_json = bundle / "ee_simpath.json"
    if ee_json.exists():
        with ee_json.open("r", encoding="utf-8") as f:
            ee = json.load(f)
        out["global_mean_log10_abs_ee"] = ee.get("global_mean_log10_abs_ee")
        out["global_max_log10_abs_ee"] = ee.get("global_max_log10_abs_ee")
        out["gates"] = ee.get("gates")
    return out


# =============================================================================
# Task 4.9: Edge-case spot checks
# =============================================================================

def task_edge_cases(C, S, B, pc, model, wealth_grid, ages_arr) -> dict:
    out = {"task": "4.9_edge_cases"}
    iz = pc.n_z // 2
    js = _probe_state_index(pc)

    # Terminal age (last index)
    t_term = int(C.shape[0] - 1)
    out["terminal_age"] = int(ages_arr[t_term])
    iw_mid = len(wealth_grid) // 2
    out["terminal_c_at_probe"] = float(C[t_term, iz, js, iw_mid])
    out["terminal_alpha_s_at_probe"] = float(S[t_term, iz, js, iw_mid])
    out["terminal_alpha_b_at_probe"] = float(B[t_term, iz, js, iw_mid])

    # Retire->work boundary (age 66 = idx 44; age 67 = idx 45)
    if 67 in [int(a) for a in ages_arr]:
        t67 = int(np.argmin(np.abs(np.asarray(ages_arr) - 67)))
        t66 = t67 - 1
        if 0 <= t66:
            jump_c = float(np.nanmean(np.abs(C[t67, iz, js, :] - C[t66, iz, js, :])))
            jump_s = float(np.nanmean(np.abs(S[t67, iz, js, :] - S[t66, iz, js, :])))
            jump_b = float(np.nanmean(np.abs(B[t67, iz, js, :] - B[t66, iz, js, :])))
            out["boundary_age_66_to_67_mean_abs_jump"] = {
                "c": jump_c, "alpha_s": jump_s, "alpha_b": jump_b,
            }

    # Lambda=0 bundle: alpha_b should be near 0 at probe (across solved ages).
    bT_probe = np.array([B[t, iz, js, iw_mid] for t in range(B.shape[0])])
    out["alpha_b_at_probe_mean"] = float(np.nanmean(bT_probe))
    out["alpha_b_at_probe_p95"] = float(np.nanpercentile(np.abs(bT_probe), 95))
    return out


# =============================================================================
# Verdict
# =============================================================================

def _classify_verdict(results: dict) -> str:
    """Aggregate the worst bucket across hard gates."""
    flags = []

    sane = results.get("4.1_load_and_sanity", {})
    if not sane.get("solved_full_lifecycle", True):
        flags.append(("PASS-WITH-CAVEATS", "partial bundle: not all ages solved"))
    if sane.get("nan_count_solved_ages", 0) > 0 or sane.get("inf_count_solved_ages", 0) > 0:
        flags.append(("FAIL", "NaN/Inf in solved-age policy arrays"))
    if not sane.get("wealth_grid_hash_ok", True):
        flags.append(("FAIL", "wealth grid hash mismatch"))

    diag = results.get("4.2_diagnostics_review", {})
    rate = diag.get("newton_fail_rate")
    if rate is not None:
        if rate > 0.005:
            flags.append(("FAIL", f"Newton fail rate {rate*100:.3f}% > 0.5%"))
        elif rate > 0.001:
            flags.append(("PASS-WITH-CAVEATS",
                          f"Newton fail rate {rate*100:.3f}% in 0.1-0.5% band"))

    sim = results.get("4.5_simulate_and_fan", {})
    sigma = sim.get("sigma_dlog_c")
    if sigma is not None:
        if sigma > 0.10:
            flags.append(("FAIL", f"sigma(dlog c) = {sigma:.3f} > 0.10"))
        elif sigma > 0.05:
            flags.append(("PASS-WITH-CAVEATS",
                          f"sigma(dlog c) = {sigma:.3f} in 0.05-0.10 band"))

    cape = results.get("4.6_cape_sensitivity", {})
    if cape.get("alpha_s_decreased_with_cape") is False:
        flags.append(("FAIL", "alpha_s did NOT decrease as cape rose mean -> p75"))

    ee = results.get("4.8_ee_simpath", {}) or {}
    gates = ee.get("gates") or []
    for g in gates:
        if g.get("pass") is False and g.get("grade") == "publication":
            flags.append(("PASS-WITH-CAVEATS",
                          f"publication EE gate {g['phase']}/{g['cell_set']} FAIL"))

    if not flags:
        return "PASS"
    rank = {"FAIL": 2, "PASS-WITH-CAVEATS": 1, "PASS": 0}
    return max(flags, key=lambda x: rank[x[0]])[0]


# =============================================================================
# Markdown report
# =============================================================================

def _rel_to_report(fp: str | None, report_dir: Path) -> str:
    """Convert an absolute figure path to a path relative to the report's dir.

    Falls back to the original string on any failure (e.g. cross-drive on
    Windows). Returns '' when fp is None.
    """
    if not fp:
        return ""
    try:
        return os.path.relpath(str(fp), str(report_dir)).replace(os.sep, "/")
    except Exception:
        return str(fp)


def _format_markdown_report(results: dict, bundle_name: str,
                             metadata: dict, verdict: str,
                             reviewed_date: str,
                             report_dir: Path) -> str:
    rc = metadata.get("run_config", {}) or {}
    bc = rc.get("base_config", {}) or {}
    pa = rc.get("predictability_ablation", {}) or {}

    gamma = bc.get("gamma", "?")
    lam = rc.get("term_premium_theta", "?")
    grid = rc.get("discretization_config", {}).get("state_grid_sizes", "?")
    n_z = rc.get("discretization_config", {}).get("n_z", "?")

    lines = []
    lines.append(f"# Bundle review — `{bundle_name}`")
    lines.append("")
    lines.append(f"**Config:** gamma={gamma}, lambda={lam}, "
                 f"dataset={rc.get('term_premium_dataset', '?')}, "
                 f"system={pa.get('system_label', '?')}, "
                 f"grid={grid}, nz={n_z}")
    wall = results.get("4.2_diagnostics_review", {}).get("wall_time_hours")
    lines.append(f"**Wall time:** {wall:.2f}h" if wall else "**Wall time:** ?")
    lines.append(f"**Reviewed:** {reviewed_date}")
    lines.append(f"**Verdict:** {verdict}")
    lines.append("")
    lines.append("---")
    lines.append("")

    # 1. Diagnostics
    sane = results.get("4.1_load_and_sanity", {})
    diag = results.get("4.2_diagnostics_review", {})
    lines.append("## 1. Diagnostics")
    lines.append("")
    lines.append(f"- Solved ages: {sane.get('n_ages_solved', '?')}/{sane.get('n_ages_total', '?')}")
    fr = diag.get("newton_fail_rate")
    rate_str = f"{fr*100:.4f}%" if fr is not None else "?"
    lines.append(f"- Total Newton failures: {diag.get('total_newton_failures', '?')} ({rate_str} of cells)")
    lines.append(f"- Worst FOC residual: {diag.get('worst_foc_resid', '?')}")
    lines.append(f"- Newton iter p50/p99/max: "
                 f"{diag.get('newton_iter_p50', '?')}/"
                 f"{diag.get('newton_iter_p99', '?')}/"
                 f"{diag.get('newton_iter_max', '?')}")
    lines.append(f"- Wall time: {diag.get('wall_time_sec', '?')}s "
                 f"({diag.get('wall_time_hours', '?')}h)")
    lines.append(f"- NaN in solved ages: {sane.get('nan_count_solved_ages', '?')}")
    lines.append(f"- Inf in solved ages: {sane.get('inf_count_solved_ages', '?')}")
    lines.append(f"- Wealth-grid hash: {sane.get('wealth_grid_msg', '?')}")
    if diag.get("spike_ages"):
        lines.append(f"- Spike ages (newton fails > 0.1% of cells): {diag['spike_ages']}")
    if diag.get("plot_newton_fail_per_age"):
        lines.append(f"- Plot: `{_rel_to_report(diag['plot_newton_fail_per_age'], report_dir)}`")
    lines.append("")

    # 2. Probe-point policy
    probe = results.get("4.4_policy_shape_at_probe", {}) or {}
    lines.append("## 2. Lifecycle policy shape at probe point")
    lines.append("")
    lines.append(f"- iz={probe.get('probe_iz', '?')}, js={probe.get('probe_js', '?')}")
    lines.append(f"- Mean consumption (probe): {probe.get('mean_c_at_probe', '?')}")
    lines.append(f"- Mean alpha_s (probe): {probe.get('mean_alpha_s_at_probe', '?')}")
    lines.append(f"- Mean alpha_b (probe): {probe.get('mean_alpha_b_at_probe', '?')}")
    if probe.get("plot"):
        lines.append(f"- Plot: `{_rel_to_report(probe['plot'], report_dir)}`")
    lines.append("")

    # 3. Sim
    sim = results.get("4.5_simulate_and_fan", {}) or {}
    lines.append("## 3. 100K-agent simulation")
    lines.append("")
    if sim.get("skipped"):
        lines.append(f"- (skipped: {sim.get('skipped')})")
    else:
        lines.append(f"- N={sim.get('n_simulations', '?')}, sim_wall={sim.get('sim_wall_sec', '?')}s")
        lines.append(f"- Wealth p50 at age 22 / 65 / peak={sim.get('wealth_p50_peak_age')}: "
                     f"{sim.get('wealth_p50_at_age_22'):.3f} / "
                     f"{sim.get('wealth_p50_at_age_65'):.3f} / "
                     f"{sim.get('wealth_p50_peak_value'):.3f}")
        lines.append(f"- Alive fraction at age 80: {sim.get('alive_at_80', '?')}")
        lines.append(f"- Alive fraction at age 95: {sim.get('alive_at_95', '?')}")
        lines.append(f"- sigma(dlog c): {sim.get('sigma_dlog_c', '?')}")
        if sim.get("plot"):
            lines.append(f"- Plot: `{_rel_to_report(sim['plot'], report_dir)}`")
        if sim.get("plot_alive"):
            lines.append(f"- Plot: `{_rel_to_report(sim['plot_alive'], report_dir)}`")
    lines.append("")

    # 4. CAPE sensitivity
    cape = results.get("4.6_cape_sensitivity", {}) or {}
    lines.append("## 4. CAPE sensitivity (mean -> p75)")
    lines.append("")
    if cape.get("skipped"):
        lines.append(f"- (skipped: {cape['skipped']})")
    else:
        sm = cape.get("state_at_js_mean")
        sp = cape.get("state_at_js_p75")
        ds = cape.get("delta_state_p75_minus_mean")
        if sm and sp:
            lines.append(f"- Probe states (cape, spr, y_1): "
                         f"mean={['{:.4f}'.format(v) for v in sm]}, "
                         f"p75={['{:.4f}'.format(v) for v in sp]}")
            lines.append(f"- Delta state p75-mean: "
                         f"{['{:+.4f}'.format(v) for v in ds]}  "
                         f"(Cholesky entanglement: |Δspr/Δcape|="
                         f"{cape.get('spr_motion_relative_to_cape', 0):.2f}, "
                         f"|Δy1/Δcape|={cape.get('y1_motion_relative_to_cape', 0):.2f})")
        lines.append(f"- Mean delta alpha_s (working ages): "
                     f"{cape.get('mean_delta_alpha_s_p75_minus_mean', '?')}")
        lines.append(f"- Alpha_s decreased with cape: "
                     f"{cape.get('alpha_s_decreased_with_cape', '?')}")
        if cape.get("plot"):
            lines.append(f"- Plot: `{_rel_to_report(cape['plot'], report_dir)}`")
    lines.append("")

    # 5. Wealth sensitivity
    ws = results.get("4.7_wealth_sensitivity", {}) or {}
    lines.append("## 5. Wealth sensitivity")
    lines.append("")
    for age, info in (ws.get("per_age") or {}).items():
        lines.append(f"- Age {age}: alpha_s monotone-dec fraction = "
                     f"{info.get('alpha_s_monotone_dec_fraction', '?')}, "
                     f"floor clamp active = {info.get('wealth_floor_clamp_active', '?')}")
        lines.append(f"   alpha_s(w_min)={info.get('alpha_s_at_wmin', '?')}, "
                     f"alpha_s(w_max)={info.get('alpha_s_at_wmax', '?')}, "
                     f"c(w_min)={info.get('c_at_wmin', '?')}")
    for fp in ws.get("plots", []):
        lines.append(f"- Plot: `{_rel_to_report(fp, report_dir)}`")
    lines.append("")

    # 6. EE
    ee = results.get("4.8_ee_simpath", {}) or {}
    lines.append("## 6. Euler-equation sim-path residual")
    lines.append("")
    if ee.get("skipped"):
        lines.append(f"- (skipped: {ee['skipped']})")
    else:
        lines.append(f"- Eval mode: {ee.get('eval_mode')}")
        lines.append(f"- Wall: {ee.get('wall_sec', '?')}s, returncode={ee.get('returncode', '?')}")
        lines.append(f"- Global mean log10|EE|: {ee.get('global_mean_log10_abs_ee')}")
        lines.append(f"- Global max log10|EE|: {ee.get('global_max_log10_abs_ee')}")
        gates = ee.get("gates") or []
        if gates:
            lines.append("- Gates:")
            for g in gates:
                if g.get("pass") is None:
                    continue
                v = "PASS" if g["pass"] else "FAIL"
                lines.append(f"   {g['phase']:11s} {g['cell_set']:14s} {g['grade']:11s}  "
                             f"mean={g['mean_log10_abs_ee']:.3f} / "
                             f"max={g['max_log10_abs_ee']:.3f}  -> {v}")
    lines.append("")

    # 7. Edge cases
    ec = results.get("4.9_edge_cases", {}) or {}
    lines.append("## 7. Edge-case spot checks")
    lines.append("")
    lines.append(f"- Terminal age {ec.get('terminal_age', '?')} at probe: "
                 f"c={ec.get('terminal_c_at_probe', '?')}, "
                 f"alpha_s={ec.get('terminal_alpha_s_at_probe', '?')}, "
                 f"alpha_b={ec.get('terminal_alpha_b_at_probe', '?')}")
    bj = ec.get("boundary_age_66_to_67_mean_abs_jump")
    if bj:
        lines.append(f"- Retire->work boundary (age 66-67) mean abs jump: "
                     f"c={bj['c']:.4f}, alpha_s={bj['alpha_s']:.4f}, alpha_b={bj['alpha_b']:.4f}")
    lines.append(f"- alpha_b at probe (mean across ages): {ec.get('alpha_b_at_probe_mean', '?')}")
    lines.append(f"- |alpha_b| p95 across ages: {ec.get('alpha_b_at_probe_p95', '?')}")
    lines.append("")

    # 8. Localised failures
    loc = results.get("4.3_localise_failures", {}) or {}
    if loc.get("per_age_summary"):
        lines.append("## 8. Newton-failure localisation (extreme-cell proxies)")
        lines.append("")
        lines.append("| age | newton_fail | alpha_s_extreme | alpha_b_extreme | c/W_corner |")
        lines.append("| ---: | ---: | ---: | ---: | ---: |")
        for row in loc["per_age_summary"]:
            lines.append(f"| {row['age']} | {row['age_newton_fail']} | "
                         f"{row['n_alpha_s_extreme']} | {row['n_alpha_b_extreme']} | "
                         f"{row['n_cW_corner']} |")
        lines.append("")

    return "\n".join(lines)


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("bundle", help="Bundle dir or bare name (looked up under saved_runs/).")
    parser.add_argument("--preflight", action="store_true",
                        help="Run only file-integrity + metadata-rehydration checks (~10s).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run everything except simulate_lifecycle and ee_simpath.")
    parser.add_argument("--skip-sim", action="store_true",
                        help="Skip the 100K-agent simulation.")
    parser.add_argument("--skip-ee", action="store_true",
                        help="Skip verify/ee_simpath.py.")
    parser.add_argument("--auto-rename", action="store_true",
                        help="Rename a single policy_arrays.npz.<hash> back to policy_arrays.npz.")
    parser.add_argument("--n-simulations", type=int, default=100_000)
    parser.add_argument("--ee-n-simulations", type=int, default=5000)
    parser.add_argument("--ee-eval-mode", default="next_finer",
                        choices=("same", "next_finer", "double"))
    parser.add_argument("--out-dir", default="docs/scans",
                        help="Where to put BUNDLE_REVIEW_*.md and figures/<name>/.")
    parser.add_argument("--no-summary-json", action="store_true",
                        help="Skip writing saved_runs/<bundle>/analysis_summary.json.")
    args = parser.parse_args()

    bundle = _resolve_bundle_path(args.bundle)
    print(f"[analyze] Bundle: {bundle}", flush=True)

    # ---- Preflight: file integrity ----
    print("[analyze] File integrity check...", flush=True)
    ok, msg = _check_and_repair_policy_arrays(bundle, auto_rename=args.auto_rename)
    print(f"  policy_arrays: {msg}", flush=True)
    if not ok and not args.preflight:
        # In preflight mode, this is just a status; otherwise we cannot proceed.
        raise SystemExit(2)

    metadata = _load_metadata(bundle)
    wg_ok, wg_msg = _verify_wealth_grid_hash(bundle, metadata)
    print(f"  wealth_grid:  {wg_msg}", flush=True)
    if not wg_ok and not args.preflight:
        raise SystemExit(2)

    # ---- Preflight: rebuild model + check shape ----
    print("[analyze] Rebuilding model from metadata (CPU JAX may take 30-60s)...", flush=True)
    t0 = time.time()
    model, pc, disc, solver_config, delta = _rebuild_model_and_pc(bundle, metadata)
    print(f"  rebuilt in {time.time()-t0:.1f}s; pc.n_age={pc.n_age}, pc.n_z={pc.n_z}, "
          f"pc.N_state={pc.N_state}, pc.n_w={pc.n_w}", flush=True)
    saved_shape = tuple(metadata["shape"])
    expected_shape = (pc.n_age, pc.n_z, pc.N_state, pc.n_w)
    print(f"  policy shape match: {saved_shape == expected_shape} "
          f"(saved={saved_shape}, expected={expected_shape})", flush=True)

    if args.preflight:
        print("[analyze] --preflight: done. Bundle is ready for the full analysis.",
              flush=True)
        return 0

    # ---- Full analysis ----
    bundle_name = bundle.name
    today = _date.today().isoformat()
    out_root = Path(args.out_dir)
    fig_dir = out_root / "figures" / bundle_name
    fig_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_root / f"BUNDLE_REVIEW_{bundle_name}_{today}.md"

    print(f"[analyze] Loading policy bundle...", flush=True)
    from lifecycle.policy_io import load_policy_bundle
    C, S, B, diag, _meta = load_policy_bundle(bundle)
    print(f"  policy loaded: C={C.shape}, S={S.shape}, B={B.shape}", flush=True)

    wealth_grid = np.load(bundle / metadata.get("wealth_grid_file", "wealth_grid.npy"),
                          allow_pickle=False).astype(np.float64)
    ages_arr = np.asarray(pc.ages)

    results: dict[str, Any] = {
        "bundle_path": str(bundle),
        "bundle_name": bundle_name,
        "reviewed_date": today,
    }

    # Task 4.1
    print("[task 4.1] Load & sanity-check...", flush=True)
    results["4.1_load_and_sanity"] = task_load_and_sanity(C, S, B, diag, metadata, bundle)

    # Task 4.2
    print("[task 4.2] Diagnostics review...", flush=True)
    results["4.2_diagnostics_review"] = task_diagnostics_review(
        C, diag, metadata, bundle_name, fig_dir
    )

    # Task 4.3
    print("[task 4.3] Localise Newton failures (extreme-cell proxy)...", flush=True)
    results["4.3_localise_failures"] = task_localise_failures(
        C, S, B, diag, metadata, wealth_grid, fig_dir
    )

    # Task 4.4
    print("[task 4.4] Policy shape at probe point...", flush=True)
    results["4.4_policy_shape_at_probe"] = task_policy_shape_at_probe(
        C, S, B, pc, wealth_grid, ages_arr, bundle_name, fig_dir
    )

    # Task 4.5
    if args.dry_run or args.skip_sim:
        results["4.5_simulate_and_fan"] = {"task": "4.5_simulate_and_fan",
                                            "skipped": "--dry-run or --skip-sim"}
    else:
        spec = metadata.get("wealth_dynamics_spec", "ccv_log")
        print(f"[task 4.5] {args.n_simulations}-agent simulation "
              f"(spec={spec}, ~5 min GPU, longer on CPU)...",
              flush=True)
        results["4.5_simulate_and_fan"] = task_simulate_and_fan(
            C, S, B, pc, model, args.n_simulations, spec, bundle_name, fig_dir
        )

    # Task 4.6
    if args.dry_run or args.skip_sim:
        results["4.6_cape_sensitivity"] = {"task": "4.6_cape_sensitivity",
                                            "skipped": "--dry-run or --skip-sim"}
    else:
        print("[task 4.6] CAPE sensitivity (mean vs p75)...", flush=True)
        results["4.6_cape_sensitivity"] = task_cape_sensitivity(
            C, S, B, pc, wealth_grid, ages_arr, bundle_name, fig_dir
        )

    # Task 4.7
    print("[task 4.7] Wealth sensitivity at age 35 / 75...", flush=True)
    results["4.7_wealth_sensitivity"] = task_wealth_sensitivity(
        C, S, B, pc, wealth_grid, ages_arr, bundle_name, fig_dir
    )

    # Task 4.8
    if args.dry_run or args.skip_ee:
        results["4.8_ee_simpath"] = {"task": "4.8_ee_simpath",
                                      "skipped": "--dry-run or --skip-ee"}
    else:
        print(f"[task 4.8] EE sim-path via verify/ee_simpath.py "
              f"(~5 min on GPU)...", flush=True)
        results["4.8_ee_simpath"] = task_ee_simpath(
            bundle, n_simulations=args.ee_n_simulations,
            eval_mode=args.ee_eval_mode,
        )

    # Task 4.9
    print("[task 4.9] Edge-case spot checks...", flush=True)
    results["4.9_edge_cases"] = task_edge_cases(C, S, B, pc, model, wealth_grid, ages_arr)

    verdict = _classify_verdict(results)
    results["VERDICT"] = verdict
    print(f"\n[analyze] VERDICT: {verdict}", flush=True)

    # ---- Write report ----
    md = _format_markdown_report(
        results, bundle_name, metadata, verdict, today,
        report_dir=report_path.parent,
    )
    report_path.write_text(md, encoding="utf-8")
    print(f"[analyze] Report:  {report_path}", flush=True)
    print(f"[analyze] Figures: {fig_dir}", flush=True)

    # ---- Save machine-readable summary ----
    if not args.no_summary_json:
        summary_path = bundle / "analysis_summary.json"
        # Make JSON-safe by stringifying numpy types.
        def _to_jsonable(v):
            if isinstance(v, dict):
                return {k: _to_jsonable(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [_to_jsonable(x) for x in v]
            if isinstance(v, (np.integer,)):
                return int(v)
            if isinstance(v, (np.floating,)):
                return None if np.isnan(v) else float(v)
            if isinstance(v, np.ndarray):
                return v.tolist()
            return v
        summary_path.write_text(
            json.dumps(_to_jsonable(results), indent=2, default=str),
            encoding="utf-8",
        )
        print(f"[analyze] Summary: {summary_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
