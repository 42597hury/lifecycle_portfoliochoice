"""Inline analysis for state-grid convergence sweep.

Loads g7..g11 and the reference (12,12,12) grid; computes sanity, wall time,
probe-point, sup-norm vs ref, cape sensitivity, and aggregate L2 diff.
"""
from __future__ import annotations

import json
import os
import sys
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# Suppress JAX verbosity for clean tabular output
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from lifecycle.policy_io import load_policy_bundle  # noqa: E402
from verify._diag_helpers import build_bundle_var_config  # noqa: E402
from lifecycle.discretization import build_state_grid  # noqa: E402

BUNDLES = [
    ("g7", "saved_runs/thesis_bundles/convergence/g7_nz16"),
    ("g8", "saved_runs/thesis_bundles/convergence/g8_nz17"),
    ("g9", "saved_runs/thesis_bundles/convergence/g9_nz18"),
    ("g10", "saved_runs/thesis_bundles/convergence/g10_nz19"),
    ("g11", "saved_runs/thesis_bundles/convergence/g11_nz20"),
    ("ref", "saved_runs/thesis_bundles/lifecycle/full/gamma3_lambda0p0"),
]

START_AGE = 22  # age = 22 + age_idx


def load_all():
    bundles = {}
    for name, path in BUNDLES:
        C, S, B, diag, meta = load_policy_bundle(path)
        rc = meta["run_config"]
        disc = rc["discretization_config"]
        vc = build_bundle_var_config(meta, path)
        # state grids
        Phi_full = np.asarray(vc["Phi"], dtype=float)
        z_bar = np.asarray(vc["z_bar"], dtype=float)
        Omega = np.asarray(vc["Omega"], dtype=float)
        state_idx = tuple(vc["state_indices"])
        Phi_ss = Phi_full[np.ix_(state_idx, state_idx)]
        Sigma_ss = Omega[np.ix_(state_idx, state_idx)]
        z_state = z_bar[list(state_idx)]
        mu_intercept = (np.eye(len(state_idx)) - Phi_ss) @ z_state
        n_stds = disc.get("state_n_stds") or 3.0
        if isinstance(n_stds, (list, tuple)):
            n_stds = list(n_stds)
        grid_info = build_state_grid(
            disc["state_grid_sizes"],
            mu_intercept,
            Phi_ss,
            Sigma_ss,
            n_stds=n_stds,
            mode=disc.get("state_grid_mode", "cholesky"),
        )
        wgrid = np.load(os.path.join(path, "wealth_grid.npy"))
        # eager sanity counts (do this before we drop the raw float64 arrays
        # to control peak memory)
        n_nan = int(
            np.isnan(C).sum() + np.isnan(S).sum() + np.isnan(B).sum()
        )
        n_inf = int(
            np.isinf(C).sum() + np.isinf(S).sum() + np.isinf(B).sum()
        )
        bundles[name] = dict(
            C=C, S=S, B=B, diag=diag, meta=meta,
            sg=grid_info["state_grid"],
            brackets=grid_info["state_bracket_grids"],
            sizes=tuple(int(s) for s in disc["state_grid_sizes"]),
            n_z=int(disc["n_z"]),
            wgrid=wgrid,
            path=path,
            n_nan=n_nan,
            n_inf=n_inf,
        )
    return bundles


def compute_alpha(C, S, B, wgrid):
    """Return alpha_s = S / (S+B), alpha_b = B / (S+B), c/W as float32.

    For cells where the invested portfolio fin = S+B is a tiny fraction of W
    (i.e., consumption nearly exhausts wealth), alpha is economically
    meaningless: we mark them NaN to keep sup-norms interpretable.
    """
    C = C.astype(np.float32, copy=False)
    S = S.astype(np.float32, copy=False)
    B = B.astype(np.float32, copy=False)
    W = wgrid.astype(np.float32)
    Wb = W[None, None, None, :]
    fin = S + B
    # Threshold: |fin| < 1% of W means almost no risky/safe portfolio to speak of
    bad = np.abs(fin) < (np.float32(0.01) * np.maximum(np.abs(Wb), np.float32(1e-6)))
    safe = np.where(bad, np.float32(np.nan), fin)
    alpha_s = (S / safe).astype(np.float32)
    alpha_b = (B / safe).astype(np.float32)
    cw = (C / np.maximum(Wb, np.float32(1e-8))).astype(np.float32)
    return alpha_s, alpha_b, cw


def reshape_policy(arr, sizes):
    """Reshape (78, n_z, N_state, n_w) -> (78, n_z, n_cape, n_spr, n_y, n_w)
    given sizes = (n_cape, n_spr, n_y).
    """
    A, Z, N, W = arr.shape
    nc, ns, ny = sizes
    assert nc * ns * ny == N, f"sizes {sizes} != N {N}"
    # joint_index ordering = np.ndindex(n_cape, n_spr, n_y) → C-order
    return arr.reshape(A, Z, nc, ns, ny, W)


def interp_axis(arr, axis, src_pts, dst_pts):
    """1-D linear interp of arr along `axis` from src_pts to dst_pts."""
    arr = np.asarray(arr)
    src_pts = np.asarray(src_pts)
    dst_pts = np.asarray(dst_pts)
    # Move axis to last
    a = np.moveaxis(arr, axis, -1)
    flat_shape = a.shape[:-1]
    a_flat = a.reshape(-1, a.shape[-1])
    out = np.empty((a_flat.shape[0], dst_pts.shape[0]), dtype=a.dtype)
    for i in range(a_flat.shape[0]):
        out[i] = np.interp(dst_pts, src_pts, a_flat[i])
    out = out.reshape(*flat_shape, dst_pts.shape[0])
    return np.moveaxis(out, -1, axis)


def interp_to_ref_state(arr6d, src_brackets, ref_brackets):
    """Linearly interp arr6d (A,Z,nc,ns,ny,W) onto ref state brackets along
    cape, spr, y_1 axes.
    """
    out = arr6d
    for ax, src, ref in zip([2, 3, 4], src_brackets, ref_brackets):
        out = interp_axis(out, axis=ax, src_pts=src, dst_pts=ref)
    return out


def interp_z_axis(arr6d_or_4d, n_z_src, n_z_ref):
    """Interp the z (Hermite) axis from its source size to ref size, treating
    both as uniform indices in [0, 1]. The exact GH nodes differ, so this is
    an approximation — z-axis convergence is also part of the sweep, so we
    report values at a fixed *quantile* of z (median ≈ central index)."""
    pass  # not used directly; we slice at median z separately


def median_z_index(n_z):
    return n_z // 2


def percentile_w_index(wgrid, q):
    target = np.quantile(wgrid, q)
    return int(np.argmin(np.abs(wgrid - target)))


def main():
    print("loading bundles …")
    B = load_all()
    grids = ["g7", "g8", "g9", "g10", "g11", "ref"]

    # Reshape policies into structured form (float32 to save memory)
    structured = {}
    for k in grids:
        b = B[k]
        # also compute S/W, B/W (well-defined everywhere wealth>0)
        C32 = b["C"].astype(np.float32, copy=False)
        S32 = b["S"].astype(np.float32, copy=False)
        Bm32 = b["B"].astype(np.float32, copy=False)
        Wb = b["wgrid"].astype(np.float32)[None, None, None, :]
        sw = (S32 / np.maximum(Wb, np.float32(1e-8))).astype(np.float32)
        bw = (Bm32 / np.maximum(Wb, np.float32(1e-8))).astype(np.float32)
        alpha_s, alpha_b, cw = compute_alpha(b["C"], b["S"], b["B"], b["wgrid"])
        structured[k] = dict(
            alpha_s_5d=reshape_policy(alpha_s, b["sizes"]),
            alpha_b_5d=reshape_policy(alpha_b, b["sizes"]),
            cw_5d=reshape_policy(cw, b["sizes"]),
            sw_5d=reshape_policy(sw, b["sizes"]),
            bw_5d=reshape_policy(bw, b["sizes"]),
            n_w=b["C"].shape[-1],
            n_z=b["n_z"],
            wgrid=b["wgrid"],
            sizes=b["sizes"],
            brackets=b["brackets"],
        )
        # drop the heavy raw arrays now that we have alpha/cw
        b["C"] = None
        b["S"] = None
        b["B"] = None

    ref = structured["ref"]
    ref_brackets = ref["brackets"]

    # ------------------------------------------------------------------
    # 1. Sanity checks
    # ------------------------------------------------------------------
    print("\n=== 1. Sanity checks ===")
    sanity_rows = []
    for k in grids:
        b = B[k]
        diag = b["diag"]
        mask = np.asarray(diag.get("solved_age_mask"))
        all_solved = bool(mask.all()) if mask.size else False
        n_nan = int(b["n_nan"])
        n_inf = int(b["n_inf"])
        newton_fail = int(diag.get("total_newton_failures", 0))
        wall = float(diag.get("wall_time_sec", float("nan")))
        hist = diag.get("newton_iter_histogram")
        if isinstance(hist, dict):
            p50 = hist.get("p50", -1)
            p95 = hist.get("p95", -1)
            p99 = hist.get("p99", -1)
            p_max = hist.get("max", -1)
        else:
            p50 = p95 = p99 = p_max = -1
        sanity_rows.append(
            (k, b["sizes"], b["n_z"], all_solved, n_nan, n_inf, newton_fail, wall, p50, p95, p99, p_max)
        )
        print(
            f"  {k:<3} sizes={b['sizes']} n_z={b['n_z']:>2} solved_all={all_solved} "
            f"NaN={n_nan} Inf={n_inf} newton_fail={newton_fail} "
            f"wall_min={wall/60:.1f} newton_iter p50/p95/p99/max={p50}/{p95}/{p99}/{p_max}"
        )

    # ------------------------------------------------------------------
    # 2. Probe-point convergence
    # ------------------------------------------------------------------
    # Choose the median state cell in each grid: median cape, median spr, median y
    # We anchor at the bracket centers (cholesky-u = 0) and SCF-median wealth.
    # SCF median ≈ 1.0 AWI is a reasonable proxy; we pick the wealth grid index
    # nearest to W=1.0.
    print("\n=== 2. Probe-point convergence (median state cell, W~1.0 AWI) ===")
    probe_ages = [25, 35, 45, 55, 67, 75, 85, 95]
    age_idxs = [a - START_AGE for a in probe_ages]
    probe_quantity = {"alpha_s": "alpha_s_5d", "alpha_b": "alpha_b_5d", "cw": "cw_5d"}

    probe_rows = {}
    for k in grids:
        s = structured[k]
        n_c, n_sp, n_y = s["sizes"]
        z_med = median_z_index(s["n_z"])
        # bracket center index (Cholesky u = 0 corresponds to mid of [-n_stds, n_stds])
        c_mid = n_c // 2
        sp_mid = n_sp // 2
        y_mid = n_y // 2
        w_idx = int(np.argmin(np.abs(s["wgrid"] - 1.0)))
        for qname, arr_key in probe_quantity.items():
            vals = []
            for ai in age_idxs:
                v = float(s[arr_key][ai, z_med, c_mid, sp_mid, y_mid, w_idx])
                vals.append(v)
            probe_rows[(k, qname)] = vals

    # Print probe-point table
    for qname in ["alpha_s", "alpha_b", "cw"]:
        print(f"\n  -- {qname} --  (age | g7 g8 g9 g10 g11 | ref)")
        for i, age in enumerate(probe_ages):
            row = []
            for k in grids:
                row.append(f"{probe_rows[(k, qname)][i]:7.4f}")
            print(f"    age {age:>2}: " + "  ".join(row))

    # ------------------------------------------------------------------
    # 3. Sup-norm convergence vs reference
    # ------------------------------------------------------------------
    # Strategy: interpolate each coarse grid onto the reference state brackets
    # (cape, spr, y_1) and onto a common wealth grid (they already share the
    # same wealth grid). For the z axis (which differs between grids), we
    # restrict comparison to the median-z index in each grid, treated as the
    # same quantile.
    print("\n=== 3. Sup-norm vs reference (median z, ages 25-95, W in [0.1, 50] AWI) ===")
    # Restrict to a sensible wealth band: very low W (<0.1 AWI) has trivial
    # consumption corner and noisy ratios; very high W (>50 AWI) is outside
    # SCF support and rarely visited by the simulator.
    z_med_ref = median_z_index(ref["n_z"])
    w_ref = ref["wgrid"]
    w_mask = (w_ref >= 0.1) & (w_ref <= 50.0)
    age_mask = slice(25 - START_AGE, 95 - START_AGE + 1)
    ref_sw_med = ref["sw_5d"][age_mask, z_med_ref][..., w_mask]
    ref_bw_med = ref["bw_5d"][age_mask, z_med_ref][..., w_mask]
    ref_cw_med = ref["cw_5d"][age_mask, z_med_ref][..., w_mask]
    ref_as_med = ref["alpha_s_5d"][age_mask, z_med_ref][..., w_mask]

    for k in ["g7", "g8", "g9", "g10", "g11"]:
        s = structured[k]
        z_med = median_z_index(s["n_z"])
        sw = s["sw_5d"][age_mask, z_med][..., w_mask]
        bw = s["bw_5d"][age_mask, z_med][..., w_mask]
        cw = s["cw_5d"][age_mask, z_med][..., w_mask]
        a_s = s["alpha_s_5d"][age_mask, z_med][..., w_mask]
        for src_b, ref_b, ax in zip(s["brackets"], ref_brackets, [1, 2, 3]):
            sw = interp_axis(sw, axis=ax, src_pts=src_b, dst_pts=ref_b)
            bw = interp_axis(bw, axis=ax, src_pts=src_b, dst_pts=ref_b)
            cw = interp_axis(cw, axis=ax, src_pts=src_b, dst_pts=ref_b)
            a_s = interp_axis(a_s, axis=ax, src_pts=src_b, dst_pts=ref_b)
        # All same shape (A, 12,12,12, W)
        diff_sw = sw - ref_sw_med
        diff_bw = bw - ref_bw_med
        diff_cw = cw - ref_cw_med
        diff_as = a_s - ref_as_med  # already NaN-masked at fin~0
        d_sw = float(np.nanmax(np.abs(diff_sw)))
        d_bw = float(np.nanmax(np.abs(diff_bw)))
        d_cw = float(np.nanmax(np.abs(diff_cw)))
        d_as = float(np.nanmax(np.abs(diff_as)))
        m_sw = float(np.nanmean(np.abs(diff_sw)))
        m_bw = float(np.nanmean(np.abs(diff_bw)))
        m_cw = float(np.nanmean(np.abs(diff_cw)))
        m_as = float(np.nanmean(np.abs(diff_as)))
        ref_c_mean = float(np.nanmean(np.abs(ref_cw_med)))
        rel_c = d_cw / max(ref_c_mean, 1e-12)
        print(
            f"  {k:<3}: sup|dS/W|={d_sw:.4f} (mean {m_sw:.4f}) | "
            f"sup|dB/W|={d_bw:.4f} (mean {m_bw:.4f}) | "
            f"sup|dC/W|={d_cw:.4f} (mean {m_cw:.4f}, rel {rel_c*100:.2f}%) | "
            f"sup|d alpha_s|={d_as:.4f} (mean {m_as:.4f})"
        )

    # ------------------------------------------------------------------
    # 4. Cape sensitivity at age 35
    # ------------------------------------------------------------------
    # At fixed (z_med, spr_mid, y_mid, w near 1 AWI), regress alpha_s on cape.
    print("\n=== 4. Cape sensitivity at age 35 (probe @ z_med, spr_mid, y_mid, W=1.0 AWI) ===")
    print("    slope of S/W on physical cape (S/W is well-defined everywhere)")
    age35_idx = 35 - START_AGE
    for k in grids:
        s = structured[k]
        z_med = median_z_index(s["n_z"])
        n_c, n_sp, n_y = s["sizes"]
        sp_mid = n_sp // 2
        y_mid = n_y // 2
        w_idx = int(np.argmin(np.abs(s["wgrid"] - 1.0)))
        # Physical cape values across the cape axis at (sp_mid, y_mid)
        cape_phys = np.array([
            B[k]["sg"][ci * n_sp * n_y + sp_mid * n_y + y_mid, 0]
            for ci in range(n_c)
        ])
        sw_line = s["sw_5d"][age35_idx, z_med, :, sp_mid, y_mid, w_idx]
        A_ = np.vstack([cape_phys, np.ones_like(cape_phys)]).T
        slope_sw, _ = np.linalg.lstsq(A_, sw_line, rcond=None)[0]
        print(
            f"  {k:<3}: slope d(S/W)/d cape={slope_sw:+.4f} | "
            f"S/W @cape_min={sw_line[0]:.4f}, @cape_max={sw_line[-1]:.4f} | "
            f"cape phys [{cape_phys.min():.2f},{cape_phys.max():.2f}]"
        )

    # ------------------------------------------------------------------
    # 5. Aggregate L2 diff (age 45, median z)
    # ------------------------------------------------------------------
    print("\n=== 5. Relative L2 (age 45, median z, all states+wealths) ===")
    age45_idx = 45 - START_AGE
    ref_sw_45 = ref["sw_5d"][age45_idx, z_med_ref]
    ref_bw_45 = ref["bw_5d"][age45_idx, z_med_ref]
    ref_cw_45 = ref["cw_5d"][age45_idx, z_med_ref]
    for k in ["g7", "g8", "g9", "g10", "g11"]:
        s = structured[k]
        z_med = median_z_index(s["n_z"])
        sw = s["sw_5d"][age45_idx, z_med]
        bw = s["bw_5d"][age45_idx, z_med]
        cw = s["cw_5d"][age45_idx, z_med]
        for src_b, ref_b, ax in zip(s["brackets"], ref_brackets, [0, 1, 2]):
            sw = interp_axis(sw, axis=ax, src_pts=src_b, dst_pts=ref_b)
            bw = interp_axis(bw, axis=ax, src_pts=src_b, dst_pts=ref_b)
            cw = interp_axis(cw, axis=ax, src_pts=src_b, dst_pts=ref_b)
        def rel_l2(x, xref):
            num = float(np.sqrt(np.nansum((x - xref) ** 2)))
            den = float(np.sqrt(np.nansum(xref ** 2)))
            return num / max(den, 1e-12)
        rl2_s = rel_l2(sw, ref_sw_45)
        rl2_b = rel_l2(bw, ref_bw_45)
        rl2_c = rel_l2(cw, ref_cw_45)
        print(
            f"  {k:<3}: relL2(S/W)={rl2_s*100:.2f}%  "
            f"relL2(B/W)={rl2_b*100:.2f}%  "
            f"relL2(C/W)={rl2_c*100:.3f}%"
        )

    # ------------------------------------------------------------------
    # 6. Convergence trend: compare consecutive grids vs ref (rate-of-change)
    # ------------------------------------------------------------------
    print("\n=== 6. Step-to-step (g{n} -> g{n+1}) policy change in S/W, sup-norm ===")
    common_axis = np.linspace(-3.0, 3.0, 25)
    z_med_idx = {k: median_z_index(structured[k]["n_z"]) for k in grids}
    interp_sw = {}
    for k in grids:
        s = structured[k]
        z = z_med_idx[k]
        sw = s["sw_5d"][:, z]
        for src_b, ax in zip(s["brackets"], [1, 2, 3]):
            sw = interp_axis(sw, axis=ax, src_pts=src_b, dst_pts=common_axis)
        interp_sw[k] = sw
    seq = ["g7", "g8", "g9", "g10", "g11", "ref"]
    for i in range(len(seq) - 1):
        a, b = seq[i], seq[i + 1]
        d = float(np.nanmax(np.abs(interp_sw[a] - interp_sw[b])))
        m = float(np.nanmean(np.abs(interp_sw[a] - interp_sw[b])))
        print(f"  {a:<3} -> {b:<3}: sup|dS/W|={d:.4f}, mean={m:.4f}")

    print("\nDONE")


if __name__ == "__main__":
    main()
