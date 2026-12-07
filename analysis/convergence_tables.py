"""Thesis-grade convergence tables for the lifecycle model with portfolio choice.

Loads g7..g11 + (12,12,12) reference; produces six tables that together
demonstrate policy convergence. All deviations reported to p99.9; max
omitted to avoid being driven by corner-cell artifacts.

Comparison slab: median z, ages 25-95, W in [0.1, 50] AWI, interpolated
onto reference state brackets. Quantities reported as ratios to wealth
(S/W, B/W, C/W) — level policies that are well-defined everywhere on
this slab.
"""
from __future__ import annotations

import os
import sys
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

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
BUNDLES = [(tag, os.path.join(_ROOT, path)) for tag, path in BUNDLES]
START_AGE = 22


def interp_axis(arr, axis, src_pts, dst_pts):
    arr = np.asarray(arr); src_pts = np.asarray(src_pts); dst_pts = np.asarray(dst_pts)
    a = np.moveaxis(arr, axis, -1)
    flat = a.shape[:-1]
    af = a.reshape(-1, a.shape[-1])
    out = np.empty((af.shape[0], dst_pts.shape[0]), dtype=a.dtype)
    for i in range(af.shape[0]):
        out[i] = np.interp(dst_pts, src_pts, af[i])
    return np.moveaxis(out.reshape(*flat, dst_pts.shape[0]), -1, axis)


def reshape_policy(arr, sizes):
    A, Z, N, W = arr.shape
    nc, ns, ny = sizes
    assert nc * ns * ny == N
    return arr.reshape(A, Z, nc, ns, ny, W)


def median_z(n_z): return n_z // 2


def load_struct(name, path):
    C, S, B, diag, meta = load_policy_bundle(path)
    rc = meta["run_config"]; disc = rc["discretization_config"]
    vc = build_bundle_var_config(meta, path)
    Phi_full = np.asarray(vc["Phi"], dtype=float)
    z_bar = np.asarray(vc["z_bar"], dtype=float)
    Omega = np.asarray(vc["Omega"], dtype=float)
    idx = tuple(vc["state_indices"])
    Phi_ss = Phi_full[np.ix_(idx, idx)]; Sigma_ss = Omega[np.ix_(idx, idx)]
    mu = (np.eye(len(idx)) - Phi_ss) @ z_bar[list(idx)]
    n_stds = disc.get("state_n_stds") or 3.0
    if isinstance(n_stds, (list, tuple)): n_stds = list(n_stds)
    gi = build_state_grid(
        disc["state_grid_sizes"], mu, Phi_ss, Sigma_ss,
        n_stds=n_stds, mode=disc.get("state_grid_mode", "cholesky"))
    wgrid = np.load(os.path.join(path, "wealth_grid.npy"))
    sizes = tuple(int(s) for s in disc["state_grid_sizes"])
    n_z = int(disc["n_z"])
    Wb = wgrid.astype(np.float32)[None, None, None, :]
    C32 = C.astype(np.float32); S32 = S.astype(np.float32); B32 = B.astype(np.float32)
    sw = C32 * 0  # placeholder to keep dtype
    sw = S32 / np.maximum(Wb, np.float32(1e-8))
    bw = B32 / np.maximum(Wb, np.float32(1e-8))
    cw = C32 / np.maximum(Wb, np.float32(1e-8))
    n_nan = int(np.isnan(C).sum() + np.isnan(S).sum() + np.isnan(B).sum())
    n_inf = int(np.isinf(C).sum() + np.isinf(S).sum() + np.isinf(B).sum())
    return dict(
        name=name, sw=reshape_policy(sw, sizes), bw=reshape_policy(bw, sizes),
        cw=reshape_policy(cw, sizes), sizes=sizes, n_z=n_z, wgrid=wgrid,
        brackets=gi["state_bracket_grids"], sg=gi["state_grid"], diag=diag,
        n_nan=n_nan, n_inf=n_inf,
    )


def main():
    print("loading bundles ...")
    B = {name: load_struct(name, p) for name, p in BUNDLES}
    ref = B["ref"]; ref_b = ref["brackets"]; z_ref = median_z(ref["n_z"])
    w_ref = ref["wgrid"]
    w_mask = (w_ref >= 0.1) & (w_ref <= 50.0)
    age_slc = slice(25 - START_AGE, 95 - START_AGE + 1)
    grids_all = ["g7", "g8", "g9", "g10", "g11"]

    def slab(arr5d, brackets, n_z):
        z = median_z(n_z)
        a = arr5d[age_slc, z][..., w_mask]
        for src, ref_pts, ax in zip(brackets, ref_b, [1, 2, 3]):
            a = interp_axis(a, axis=ax, src_pts=src, dst_pts=ref_pts)
        return a

    print("interpolating slabs onto reference brackets ...")
    slabs = {}
    slabs["ref"] = dict(
        sw=ref["sw"][age_slc, z_ref][..., w_mask],
        bw=ref["bw"][age_slc, z_ref][..., w_mask],
        cw=ref["cw"][age_slc, z_ref][..., w_mask],
    )
    for k in grids_all:
        slabs[k] = dict(
            sw=slab(B[k]["sw"], B[k]["brackets"], B[k]["n_z"]),
            bw=slab(B[k]["bw"], B[k]["brackets"], B[k]["n_z"]),
            cw=slab(B[k]["cw"], B[k]["brackets"], B[k]["n_z"]),
        )

    # ==================================================================
    # T1: Solver sanity and cost
    # ==================================================================
    print("\n" + "=" * 84)
    print("T1: Solver sanity and cost")
    print("=" * 84)
    print(f"  {'grid':<5}{'sizes':<12}{'n_z':>4}{'cells':>10}{'wall_min':>10}"
          f"{'solved':>8}{'NaN':>5}{'Inf':>5}{'N_p50':>6}{'N_p99':>6}{'N_max':>6}"
          f"{'N_fails':>9}")
    for k in grids_all + ["ref"]:
        b = B[k]
        d = b["diag"]
        sz = b["sizes"]
        cells = sz[0]*sz[1]*sz[2] * b["n_z"]
        wall = float(d.get("wall_time_sec", float("nan"))) / 60.0
        mask = np.asarray(d.get("solved_age_mask"))
        solved = "yes" if (mask.size and bool(mask.all())) else "no"
        hist = d.get("newton_iter_histogram", {}) or {}
        p50 = hist.get("p50", -1); p99 = hist.get("p99", -1); pmax = hist.get("max", -1)
        nfail = int(d.get("total_newton_failures", 0))
        sizes_str = "x".join(str(s) for s in sz)
        print(f"  {k:<5}{sizes_str:<12}{b['n_z']:>4}{cells:>10,}{wall:>10.1f}"
              f"{solved:>8}{b['n_nan']:>5}{b['n_inf']:>5}{p50:>6}{p99:>6}{pmax:>6}"
              f"{nfail:>9,}")

    # ==================================================================
    # T2: Deviation quantiles vs reference, by quantity
    # ==================================================================
    print("\n" + "=" * 84)
    print("T2: Deviation quantiles |x_grid - x_ref|, level policies (median z,")
    print("    ages 25-95, W in [0.1,50] AWI, 7.48M cells on reference brackets)")
    print("=" * 84)
    refS = slabs["ref"]["sw"]; refB = slabs["ref"]["bw"]; refC = slabs["ref"]["cw"]
    for qname, refQ, key in [("S/W", refS, "sw"), ("B/W", refB, "bw"), ("C/W", refC, "cw")]:
        ref_typ = float(np.nanmedian(np.abs(refQ)))
        print(f"\n  -- {qname}  (typical |{qname}| in slab = {ref_typ:.3f}) --")
        print(f"  {'grid':<5}{'p50':>10}{'p90':>10}{'p95':>10}{'p99':>10}{'p99.9':>10}{'mean':>10}")
        for k in grids_all:
            d = np.abs(slabs[k][key] - refQ).ravel()
            d = d[np.isfinite(d)]
            q = np.quantile(d, [0.50, 0.90, 0.95, 0.99, 0.999])
            mn = float(np.mean(d))
            print(f"  {k:<5}{q[0]:>10.4f}{q[1]:>10.4f}{q[2]:>10.4f}{q[3]:>10.4f}"
                  f"{q[4]:>10.4f}{mn:>10.4f}")

    # ==================================================================
    # T3: Relative L2 (RMS) over full slab
    # ==================================================================
    print("\n" + "=" * 84)
    print("T3: Relative L2 over full slab, by quantity")
    print("    relL2 = sqrt(sum (x - x_ref)^2) / sqrt(sum x_ref^2)")
    print("=" * 84)
    print(f"  {'grid':<5}{'relL2(S/W)':>14}{'relL2(B/W)':>14}{'relL2(C/W)':>14}")
    for k in grids_all:
        rows = []
        for key, refQ in [("sw", refS), ("bw", refB), ("cw", refC)]:
            x = slabs[k][key]
            num = float(np.sqrt(np.nansum((x - refQ) ** 2)))
            den = float(np.sqrt(np.nansum(refQ ** 2)))
            rows.append(num / max(den, 1e-12))
        print(f"  {k:<5}{rows[0]*100:>13.3f}%{rows[1]*100:>13.3f}%{rows[2]*100:>13.3f}%")

    # ==================================================================
    # T4: Cape sensitivity (linear slope d(S/W)/d cape)
    # ==================================================================
    print("\n" + "=" * 84)
    print("T4: Cape sensitivity at age 35, W ~ 1.0 AWI, median z, mid spr/y")
    print("    Slope of S/W on physical cape; small range across grids = converged")
    print("=" * 84)
    print(f"  {'grid':<5}{'slope':>10}{'S/W @ cape_min':>17}{'S/W @ cape_max':>17}")
    age35 = 35 - START_AGE
    for k in grids_all + ["ref"]:
        b = B[k]
        n_c, n_sp, n_y = b["sizes"]
        sp = n_sp // 2; y = n_y // 2
        zmed = median_z(b["n_z"])
        wi = int(np.argmin(np.abs(b["wgrid"] - 1.0)))
        cape_phys = np.array([
            b["sg"][ci * n_sp * n_y + sp * n_y + y, 0] for ci in range(n_c)
        ])
        sw_line = b["sw"][age35, zmed, :, sp, y, wi]
        A_ = np.vstack([cape_phys, np.ones_like(cape_phys)]).T
        slope, _ = np.linalg.lstsq(A_, sw_line, rcond=None)[0]
        print(f"  {k:<5}{slope:>+10.4f}{sw_line[0]:>17.4f}{sw_line[-1]:>17.4f}")

    # ==================================================================
    # T5: Step-to-step convergence in S/W and C/W (consecutive grids)
    # ==================================================================
    print("\n" + "=" * 84)
    print("T5: Step-to-step policy change |x_{n+1} - x_n| on shared common axis")
    print("    (state interpolated onto 25-pt common axis per state dim)")
    print("=" * 84)
    common = np.linspace(-3.0, 3.0, 25)
    interp = {}
    for k in grids_all + ["ref"]:
        b = B[k]; z = median_z(b["n_z"])
        sw = b["sw"][age_slc, z][..., w_mask]
        cw = b["cw"][age_slc, z][..., w_mask]
        for src, ax in zip(b["brackets"], [1, 2, 3]):
            sw = interp_axis(sw, axis=ax, src_pts=src, dst_pts=common)
            cw = interp_axis(cw, axis=ax, src_pts=src, dst_pts=common)
        interp[k] = (sw, cw)
    seq = grids_all + ["ref"]
    print("\n  -- S/W --")
    print(f"  {'step':<11}{'p50':>10}{'p95':>10}{'p99':>10}{'p99.9':>10}{'mean':>10}")
    for i in range(len(seq) - 1):
        a, b_ = seq[i], seq[i + 1]
        d = np.abs(interp[a][0] - interp[b_][0]).ravel(); d = d[np.isfinite(d)]
        q = np.quantile(d, [0.50, 0.95, 0.99, 0.999]); mn = float(np.mean(d))
        print(f"  {a}->{b_:<6}{q[0]:>10.4f}{q[1]:>10.4f}{q[2]:>10.4f}{q[3]:>10.4f}{mn:>10.4f}")
    print("\n  -- C/W --")
    print(f"  {'step':<11}{'p50':>10}{'p95':>10}{'p99':>10}{'p99.9':>10}{'mean':>10}")
    for i in range(len(seq) - 1):
        a, b_ = seq[i], seq[i + 1]
        d = np.abs(interp[a][1] - interp[b_][1]).ravel(); d = d[np.isfinite(d)]
        q = np.quantile(d, [0.50, 0.95, 0.99, 0.999]); mn = float(np.mean(d))
        print(f"  {a}->{b_:<6}{q[0]:>10.4f}{q[1]:>10.4f}{q[2]:>10.4f}{q[3]:>10.4f}{mn:>10.4f}")

    # ==================================================================
    # T6: Age-stratified p99 of |C/W - ref| (uniform convergence)
    # ==================================================================
    print("\n" + "=" * 84)
    print("T6: Age-stratified p99 of |C/W - ref| (lifecycle uniformity)")
    print("=" * 84)
    buckets = [
        ("25-34 (working young)",  25, 34),
        ("35-49 (working mid)",    35, 49),
        ("50-66 (working late)",   50, 66),
        ("67-79 (early retire)",   67, 79),
        ("80-95 (late retire)",    80, 95),
    ]
    hdr = f"  {'age bucket':<26}" + "".join(f"{k:>10}" for k in grids_all)
    print(hdr)
    for label, a0, a1 in buckets:
        row = f"  {label:<26}"
        for k in grids_all:
            x = slabs[k]["cw"]; r = refC
            sl = slice(a0 - 25, a1 - 25 + 1)
            d = np.abs(x[sl] - r[sl]).ravel(); d = d[np.isfinite(d)]
            p99 = np.quantile(d, 0.99)
            row += f"{p99:>10.4f}"
        print(row)

    print("\nDONE")


if __name__ == "__main__":
    main()
