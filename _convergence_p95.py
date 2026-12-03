"""p95/p99/max policy deviations vs (12,12,12) reference.

Mirrors section 3 of _convergence_analysis.py but reports tail quantiles of
|x - x_ref| instead of just the raw sup-norm, so we can see whether the
22+ sup-norm numbers are a thin tail or a real chunk of the domain.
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

START_AGE = 22


def interp_axis(arr, axis, src_pts, dst_pts):
    arr = np.asarray(arr)
    src_pts = np.asarray(src_pts)
    dst_pts = np.asarray(dst_pts)
    a = np.moveaxis(arr, axis, -1)
    flat_shape = a.shape[:-1]
    a_flat = a.reshape(-1, a.shape[-1])
    out = np.empty((a_flat.shape[0], dst_pts.shape[0]), dtype=a.dtype)
    for i in range(a_flat.shape[0]):
        out[i] = np.interp(dst_pts, src_pts, a_flat[i])
    out = out.reshape(*flat_shape, dst_pts.shape[0])
    return np.moveaxis(out, -1, axis)


def reshape_policy(arr, sizes):
    A, Z, N, W = arr.shape
    nc, ns, ny = sizes
    assert nc * ns * ny == N
    return arr.reshape(A, Z, nc, ns, ny, W)


def median_z_index(n_z):
    return n_z // 2


def load_struct(path):
    C, S, B, diag, meta = load_policy_bundle(path)
    rc = meta["run_config"]
    disc = rc["discretization_config"]
    vc = build_bundle_var_config(meta, path)
    Phi_full = np.asarray(vc["Phi"], dtype=float)
    z_bar = np.asarray(vc["z_bar"], dtype=float)
    Omega = np.asarray(vc["Omega"], dtype=float)
    state_idx = tuple(vc["state_indices"])
    Phi_ss = Phi_full[np.ix_(state_idx, state_idx)]
    Sigma_ss = Omega[np.ix_(state_idx, state_idx)]
    z_state = z_bar[list(state_idx)]
    mu = (np.eye(len(state_idx)) - Phi_ss) @ z_state
    n_stds = disc.get("state_n_stds") or 3.0
    if isinstance(n_stds, (list, tuple)):
        n_stds = list(n_stds)
    gi = build_state_grid(
        disc["state_grid_sizes"], mu, Phi_ss, Sigma_ss,
        n_stds=n_stds, mode=disc.get("state_grid_mode", "cholesky"),
    )
    wgrid = np.load(os.path.join(path, "wealth_grid.npy"))
    sizes = tuple(int(s) for s in disc["state_grid_sizes"])
    n_z = int(disc["n_z"])
    C32 = C.astype(np.float32, copy=False)
    S32 = S.astype(np.float32, copy=False)
    B32 = B.astype(np.float32, copy=False)
    Wb = wgrid.astype(np.float32)[None, None, None, :]
    sw = S32 / np.maximum(Wb, np.float32(1e-8))
    bw = B32 / np.maximum(Wb, np.float32(1e-8))
    cw = C32 / np.maximum(Wb, np.float32(1e-8))
    fin = S32 + B32
    bad = np.abs(fin) < (np.float32(0.01) * np.maximum(np.abs(Wb), np.float32(1e-6)))
    safe = np.where(bad, np.float32(np.nan), fin)
    alpha_s = (S32 / safe).astype(np.float32)
    return dict(
        sw_5d=reshape_policy(sw, sizes),
        bw_5d=reshape_policy(bw, sizes),
        cw_5d=reshape_policy(cw, sizes),
        alpha_s_5d=reshape_policy(alpha_s, sizes),
        sizes=sizes,
        n_z=n_z,
        wgrid=wgrid,
        brackets=gi["state_bracket_grids"],
    )


def main():
    print("loading bundles ...")
    S = {name: load_struct(p) for name, p in BUNDLES}
    ref = S["ref"]
    ref_b = ref["brackets"]
    z_ref = median_z_index(ref["n_z"])
    w_ref = ref["wgrid"]
    w_mask = (w_ref >= 0.1) & (w_ref <= 50.0)
    age_slc = slice(25 - START_AGE, 95 - START_AGE + 1)

    def slab(s5d, b, n_z):
        z = median_z_index(n_z)
        a = s5d[age_slc, z][..., w_mask]
        for src, ref_pts, ax in zip(b, ref_b, [1, 2, 3]):
            a = interp_axis(a, axis=ax, src_pts=src, dst_pts=ref_pts)
        return a

    ref_sw = ref["sw_5d"][age_slc, z_ref][..., w_mask]
    ref_bw = ref["bw_5d"][age_slc, z_ref][..., w_mask]
    ref_cw = ref["cw_5d"][age_slc, z_ref][..., w_mask]
    ref_as = ref["alpha_s_5d"][age_slc, z_ref][..., w_mask]

    print(
        "\n=== Deviation quantiles vs ref (median z, ages 25-95, "
        "W in [0.1, 50] AWI, on ref state brackets) ==="
    )
    print(
        f"  N cells in slab = {ref_sw.size:,} "
        f"(ages={ref_sw.shape[0]}, state={np.prod(ref_sw.shape[1:-1])}, "
        f"W={ref_sw.shape[-1]})"
    )

    header = (
        f"  {'grid':<4}  {'qty':<8}  "
        f"{'p50':>8}  {'p90':>8}  {'p95':>8}  {'p99':>8}  "
        f"{'p99.9':>8}  {'max':>8}  {'mean':>8}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))

    for k in ["g7", "g8", "g9", "g10", "g11"]:
        s = S[k]
        sw = slab(s["sw_5d"], s["brackets"], s["n_z"])
        bw = slab(s["bw_5d"], s["brackets"], s["n_z"])
        cw = slab(s["cw_5d"], s["brackets"], s["n_z"])
        a_s = slab(s["alpha_s_5d"], s["brackets"], s["n_z"])

        for qname, x, xref in [
            ("S/W", sw, ref_sw),
            ("B/W", bw, ref_bw),
            ("C/W", cw, ref_cw),
            ("alpha_s", a_s, ref_as),
        ]:
            d = np.abs(x - xref).ravel()
            d = d[np.isfinite(d)]
            qs = np.quantile(d, [0.50, 0.90, 0.95, 0.99, 0.999])
            mx = float(np.max(d))
            mn = float(np.mean(d))
            print(
                f"  {k:<4}  {qname:<8}  "
                f"{qs[0]:>8.4f}  {qs[1]:>8.4f}  {qs[2]:>8.4f}  "
                f"{qs[3]:>8.4f}  {qs[4]:>8.4f}  {mx:>8.4f}  {mn:>8.4f}"
            )
        print()

    print("DONE")


if __name__ == "__main__":
    main()
