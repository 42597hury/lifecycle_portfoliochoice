"""
Plot policy(wealth) curves with one line per n_z, for the four ablation
bundles `system_i_grid7_nz<N>_calib1`. Holds (age, z, state) fixed and sweeps
wealth.

Slices shown by default:
  * three ages: early-working (30), mid-working (50), early-retirement (75)
  * z = 0 (interpolated to true mean income)
  * state = middle of the state grid

Panels: consumption, stock share alpha_s, bond share alpha_b, bill share
(1 - alpha_s - alpha_b).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.analysis.system_i_nz_convergence import (  # noqa: E402
    NZ_VALUES, REFERENCE_NZ, load_one,
)
from lifecycle.wealth_grid import load_wealth_grid_from_bundle  # noqa: E402


def slice_at_z(arr: np.ndarray, z_grid: np.ndarray, z_target: float, age: int,
               start_age: int, state_idx: int) -> np.ndarray:
    """Interp `arr` (shape (n_age, n_z, N_state, n_w)) at the given (age, z=z_target, state)
    and return a length-n_w vector."""
    age_idx = age - start_age
    slab = arr[age_idx, :, state_idx, :]                              # (n_z, n_w)
    return np.array([np.interp(z_target, z_grid, slab[:, w]) for w in range(slab.shape[1])])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundles-root", type=Path,
                        default=REPO / "saved_runs" / "ablations")
    parser.add_argument("--fig-dir", type=Path,
                        default=REPO / "docs" / "scans" / "figures")
    parser.add_argument("--ages", type=int, nargs="+", default=[30, 50, 75],
                        help="Ages at which to plot (one row per age)")
    parser.add_argument("--z-target", type=float, default=0.0,
                        help="z value at which to slice (linear-interp)")
    parser.add_argument("--state-idx", type=int, default=None,
                        help="state index (default: midpoint of the state grid)")
    parser.add_argument("--start-age", type=int, default=22)
    parser.add_argument("--linear-x", action="store_true",
                        help="plot wealth on linear x; default is log")
    args = parser.parse_args(argv)

    print(f"Loading bundles from: {args.bundles_root}", flush=True)
    bundles = {nz: load_one(args.bundles_root, nz) for nz in NZ_VALUES}

    # Wealth grid is identical across this sweep; load the authoritative bundle
    # grid (or exact legacy log1p fallback for older bundles).
    w_grid = load_wealth_grid_from_bundle(
        bundles[REFERENCE_NZ]["bundle"], bundles[REFERENCE_NZ]["metadata"]
    )
    n_state = int(bundles[REFERENCE_NZ]["C"].shape[2])
    state_idx = args.state_idx if args.state_idx is not None else n_state // 2
    print(f"  state_idx={state_idx}/{n_state}, z_target={args.z_target}, ages={args.ages}",
          flush=True)
    print(f"  wealth_grid: {w_grid.size} pts in [{w_grid[0]:.3f}, {w_grid[-1]:.3f}] AWI units"
          f" ($AWI_2019=$54.1k, so [${w_grid[0]*54.1:.1f}k, ${w_grid[-1]*54.1/1000:.2f}M])",
          flush=True)

    panels = ("consumption", "alpha_s", "alpha_b", "alpha_bill")
    panel_titles = {
        "consumption": "consumption c (AWI units)",
        "alpha_s": "stock share α_s",
        "alpha_b": "bond share α_b",
        "alpha_bill": "bill share 1 − α_s − α_b",
    }

    cmap = plt.get_cmap("viridis")
    nzs_sorted = sorted(bundles.keys())

    fig, axes = plt.subplots(len(args.ages), 4, figsize=(20, 4.4 * len(args.ages)),
                             sharex=True)
    if len(args.ages) == 1:
        axes = axes[None, :]

    for r, age in enumerate(args.ages):
        for c, panel in enumerate(panels):
            ax = axes[r, c]
            for i, nz in enumerate(nzs_sorted):
                b = bundles[nz]
                if panel == "consumption":
                    y = slice_at_z(b["C"], b["z_grid"], args.z_target, age,
                                   args.start_age, state_idx)
                elif panel == "alpha_s":
                    y = slice_at_z(b["S"], b["z_grid"], args.z_target, age,
                                   args.start_age, state_idx)
                elif panel == "alpha_b":
                    y = slice_at_z(b["B"], b["z_grid"], args.z_target, age,
                                   args.start_age, state_idx)
                elif panel == "alpha_bill":
                    y_s = slice_at_z(b["S"], b["z_grid"], args.z_target, age,
                                     args.start_age, state_idx)
                    y_b = slice_at_z(b["B"], b["z_grid"], args.z_target, age,
                                     args.start_age, state_idx)
                    y = 1.0 - y_s - y_b

                color = cmap(i / max(1, len(nzs_sorted) - 1))
                lw = 2.0 if nz == REFERENCE_NZ else 1.4
                ls = "-" if nz == REFERENCE_NZ else "--"
                ax.plot(w_grid, y, color=color, lw=lw, ls=ls, label=f"n_z={nz}")

            if not args.linear_x:
                ax.set_xscale("log")
            if c == 0:
                ax.set_ylabel(f"age {age}\n\n{panel_titles[panel]}")
            else:
                ax.set_ylabel(panel_titles[panel])
            if r == len(args.ages) - 1:
                ax.set_xlabel("wealth W (AWI units; $AWI=$54.1k)")
            ax.grid(True, alpha=0.3)
            if r == 0 and c == 0:
                ax.legend(loc="best", fontsize=8)
            ax.set_title(f"{panel_titles[panel]}  |  age={age}, z=0, state={state_idx}",
                         fontsize=10)

    fig.suptitle(
        "System I × n_z policy curves at z=0, state-grid midpoint  "
        f"(reference n_z={REFERENCE_NZ}, drawn solid; coarser n_z dashed)",
        fontsize=12,
    )
    fig.tight_layout()
    out = args.fig_dir / "policy_vs_wealth.png"
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"\nWrote {out}", flush=True)

    # Also produce a zoomed-in version showing only the typical-wealth band
    # (5-100 AWI = $270k-$5.4M). Same plot, x-limited.
    fig2, axes2 = plt.subplots(len(args.ages), 4, figsize=(20, 4.4 * len(args.ages)),
                                sharex=True)
    if len(args.ages) == 1:
        axes2 = axes2[None, :]
    for r, age in enumerate(args.ages):
        for c, panel in enumerate(panels):
            ax = axes2[r, c]
            for i, nz in enumerate(nzs_sorted):
                b = bundles[nz]
                if panel == "consumption":
                    y = slice_at_z(b["C"], b["z_grid"], args.z_target, age,
                                   args.start_age, state_idx)
                elif panel == "alpha_s":
                    y = slice_at_z(b["S"], b["z_grid"], args.z_target, age,
                                   args.start_age, state_idx)
                elif panel == "alpha_b":
                    y = slice_at_z(b["B"], b["z_grid"], args.z_target, age,
                                   args.start_age, state_idx)
                elif panel == "alpha_bill":
                    y_s = slice_at_z(b["S"], b["z_grid"], args.z_target, age,
                                     args.start_age, state_idx)
                    y_b = slice_at_z(b["B"], b["z_grid"], args.z_target, age,
                                     args.start_age, state_idx)
                    y = 1.0 - y_s - y_b
                color = cmap(i / max(1, len(nzs_sorted) - 1))
                lw = 2.0 if nz == REFERENCE_NZ else 1.4
                ls = "-" if nz == REFERENCE_NZ else "--"
                ax.plot(w_grid, y, color=color, lw=lw, ls=ls, label=f"n_z={nz}")
            ax.set_xlim(0.5, 100.0)
            if c == 0:
                ax.set_ylabel(f"age {age}\n\n{panel_titles[panel]}")
            else:
                ax.set_ylabel(panel_titles[panel])
            if r == len(args.ages) - 1:
                ax.set_xlabel("wealth W (AWI units, zoom 0.5–100)")
            ax.grid(True, alpha=0.3)
            if r == 0 and c == 0:
                ax.legend(loc="best", fontsize=8)
            ax.set_title(f"{panel_titles[panel]}  |  age={age}, z=0, state={state_idx}",
                         fontsize=10)
    fig2.suptitle("System I × n_z policy curves — zoomed to W ∈ [0.5, 100] AWI units",
                   fontsize=12)
    fig2.tight_layout()
    out2 = args.fig_dir / "policy_vs_wealth_zoom.png"
    fig2.savefig(out2, dpi=140)
    plt.close(fig2)
    print(f"Wrote {out2}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
