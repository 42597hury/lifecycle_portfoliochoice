"""Review policy outputs for the App-C VAR sweep + partial lifecycle checkpoint."""
import json
import os
import numpy as np

ROOT = r"c:\Users\carlh\Projekt\thesisscripts_JAX\saved_runs"
INF = os.path.join(ROOT, "inf_horizon")
CHK = os.path.join(ROOT, "checkpoints")

THETAS = ["000", "025", "050", "075", "100"]
THETA_FLOAT = [0.00, 0.25, 0.50, 0.75, 1.00]
SHI_TMPL = "test_inf_horizon_g10_ccv_nominal_theta{t}_wmin01_qr33"
AAA_TMPL = "test_inf_horizon_g10_ccv_nominal_aaa20_theta{t}_wmin01_qr33"

CENTER_FLAT = 555  # i_cape=5, i_spr=5, i_y1=5
IW_CENTER = 50


def load_bundle(path):
    npz = np.load(os.path.join(path, "policy_arrays.npz"))
    with open(os.path.join(path, "metadata.json")) as f:
        meta = json.load(f)
    wg = np.load(os.path.join(path, "wealth_grid.npy"))
    return npz["C_mat"], npz["S_mat"], npz["B_mat"], meta, wg


def conv_summary(meta):
    d = meta["diagnostics_summary"]
    h = d["policy_supnorm_history"]["values"]
    nh = d["newton_iter_histogram"]
    final = d.get("final_stopping_supnorm", h[-1])
    n_iter = d.get("n_iter", len(h))
    wall = meta["run_config"].get("wall_time_seconds", float("nan"))
    return final, n_iter, wall, nh["p50"], nh["p95"], nh["p99"], nh["max"]


def family_table(tmpl, label):
    print(f"\n### {label} family — Task 1 (convergence + ranges)")
    print("| theta | stop | n_it | wall(s) | aS min | aS max | aB min | aB max | C min | C max | N p50/95/99/max |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    for t, tf in zip(THETAS, THETA_FLOAT):
        path = os.path.join(INF, tmpl.format(t=t))
        C, S, B, meta, wg = load_bundle(path)
        stop, n_it, wall, p50, p95, p99, mx = conv_summary(meta)
        print(f"| {tf:.2f} | {stop:.2e} | {n_it} | {wall:.1f} | {S.min():.3f} | {S.max():.3f} | "
              f"{B.min():.3f} | {B.max():.3f} | {C.min():.3f} | {C.max():.2f} | "
              f"{p50:.0f}/{p95:.0f}/{p99:.0f}/{mx} |")
        rows.append((tf, C, S, B, wg, meta))
    return rows


def center_traj(rows, label):
    print(f"\n### {label} — Task 2 center-cell trajectory (i_s=555, i_w=50)")
    print("| theta | W | C | aS | aB | bills = 1-aS-aB |")
    print("|---|---|---|---|---|---|")
    for tf, C, S, B, wg, meta in rows:
        c = float(C[0, CENTER_FLAT, IW_CENTER])
        s = float(S[0, CENTER_FLAT, IW_CENTER])
        b = float(B[0, CENTER_FLAT, IW_CENTER])
        w = float(wg[IW_CENTER])
        print(f"| {tf:.2f} | {w:.2f} | {c:.3f} | {s:.3f} | {b:.3f} | {1-s-b:.3f} |")


def wealth_curve(rows, label, theta_target=0.50):
    print(f"\n### {label} — Task 3 wealth-axis at theta={theta_target} center state (i_s=555)")
    print("| iw | W | aS | aB | C | c/W |")
    print("|---|---|---|---|---|---|")
    for tf, C, S, B, wg, meta in rows:
        if abs(tf - theta_target) > 1e-6:
            continue
        for iw in [0, 10, 25, 50, 75, 90, 99]:
            w = float(wg[iw])
            c = float(C[0, CENTER_FLAT, iw])
            s = float(S[0, CENTER_FLAT, iw])
            b = float(B[0, CENTER_FLAT, iw])
            print(f"| {iw} | {w:.3f} | {s:.3f} | {b:.3f} | {c:.4f} | {c/max(w,1e-9):.3f} |")
        # also find constrained corner
        for tf2, C2, S2, B2, wg2, m2 in rows:
            if abs(tf2 - theta_target) > 1e-6:
                continue
            # consumption == W (or W close to W) at corner
            c_all = C2[0, CENTER_FLAT, :]
            ratio = c_all / np.maximum(wg2, 1e-9)
            # iw where c/W < 0.99 is first interior
            interior_start = int(np.argmax(ratio < 0.99)) if (ratio < 0.99).any() else -1
            print(f"\nfirst interior iw (c/W<0.99): {interior_start}, W={wg2[interior_start]:.3f}, "
                  f"aS[corner_end]={float(S2[0,CENTER_FLAT,interior_start]):.3f}, "
                  f"aB[corner_end]={float(B2[0,CENTER_FLAT,interior_start]):.3f}")


def cross_family(rows_shi, rows_aaa):
    print("\n### Task 4 — Cross-family policy distance (AAA-20 vs Shi-10)")
    print("| theta | sup|dC| | sup|dS| | sup|dB| | center dC | center dS | center dB |")
    print("|---|---|---|---|---|---|---|")
    for (tf, Cs, Ss, Bs, _, _), (tf2, Ca, Sa, Ba, _, _) in zip(rows_shi, rows_aaa):
        dC = Ca - Cs; dS = Sa - Ss; dB = Ba - Bs
        cd = float(dC[0, CENTER_FLAT, IW_CENTER])
        sd = float(dS[0, CENTER_FLAT, IW_CENTER])
        bd = float(dB[0, CENTER_FLAT, IW_CENTER])
        print(f"| {tf:.2f} | {np.abs(dC).max():.3f} | {np.abs(dS).max():.3f} | "
              f"{np.abs(dB).max():.3f} | {cd:+.3f} | {sd:+.3f} | {bd:+.3f} |")
        # where does max occur?
        idx_S = np.unravel_index(np.abs(dS).argmax(), dS.shape)
        idx_B = np.unravel_index(np.abs(dB).argmax(), dB.shape)
        print(f"  sup|dS| at (z={idx_S[0]}, i_s={idx_S[1]}, i_w={idx_S[2]})  "
              f"sup|dB| at (z={idx_B[0]}, i_s={idx_B[1]}, i_w={idx_B[2]})")


def lifecycle_check():
    print("\n### Task 5 — Lifecycle partial checkpoint (g=12, n_z=30)")
    path = os.path.join(CHK, "jax_cholesky_grid12x12x12_nz30_partial_hdf42ba30")
    with open(os.path.join(path, "metadata.json")) as f:
        meta = json.load(f)
    npz = np.load(os.path.join(path, "policy_arrays.npz"))
    C, S, B = npz["C_mat"], npz["S_mat"], npz["B_mat"]
    wg = np.load(os.path.join(path, "wealth_grid.npy"))
    print(f"Shape (age,z,state,w) = {C.shape}")
    solved = meta["diagnostics_summary"]["solved_age_indices"]["values"]
    print(f"Solved age indices: {solved}")
    # g=12 ravel: i_cape=6, i_spr=6, i_y1=6 -> 6 + 12*6 + 144*6 = 942
    i_s = 6 + 12*6 + 144*6  # 942
    z = 15
    iw = 50
    print(f"\ni_s={i_s}, z={z}, i_w={iw}, W={wg[iw]:.3f}")
    print("| age_idx | age | C | aS | aB |")
    print("|---|---|---|---|---|")
    start_age = meta["run_config"]["base_config"]["start_age"] if "run_config" in meta else 22
    # checkpoint metadata structure: age 22+idx
    for a in solved:
        age = 22 + a
        c = float(C[a, z, i_s, iw]); s = float(S[a, z, i_s, iw]); b = float(B[a, z, i_s, iw])
        print(f"| {a} | {age} | {c:.4f} | {s:.3f} | {b:.3f} |")
    # also IH AAA-20 theta=0 at center
    path_ih = os.path.join(INF, AAA_TMPL.format(t="000"))
    Ci, Si, Bi, _, wgi = load_bundle(path_ih)
    print(f"\nIH AAA-20 theta=0 at i_s=555 (g=10 center), i_w=50, W={wgi[50]:.3f}:")
    print(f"  C={float(Ci[0,555,50]):.4f}, aS={float(Si[0,555,50]):.3f}, aB={float(Bi[0,555,50]):.3f}")


def detailed_pathology(rows, label, theta_target=0.50):
    """Check for non-monotone aS in W and check c/W at low wealth."""
    for tf, C, S, B, wg, meta in rows:
        if abs(tf - theta_target) > 1e-6:
            continue
        s_curve = S[0, CENTER_FLAT, :]
        b_curve = B[0, CENTER_FLAT, :]
        c_curve = C[0, CENTER_FLAT, :]
        # check monotonicity (sign changes in derivatives)
        ds = np.diff(s_curve); db = np.diff(b_curve); dc = np.diff(c_curve)
        sign_changes_s = int(((ds[:-1] * ds[1:]) < 0).sum())
        sign_changes_b = int(((db[:-1] * db[1:]) < 0).sum())
        print(f"\n{label} theta={tf} aS sign-changes={sign_changes_s}, aB sign-changes={sign_changes_b}")
        # implied bills share
        bills = 1.0 - s_curve - b_curve
        print(f"  bills share at iw=[0,10,25,50,75,90,99]: " + ", ".join(f"{float(bills[i]):+.3f}" for i in [0,10,25,50,75,90,99]))
        print(f"  C[iw=0]={float(c_curve[0]):.4f} vs W[0]={float(wg[0]):.4f} -> c/W={float(c_curve[0]/wg[0]):.3f}")


if __name__ == "__main__":
    rows_shi = family_table(SHI_TMPL, "Shi-10")
    rows_aaa = family_table(AAA_TMPL, "AAA-20")
    center_traj(rows_shi, "Shi-10")
    center_traj(rows_aaa, "AAA-20")
    wealth_curve(rows_shi, "Shi-10")
    wealth_curve(rows_aaa, "AAA-20")
    cross_family(rows_shi, rows_aaa)
    detailed_pathology(rows_shi, "Shi-10")
    detailed_pathology(rows_aaa, "AAA-20")
    lifecycle_check()
