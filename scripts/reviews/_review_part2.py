"""Task 5 — lifecycle partial checkpoint sanity, using recovered C/S/B arrays."""
import json, os
import numpy as np

ROOT = r"c:\Users\carlh\Projekt\thesisscripts_JAX"
CKPT = os.path.join(ROOT, "saved_runs", "checkpoints", "jax_cholesky_grid12x12x12_nz30_partial_hdf42ba30")

C = np.load(os.path.join(ROOT, "_ckpt_C.npy"), mmap_mode="r")
S = np.load(os.path.join(ROOT, "_ckpt_S.npy"), mmap_mode="r")
try:
    B = np.load(os.path.join(ROOT, "_ckpt_B.npy"), mmap_mode="r")
    have_B = True
except Exception as e:
    print(f"no B: {e}")
    B = None; have_B = False

wg = np.load(os.path.join(CKPT, "wealth_grid.npy"))
with open(os.path.join(CKPT, "metadata.json")) as f:
    meta = json.load(f)

solved = meta["diagnostics_summary"]["solved_age_indices"]["values"]
print("Solved age indices:", solved)
print("(start_age=22, so age = 22 + idx)")

# g=12 center: i_cape=6, i_spr=6, i_y1=6 -> 6 + 12*6 + 144*6 = 942
i_s = 942
z = 15
iw = 50
print(f"\nState slice: i_s={i_s} (i_cape=6,i_spr=6,i_y1=6), z={z}/{30}, iw={iw}, W={wg[iw]:.3f}\n")

print("| age_idx | age | C | aS | aB |")
print("|---|---|---|---|---|")
for a in solved:
    age = 22 + a
    c = float(C[a, z, i_s, iw])
    s = float(S[a, z, i_s, iw])
    if have_B and a < B.shape[0]:
        b = float(B[a, z, i_s, iw])
        bs = f"{b:.3f}"
    else:
        bs = "n/a"
    print(f"| {a} | {age} | {c:.4f} | {s:.3f} | {bs} |")

# Also IH AAA-20 theta=0 at center state
print("\nIH AAA-20 theta=0 reference (g=10, i_s=555, iw=50):")
inf = os.path.join(ROOT, "saved_runs", "inf_horizon", "test_inf_horizon_g10_ccv_nominal_aaa20_theta000_wmin01_qr33")
npz = np.load(os.path.join(inf, "policy_arrays.npz"))
wgi = np.load(os.path.join(inf, "wealth_grid.npy"))
Ci, Si, Bi = npz["C_mat"], npz["S_mat"], npz["B_mat"]
print(f"  W={wgi[50]:.3f}, C={float(Ci[0,555,50]):.4f}, aS={float(Si[0,555,50]):.3f}, aB={float(Bi[0,555,50]):.3f}")

# also smoothness across z dim for one of the ages
print("\nz-axis smoothness at age 95 (idx 73), i_s=942, iw=50:")
a = 73
zs = [0, 5, 10, 15, 20, 25, 29]
for zi in zs:
    print(f"  z={zi}: C={float(C[a,zi,i_s,iw]):.4f}, aS={float(S[a,zi,i_s,iw]):.3f}, aB={float(B[a,zi,i_s,iw]) if have_B and a < B.shape[0] else 'n/a'}")

# wealth-axis at age 95
print("\nWealth-axis at age 95 (idx 73), i_s=942, z=15:")
a = 73
print("| iw | W | C | aS | aB |")
for iwi in [0, 10, 25, 50, 75, 90, 99]:
    bv = f"{float(B[a,15,i_s,iwi]):.3f}" if (have_B and a < B.shape[0]) else "n/a"
    print(f"| {iwi} | {wgi[iwi] if False else wg[iwi]:.3f} | {float(C[a,15,i_s,iwi]):.4f} | {float(S[a,15,i_s,iwi]):.3f} | {bv} |")
