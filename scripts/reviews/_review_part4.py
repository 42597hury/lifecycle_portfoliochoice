"""Get B_mat values for lifecycle index 70 (age 92), plus more detail."""
import os, numpy as np
ROOT = r"c:\Users\carlh\Projekt\thesisscripts_JAX"
B = np.load(os.path.join(ROOT, "_ckpt_B.npy"), mmap_mode="r")
C = np.load(os.path.join(ROOT, "_ckpt_C.npy"), mmap_mode="r")
S = np.load(os.path.join(ROOT, "_ckpt_S.npy"), mmap_mode="r")
print("B shape:", B.shape)
# Confirm B for age idx 70 (age 92)
a = 70
i_s = 942; z = 15; iw = 50
print(f"age={22+a}: C={C[a,z,i_s,iw]:.4f}, aS={S[a,z,i_s,iw]:.3f}, aB={B[a,z,i_s,iw]:.3f}")
# But note: per-age data on disk is written contiguously; on-disk index 70 might not be metadata's "first solved" index
# In fact, partial reads show the first 70 ages on disk are full of zeros (not solved). Let me check.
print("Sample of C at unsolved age idx 0:", C[0, z, i_s, iw], "S:", S[0, z, i_s, iw])
print("Sample of C at unsolved age idx 50:", C[50, z, i_s, iw], "S:", S[50, z, i_s, iw])
print("Sample of C at solved age idx 70:", C[70, z, i_s, iw], "S:", S[70, z, i_s, iw])
# So solved ages are 70..77 in array, all others zero. Confirmed.

# B values for age 70 across z dim
print(f"\nAge 92 (idx 70), i_s=942, iw=50 — across z:")
for zi in [0, 5, 10, 15, 20, 25, 29]:
    print(f"  z={zi}: C={C[a,zi,i_s,iw]:.4f}, aS={S[a,zi,i_s,iw]:.3f}, aB={B[a,zi,i_s,iw]:.3f}")

# wealth axis at age 92, z=15
print(f"\nAge 92 (idx 70), i_s=942, z=15 — wealth axis:")
import json
with open(os.path.join(ROOT, "saved_runs", "checkpoints", "jax_cholesky_grid12x12x12_nz30_partial_hdf42ba30", "metadata.json")) as f:
    meta = json.load(f)
wg = np.load(os.path.join(ROOT, "saved_runs", "checkpoints", "jax_cholesky_grid12x12x12_nz30_partial_hdf42ba30", "wealth_grid.npy"))
for iwi in [0, 10, 25, 50, 75, 90, 99]:
    print(f"  iw={iwi:3d}, W={wg[iwi]:.4f}: C={C[a,15,i_s,iwi]:.4f}, aS={S[a,15,i_s,iwi]:.3f}, aB={B[a,15,i_s,iwi]:.3f}")
