"""Investigate IH low-wealth behavior - is the constraint actually binding?"""
import os, json, numpy as np

ROOT = r"c:\Users\carlh\Projekt\thesisscripts_JAX"
INF = os.path.join(ROOT, "saved_runs", "inf_horizon")

# Shi theta=0.5 - check whole wealth range at center
p = os.path.join(INF, "test_inf_horizon_g10_ccv_nominal_theta050_wmin01_qr33")
npz = np.load(os.path.join(p, "policy_arrays.npz"))
wg = np.load(os.path.join(p, "wealth_grid.npy"))
C = npz["C_mat"]; S = npz["S_mat"]; B = npz["B_mat"]

# at center state, ratio c/W for all iw
c_curve = C[0, 555, :]
s_curve = S[0, 555, :]
b_curve = B[0, 555, :]
ratio = c_curve / wg
print(f"Shi-10 theta=0.50 center state: c/W summary")
print(f"  iw=0..5: c/W = {ratio[:6]}")
print(f"  iw=95..99: c/W = {ratio[95:]}")
print(f"  aS[0:5] = {s_curve[:5]}")
print(f"  aS[95:] = {s_curve[95:]}")
print(f"  aB[0:5] = {b_curve[:5]}")

# Now check if there's significant variation in alphas or consumption ratio across i_w
print(f"\nstd(aS across iw) at center: {s_curve.std():.5f}")
print(f"std(aB across iw) at center: {b_curve.std():.5f}")
print(f"std(c/W across iw) at center: {ratio.std():.5f}")

# What about across state cells at fixed iw=50?
s_states = S[0, :, 50]
b_states = B[0, :, 50]
c_states = C[0, :, 50]
print(f"\nAcross 1000 state cells at iw=50, theta=0.5 Shi:")
print(f"  aS: [{s_states.min():.3f}, {s_states.max():.3f}], median={np.median(s_states):.3f}")
print(f"  aB: [{b_states.min():.3f}, {b_states.max():.3f}], median={np.median(b_states):.3f}")
print(f"  C : [{c_states.min():.3f}, {c_states.max():.3f}], median={np.median(c_states):.3f}")

# Compare to AAA theta=0.5
p2 = os.path.join(INF, "test_inf_horizon_g10_ccv_nominal_aaa20_theta050_wmin01_qr33")
npz2 = np.load(os.path.join(p2, "policy_arrays.npz"))
C2 = npz2["C_mat"]; S2 = npz2["S_mat"]; B2 = npz2["B_mat"]
print(f"\nAAA-20 theta=0.50 across 1000 state cells at iw=50:")
print(f"  aS: [{S2[0,:,50].min():.3f}, {S2[0,:,50].max():.3f}], median={np.median(S2[0,:,50]):.3f}")
print(f"  aB: [{B2[0,:,50].min():.3f}, {B2[0,:,50].max():.3f}], median={np.median(B2[0,:,50]):.3f}")

# check sign of aB by state — is aB negative in many states?
print(f"\nFraction of states with aB<0 at iw=50:")
for tlabel, tarr in [("Shi-10 t=0.50", B[0,:,50]), ("AAA-20 t=0.50", B2[0,:,50])]:
    print(f"  {tlabel}: {(tarr < 0).mean()*100:.1f}%, mean aB={tarr.mean():.3f}")

# look at extreme states for theta=0.0 Shi to see term-premium effects
for theta_lbl, theta_k in [("000",0.0), ("050",0.5), ("100",1.0)]:
    p = os.path.join(INF, f"test_inf_horizon_g10_ccv_nominal_theta{theta_lbl}_wmin01_qr33")
    npz = np.load(os.path.join(p, "policy_arrays.npz"))
    B_ = npz["B_mat"][0,:,50]
    S_ = npz["S_mat"][0,:,50]
    print(f"\nShi theta={theta_k}: aB by-state at iw=50: range=[{B_.min():.3f}, {B_.max():.3f}], "
          f"frac<0={float((B_<0).mean()*100):.1f}%, |aB|>1 frac={float((np.abs(B_)>1).mean()*100):.1f}%")
    print(f"  aS by-state at iw=50: range=[{S_.min():.3f}, {S_.max():.3f}], "
          f"frac<0={float((S_<0).mean()*100):.1f}%, frac>1={float((S_>1).mean()*100):.1f}%")
