"""CV2001 analytical portfolio decomposition at lambda=0 and lambda=1.

Estimates restricted VAR(1) on each dataset, then computes:
  myopic  = (1/gamma) Sigma_rr^{-1} (mu_r + 0.5 diag(Sigma_rr))
  hedge   = (1 - 1/gamma) Sigma_rr^{-1} Lambda
  total   = myopic + hedge

where Lambda comes from CV2001 log-utility-style closed form:
  Lambda ~= Sigma_rz Phi_ss^T (I - rho * Phi_ss)^{-1} z_t,
evaluated at z = 0 (ergodic mean) using the unconditional E_t[r^e] term
plus the hedging matrix H = Sigma_rz Phi_ss^T (I - rho Phi_ss)^{-1}.

Returns: (xr, xb) -> excess returns on stock and bond.
States: (cape, spr, y_1).
"""
import numpy as np
import pandas as pd

GAMMA = 5.0
BETA = 0.96
RHO = BETA  # CV2001 log-utility approximation uses rho ~ beta


def estimate_restricted_var(csv_path):
    cols = ["cape", "spr", "y_1", "xr", "xb"]
    state_idx = np.array([0, 1, 2])  # cape, spr, y_1
    ret_idx = np.array([3, 4])       # xr, xb

    df = pd.read_csv(csv_path)
    data = df[cols].dropna().astype(float).to_numpy()
    T, n = data.shape
    z_bar = data.mean(axis=0)
    Z = data - z_bar
    Y = Z[1:, :]
    X = Z[:-1, :][:, state_idx]  # restricted: only lagged state cols
    # OLS
    coeffs, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)  # (3, 5)
    Phi = np.zeros((n, n))
    for k, j in enumerate(state_idx):
        Phi[:, j] = coeffs[k, :]
    Y_hat = X @ coeffs
    resid = Y - Y_hat
    Omega = (resid.T @ resid) / (Y.shape[0] - X.shape[1])

    return {
        "z_bar": z_bar,
        "Phi": Phi,
        "Omega": Omega,
        "state_idx": state_idx,
        "ret_idx": ret_idx,
        "cols": cols,
        "T": T,
    }


def cv_decomposition(var, gamma=GAMMA, rho=RHO, label=""):
    z_bar = var["z_bar"]
    Phi = var["Phi"]
    Omega = var["Omega"]
    s_idx = var["state_idx"]
    r_idx = var["ret_idx"]

    # Block partitions
    Phi_ss = Phi[np.ix_(s_idx, s_idx)]              # (3,3): state -> state
    Phi_rs = Phi[np.ix_(r_idx, s_idx)]              # (2,3): state -> returns
    Sigma_rr = Omega[np.ix_(r_idx, r_idx)]          # (2,2)
    Sigma_rs = Omega[np.ix_(r_idx, s_idx)]          # (2,3)
    Sigma_ss = Omega[np.ix_(s_idx, s_idx)]          # (3,3)

    mu_r = z_bar[r_idx]                             # unconditional means of (xr, xb)

    # Jensen-corrected expected excess simple returns
    diag_sig = np.diag(Sigma_rr)
    mu_r_jensen = mu_r + 0.5 * diag_sig

    Sigma_rr_inv = np.linalg.inv(Sigma_rr)

    # 1) Myopic at ergodic mean (z = z_bar so E_t[r^e] = mu_r)
    alpha_myopic = (1.0 / gamma) * Sigma_rr_inv @ mu_r_jensen

    # 2) Hedging matrix H = Sigma_rs * Phi_ss^T * (I - rho*Phi_ss)^{-1}
    I3 = np.eye(3)
    H = Sigma_rs @ Phi_ss.T @ np.linalg.inv(I3 - rho * Phi_ss)
    # At z=0 (deviation from mean), hedging demand for the level z=z_bar is just zero shift
    # because CV2001's H z_t represents deviations from ergodic mean. At z=z_bar, the
    # *level* of expected future returns is just mu_r; the H z_t term vanishes at z=0
    # (deviation). However the hedging demand also picks up an unconditional constant
    # via the recursion's constant terms — but in the log-utility/CV closed form, the
    # unconditional hedging demand at the ergodic mean is (1 - 1/gamma) Sigma_rr^{-1}
    # times Sigma_rz Phi_ss^T (I-rho Phi_ss)^{-1} times E[z_t] in deviation = 0.
    # The H z_t term DOES enter when we evaluate at a specific z_t; here we want the
    # ergodic average, which is also 0.
    #
    # But Campbell & Viceira's "average" hedging demand uses the matrix H to capture
    # how state shocks covary with future expected returns. The hedging demand for
    # the AVERAGE agent (z=0 in deviations) is technically 0 from the linear term.
    # The right "average" comparison is to evaluate alpha at z=z_bar (which has
    # E_t[r^e] = mu_r) and average over z; but since alpha is linear in z, the
    # average equals alpha(z_bar).
    #
    # So at the ergodic mean the hedging demand is 0 by construction unless we also
    # include a constant term. The MEANINGFUL CV2001 comparison is how alpha changes
    # with state - and the *magnitude* of state-driven hedging variation, captured by
    # the row norm of H. We report H itself as the hedging-loading matrix.

    alpha_hedge_at_mean = np.zeros(2)  # hedging term is H @ z (deviation), = 0 at z_bar

    alpha_total_at_mean = alpha_myopic + alpha_hedge_at_mean

    return {
        "label": label,
        "mu_r": mu_r,
        "mu_r_jensen": mu_r_jensen,
        "Sigma_rr": Sigma_rr,
        "Sigma_rs": Sigma_rs,
        "Phi_ss": Phi_ss,
        "Phi_rs": Phi_rs,
        "H": H,
        "alpha_myopic": alpha_myopic,
        "alpha_hedge_at_mean": alpha_hedge_at_mean,
        "alpha_total_at_mean": alpha_total_at_mean,
        "Sigma_rr_inv": Sigma_rr_inv,
    }


def hedging_at_state(decomp, z_dev):
    """Evaluate hedging demand at a specific state deviation z_dev from z_bar."""
    H = decomp["H"]
    Sigma_rr_inv = decomp["Sigma_rr_inv"]
    return (1.0 - 1.0 / GAMMA) * Sigma_rr_inv @ H @ z_dev


def main():
    base = r"c:\Users\carlh\Projekt\thesisscripts_JAX\data\real_eh_lambda_scaling"
    paths = {
        "lambda=0": rf"{base}\var_dataset_lambda_0p00.csv",
        "lambda=1": rf"{base}\var_dataset_lambda_1p00.csv",
    }

    np.set_printoptions(precision=4, suppress=True, linewidth=140)

    decomps = {}
    for lbl, p in paths.items():
        var = estimate_restricted_var(p)
        d = cv_decomposition(var, label=lbl)
        decomps[lbl] = d

        print(f"\n{'='*70}\n{lbl}\n{'='*70}")
        print(f"mu_r (xr,xb): {d['mu_r']}")
        print(f"mu_r + 0.5 diag(Sigma_rr): {d['mu_r_jensen']}")
        print(f"Sigma_rr:\n{d['Sigma_rr']}")
        print(f"Sigma_rs (rows=xr,xb; cols=cape,spr,y_1):\n{d['Sigma_rs']}")
        print(f"Phi_ss:\n{d['Phi_ss']}")
        print(f"H = Sigma_rs Phi_ss^T (I-rho Phi_ss)^-1 (rows=xr,xb; cols=cape,spr,y_1):\n{d['H']}")
        print(f"\nalpha_myopic (xr, xb) = (1/gamma) Sigma_rr^-1 (mu_r + 0.5 var):")
        print(f"  alpha_s = {d['alpha_myopic'][0]:.4f}  alpha_b = {d['alpha_myopic'][1]:.4f}")
        print(f"alpha_hedge at z=z_bar (deviation 0): {d['alpha_hedge_at_mean']}")
        print(f"alpha_total at z_bar: stock={d['alpha_total_at_mean'][0]:.4f} "
              f"bond={d['alpha_total_at_mean'][1]:.4f}")

    # Compare swings
    print(f"\n{'='*70}\nSWING ANALYSIS (lambda=1 minus lambda=0)\n{'='*70}")
    d0 = decomps["lambda=0"]
    d1 = decomps["lambda=1"]

    delta_myopic = d1["alpha_myopic"] - d0["alpha_myopic"]
    print(f"Myopic swing (xr, xb): {delta_myopic}")
    print(f"  Stock myopic swing: {delta_myopic[0]*100:+.2f} pp")
    print(f"  Bond  myopic swing: {delta_myopic[1]*100:+.2f} pp")

    # Hedging "magnitude" — Frobenius norm of (1-1/gamma) Sigma_rr^-1 H
    factor = 1.0 - 1.0 / GAMMA
    Hloading0 = factor * d0["Sigma_rr_inv"] @ d0["H"]
    Hloading1 = factor * d1["Sigma_rr_inv"] @ d1["H"]
    print(f"\nHedging loading matrix (1-1/gamma) Sigma_rr^-1 H, lambda=0:")
    print(f"  (rows=stock,bond; cols=cape,spr,y_1):\n{Hloading0}")
    print(f"Hedging loading matrix, lambda=1:")
    print(f"{Hloading1}")
    print(f"\nDelta in hedging loading (lambda=1 - lambda=0):")
    print(f"{Hloading1 - Hloading0}")

    # Evaluate hedging demand at +1 stdev shocks in each state, both lambdas
    # to get a sense of magnitude
    print(f"\n{'='*70}\nHedging demand at +1 stationary-stdev shocks (each state)\n{'='*70}")

    for lbl, d in decomps.items():
        # Compute stationary variance of state under Phi_ss
        Phi_ss = d["Phi_ss"]
        # Sigma_ss = Omega[state,state] — need to recover from var dict.
        # Recompute via main estimator:
        pass

    # Get state stationary stdevs from raw data sample
    for lbl, p in paths.items():
        df = pd.read_csv(p)
        sample_std = df[["cape", "spr", "y_1"]].std().to_numpy()
        d = decomps[lbl]
        print(f"\n{lbl}: sample stdev (cape, spr, y_1) = {sample_std}")
        for k, sname in enumerate(["cape", "spr", "y_1"]):
            z_dev = np.zeros(3)
            z_dev[k] = sample_std[k]
            h = hedging_at_state(d, z_dev)
            print(f"  +1 sd shock to {sname}: hedging (stock, bond) = "
                  f"({h[0]*100:+.2f}pp, {h[1]*100:+.2f}pp)")

    # CV-rationalization: bond swing at z=z_bar
    bond_myopic_swing_pp = (d1["alpha_myopic"][1] - d0["alpha_myopic"][1]) * 100
    stock_myopic_swing_pp = (d1["alpha_myopic"][0] - d0["alpha_myopic"][0]) * 100
    print(f"\n{'='*70}\nCOMPARISON TO LIFECYCLE RESULTS\n{'='*70}")
    print(f"CV myopic bond  swing (lambda 0 -> 1) at z_bar: {bond_myopic_swing_pp:+.2f} pp")
    print(f"CV myopic stock swing (lambda 0 -> 1) at z_bar: {stock_myopic_swing_pp:+.2f} pp")
    print(f"Lifecycle IID bond swing:           +24.00 pp (32 -> 57)")
    print(f"Lifecycle full bond swing:          +66.00 pp (9 -> 75)")
    print(f"Implied hedging-attributed gap:     +42.00 pp")

    # Diff in hedging matrix magnitudes — does H change enough to account for +42pp?
    # Compute "max hedging swing" by feeding +/- 2 sd of state into hedging term
    # and seeing the bond row magnitude change.
    print()
    for lbl, d in decomps.items():
        Hload = factor * d["Sigma_rr_inv"] @ d["H"]
        # Row 1 = bond loading on (cape, spr, y_1)
        bond_row = Hload[1, :]
        df = pd.read_csv(paths[lbl])
        sample_std = df[["cape", "spr", "y_1"]].std().to_numpy()
        # Range = 2 sd swing in each state, summed in abs to get a "reach"
        bond_reach = float(np.sum(np.abs(bond_row) * 2 * sample_std))
        print(f"{lbl}: bond hedging row = {bond_row}, "
              f"2-sd reach across states = {bond_reach*100:.2f} pp")


if __name__ == "__main__":
    main()
