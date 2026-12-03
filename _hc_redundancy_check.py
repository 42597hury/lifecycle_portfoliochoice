"""Verify HC-redundancy claim: full vs IID bond-share gap by age at lambda=0,1."""
import sys
import numpy as np

BASE = 'c:/Users/carlh/Projekt/thesisscripts_JAX/saved_runs'
BUNDLES = {
    'full_l0': f'{BASE}/lifecycle_real_eh_lambda_0p0/policy_arrays.npz',
    'iid_l0':  f'{BASE}/lifecycle_iid_real_eh_lambda_0p0/policy_arrays.npz',
    'full_l1': f'{BASE}/lifecycle_real_eh_lambda_1p0/policy_arrays.npz',
    'iid_l1':  f'{BASE}/lifecycle_iid_real_eh_lambda_1p0/policy_arrays.npz',
}

START_AGE = 22
N_AGES = 78

def alpha_b_by_age_streaming(path):
    """Load .npz lazily, compute mean alpha_b per age. Keep memory small."""
    # np.load on .npz returns NpzFile; arrays load on access. But the file is
    # compressed npz so it must decompress entire arrays. To save RAM we read
    # one age-slice at a time via np.load + accessing per-slice via offsets.
    # Simplest: load S_mat and B_mat individually and process per-age slice.
    print(f'  loading {path} ...', flush=True)
    npz = np.load(path)
    S = npz['S_mat']  # (78, 20, 1728, 100), ~22 GB if f64. likely f32.
    B = npz['B_mat']
    print(f'    S dtype={S.dtype}, S shape={S.shape}, B dtype={B.dtype}', flush=True)
    out = np.empty(N_AGES, dtype=np.float64)
    for a in range(N_AGES):
        Sa = S[a]
        Ba = B[a]
        tot = Sa + Ba
        mask = tot > 1e-9
        ab = np.where(mask, Ba / np.where(mask, tot, 1.0), np.nan)
        out[a] = np.nanmean(ab)
        if a % 10 == 0:
            print(f'    age {a + START_AGE}: alpha_b_mean={out[a]:.4f}', flush=True)
    return out


def main():
    results = {}
    for name, path in BUNDLES.items():
        print(f'>>> processing {name}', flush=True)
        results[name] = alpha_b_by_age_streaming(path)
        # free memory
        import gc; gc.collect()

    # Save
    np.savez('c:/Users/carlh/Projekt/thesisscripts_JAX/_hc_redundancy_alpha_b.npz', **results)

    # Table
    ages_of_interest = [25, 35, 45, 55, 65, 67, 75, 85, 95]
    print()
    print('=' * 80)
    print(f'{"age":>4} | {"full_l0":>9} {"iid_l0":>9} {"gap_l0":>9} | {"full_l1":>9} {"iid_l1":>9} {"gap_l1":>9}')
    print('-' * 80)
    for a in ages_of_interest:
        idx = a - START_AGE
        f0 = results['full_l0'][idx]; i0 = results['iid_l0'][idx]
        f1 = results['full_l1'][idx]; i1 = results['iid_l1'][idx]
        print(f'{a:>4} | {f0:>9.4f} {i0:>9.4f} {f0 - i0:>+9.4f} | {f1:>9.4f} {i1:>9.4f} {f1 - i1:>+9.4f}', flush=True)

    print()
    print('Gap (full - iid) every 2 yrs, lam=0 and lam=1:')
    for a in range(22, 100, 2):
        idx = a - START_AGE
        g0 = results['full_l0'][idx] - results['iid_l0'][idx]
        g1 = results['full_l1'][idx] - results['iid_l1'][idx]
        print(f'  age {a:>2}: gap_l0={g0:+.4f}  gap_l1={g1:+.4f}', flush=True)


if __name__ == '__main__':
    main()
