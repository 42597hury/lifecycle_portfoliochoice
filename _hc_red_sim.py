"""Simulate alpha_b across four bundles to verify HC-redundancy claim."""
import os, sys, time, pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from lifecycle.policy_io import load_policy_bundle
from lifecycle.precompute import build_model, build_precompute
from lifecycle.wealth_grid import disc_config_with_bundle_wealth_grid
from lifecycle.simulation import simulate_lifecycle
from verify._diag_helpers import build_bundle_var_config
from lifecycle.model import DiscretizationConfig, SolverConfig

BUNDLES = {
    'full_l0': ROOT / 'saved_runs' / 'lifecycle_real_eh_lambda_0p0',
    'iid_l0':  ROOT / 'saved_runs' / 'lifecycle_iid_real_eh_lambda_0p0',
    'full_l1': ROOT / 'saved_runs' / 'lifecycle_real_eh_lambda_1p0',
    'iid_l1':  ROOT / 'saved_runs' / 'lifecycle_iid_real_eh_lambda_1p0',
}
N_SIM = 10_000
SEED  = 42
CACHE_DIR = ROOT / 'figures' / 'out'

def _cache_path(name, bundle_dir):
    return CACHE_DIR / f'_pyramid_sim_{bundle_dir.name}_N{N_SIM}_s{SEED}.npz'

def _load_cached(path):
    d = np.load(path, allow_pickle=False)
    return {
        'alive':   d['alive'].astype(bool),
        'alpha_s': d['alpha_s'],
        'alpha_b': d['alpha_b'],
        'alpha_bill': d['alpha_bill'],
        'ages':    d['ages'],
        'start_age': int(d['start_age']),
        'retire_age': int(d['retire_age']),
    }

def _simulate(bundle_dir):
    print(f'  Loading bundle {bundle_dir.name} ...', flush=True)
    C, S, B, diag, meta = load_policy_bundle(bundle_dir)

    run_config = meta['run_config']
    base_config = run_config['base_config']
    disc_dict   = run_config['discretization_config']

    disc = DiscretizationConfig(
        n_wealth=int(disc_dict['n_wealth']),
        wealth_min=float(disc_dict['wealth_min']),
        wealth_max=float(disc_dict['wealth_max']),
        n_savings=int(disc_dict['n_savings']),
        state_grid_sizes=tuple(disc_dict['state_grid_sizes']),
        state_grid_mode=disc_dict['state_grid_mode'],
        state_n_stds=tuple(disc_dict['state_n_stds']),
        n_z=int(disc_dict['n_z']),
        n_stds=float(disc_dict['n_stds']),
        n_eps_nodes=int(disc_dict['n_eps_nodes']),
        n_eta_nodes=int(disc_dict['n_eta_nodes']),
        n_ret_nodes_1d=tuple(disc_dict['n_ret_nodes_1d']),
        ret_lobatto_Z=disc_dict.get('ret_lobatto_Z'),
        n_state_quad_nodes=tuple(disc_dict['n_state_quad_nodes']),
        state_lobatto_Z=disc_dict.get('state_lobatto_Z'),
    )
    disc = disc_config_with_bundle_wealth_grid(disc, bundle_dir, meta)

    var_config = build_bundle_var_config(meta, bundle_dir)
    model = build_model(base_config, var_config, verbose=False)
    pc = build_precompute(model, disc, verbose=False)

    print(f'  Simulating {N_SIM:,} agents ...', flush=True)
    t0 = time.time()
    sim = simulate_lifecycle(
        C, S, B, pc, model,
        n_simulations=N_SIM,
        initial_wealth=0.1,
        initial_z='stationary',
        initial_state='median',
        seed=SEED,
        wealth_dynamics_spec='ccv_log',
        verbose=False,
    )
    print(f'  Sim wall: {time.time()-t0:.1f}s', flush=True)
    ages = np.asarray(pc.ages)
    out = {
        'alive':   sim['alive'].astype(bool),
        'alpha_s': sim['alpha_s'],
        'alpha_b': sim['alpha_b'],
        'alpha_bill': sim['alpha_bill'],
        'ages':    ages,
        'start_age': int(model.start_age),
        'retire_age': int(model.retire_age),
    }
    # Cache it
    cp = _cache_path(None, bundle_dir)
    cp.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cp,
             alive=out['alive'], alpha_s=out['alpha_s'], alpha_b=out['alpha_b'],
             alpha_bill=out['alpha_bill'], ages=ages,
             start_age=out['start_age'], retire_age=out['retire_age'],
             # we don't save x/income/c — small extra not needed
             x=np.zeros_like(out['alpha_s']),
             income=np.zeros_like(out['alpha_s']),
             c=np.zeros_like(out['alpha_s']),
             )
    return out

def _get_sim(name, bundle_dir):
    cp = _cache_path(name, bundle_dir)
    if cp.exists():
        print(f'  Cached: {cp.name}', flush=True)
        return _load_cached(cp)
    return _simulate(bundle_dir)

def main():
    sims = {}
    for name, bd in BUNDLES.items():
        print(f'>>> {name}', flush=True)
        sims[name] = _get_sim(name, bd)

    # Common ages
    ages = sims['full_l0']['ages']

    # alive-weighted mean of alpha_b at each age
    def ab_by_age(sim):
        ab = sim['alpha_b']; al = sim['alive']
        out = np.full(len(ages), np.nan)
        for t in range(len(ages)):
            m = al[:, t]
            if m.sum() == 0: continue
            v = ab[m, t]
            v = v[np.isfinite(v)]
            if v.size: out[t] = v.mean()
        return out

    series = {n: ab_by_age(s) for n, s in sims.items()}
    np.savez(ROOT / '_hc_red_series.npz', ages=ages, **series)

    # Table
    pick = [25, 35, 45, 55, 65, 67, 75, 85, 95]
    print()
    print('='*82)
    print(f'{"age":>4} | {"full_l0":>8} {"iid_l0":>8} {"gap_l0":>9} | {"full_l1":>8} {"iid_l1":>8} {"gap_l1":>9}')
    print('-'*82)
    for a in pick:
        if a not in ages: continue
        i = int(np.where(ages == a)[0][0])
        f0, i0 = series['full_l0'][i], series['iid_l0'][i]
        f1, i1 = series['full_l1'][i], series['iid_l1'][i]
        print(f'{a:>4} | {f0:>8.4f} {i0:>8.4f} {f0-i0:>+9.4f} | {f1:>8.4f} {i1:>8.4f} {f1-i1:>+9.4f}', flush=True)

    print()
    print('Gap by age (every 2 yrs):')
    for i, a in enumerate(ages):
        g0 = series['full_l0'][i]-series['iid_l0'][i]
        g1 = series['full_l1'][i]-series['iid_l1'][i]
        if a % 2 == 0:
            print(f'  age {int(a):>2}: gap_l0={g0:+.4f}  gap_l1={g1:+.4f}', flush=True)

    # Optional plot
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
        ax0, ax1 = axes
        ax0.plot(ages, series['full_l0'], label='full lam=0', color='C0')
        ax0.plot(ages, series['iid_l0'],  label='iid lam=0',  color='C0', ls='--')
        ax0.plot(ages, series['full_l1'], label='full lam=1', color='C3')
        ax0.plot(ages, series['iid_l1'],  label='iid lam=1',  color='C3', ls='--')
        ax0.axvline(67, color='gray', ls=':', lw=1)
        ax0.set_ylabel('alpha_b (alive-weighted mean)')
        ax0.legend(loc='best', fontsize=8); ax0.grid(alpha=0.3)

        gap0 = series['full_l0'] - series['iid_l0']
        gap1 = series['full_l1'] - series['iid_l1']
        ax1.plot(ages, gap0, label='gap lam=0 (full - iid)', color='C0')
        ax1.plot(ages, gap1, label='gap lam=1 (full - iid)', color='C3')
        ax1.axhline(0, color='k', lw=0.5)
        ax1.axvline(67, color='gray', ls=':', lw=1)
        ax1.set_ylabel('gap'); ax1.set_xlabel('age')
        ax1.legend(loc='best', fontsize=8); ax1.grid(alpha=0.3)
        outp = ROOT / 'figures' / 'out' / '_hc_red_check.png'
        plt.tight_layout(); plt.savefig(outp, dpi=140)
        print(f'\nSaved plot: {outp}', flush=True)
    except Exception as e:
        print(f'plot failed: {e}', flush=True)


if __name__ == '__main__':
    main()
