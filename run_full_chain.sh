#!/bin/bash
set -uo pipefail
cd /home/ubuntu/thesisscripts_JAX
mkdir -p logs
run() {
  local name="$1"; shift
  echo "===== START $name $(date) ====="
  python3 "$@" 2>&1 | tee logs/chain_${name}.log | tail -25
  echo "===== END $name $(date) ====="
  echo ""
}

# --- AAA-20 finale ---
run "aaa20_theta100" verify/test_inf_horizon_g10_ccv_nominal_theta_sweep.py 1.00 ccv_nominal_yield_scaling_aaa20

# --- v2 kink-fix Gate A (g7 wmin=0.01) ---
run "gate_A_postfix" verify/test_inf_horizon_g7_theta000_wmin001_postfix.py

# --- Shi-10 missing thetas (theta=0/1 already done; these 3 are also Gates B/C/D) ---
run "shi10_theta025" verify/test_inf_horizon_g10_ccv_nominal_theta_sweep.py 0.25
run "shi10_theta050" verify/test_inf_horizon_g10_ccv_nominal_theta_sweep.py 0.50
run "shi10_theta075" verify/test_inf_horizon_g10_ccv_nominal_theta_sweep.py 0.75

# --- AAA-20 missing thetas (theta=0/1 done) ---
run "aaa20_theta025" verify/test_inf_horizon_g10_ccv_nominal_theta_sweep.py 0.25 ccv_nominal_yield_scaling_aaa20
run "aaa20_theta050" verify/test_inf_horizon_g10_ccv_nominal_theta_sweep.py 0.50 ccv_nominal_yield_scaling_aaa20
run "aaa20_theta075" verify/test_inf_horizon_g10_ccv_nominal_theta_sweep.py 0.75 ccv_nominal_yield_scaling_aaa20

echo "===== ALL DONE $(date) ====="
touch logs/CHAIN_COMPLETE
