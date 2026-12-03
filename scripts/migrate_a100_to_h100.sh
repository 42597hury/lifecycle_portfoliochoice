#!/usr/bin/env bash
# Migration: A100 (chunks=256) -> 1x H100 SXM5 80GB (chunks=64)
#
# USAGE:  bash scripts/migrate_a100_to_h100.sh <NEW_H100_IP> <OLD_A100_IP> <LAMBDA>
# EXAMPLE: bash scripts/migrate_a100_to_h100.sh 68.209.75.25 129.146.55.132 1.0
#
# Prereqs: new H100 instance is provisioned, SSH key works, AWS bucket access works.
# This script does NOT kill the A100 — that happens manually after we verify resume.

set -euo pipefail

H100_IP="${1:?need H100 IP as first arg}"
A100_IP="${2:?need A100 IP as second arg}"
LAMBDA="${3:?need lambda as third arg (e.g., 1.0, 0.5, 0.0)}"

LAMSTR=$(echo "${LAMBDA}" | tr '.' 'p')          # 1.0 -> 1p0
A100_CANONICAL_LAMBDA_VAL="${LAMBDA}"             # what to set on H100 canonical.py

# Map (lambda) -> A100's discriminant hash for chunks=256.
# These are fixed per (lambda, chunks). Generated 2026-05-12.
case "${LAMBDA}" in
  1.0)  A100_HASH="h11b798cd" ;;
  0.5)  A100_HASH="h15b7c031" ;;
  0.0)  A100_HASH="h58e411e8" ;;
  *)    echo "Unknown lambda ${LAMBDA} — add A100 hash mapping"; exit 1 ;;
esac
A100_PATH="saved_runs/checkpoints/jax_cholesky_grid12x12x12_nz20_to_age22_${A100_HASH}"

echo "============================================================"
echo "  Migrating A100 (${A100_IP}, lambda=${LAMBDA}) -> H100 ${H100_IP}"
echo "  A100 chunks=256 path hash: ${A100_HASH}"
echo "  H100 will derive its own hash on the fly (chunks=64)"
echo "============================================================"

# ---- 1. SSH sanity ----
echo
echo "[1/9] SSH sanity check on new H100..."
ssh -o StrictHostKeyChecking=no -o ConnectTimeout=15 ubuntu@${H100_IP} "echo OK; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"

# ---- 2. Clone repo ----
echo
echo "[2/9] Cloning repo on H100..."
ssh -o StrictHostKeyChecking=no ubuntu@${H100_IP} "
  if [ ! -d ~/lifecycle_portfoliochoice ]; then
    git clone https://github.com/42597hury/lifecycle_portfoliochoice.git ~/lifecycle_portfoliochoice
  fi
  cd ~/lifecycle_portfoliochoice && git checkout fix/lift-kink-v2
  mkdir -p data/real_eh_lambda_scaling
"

# ---- 3. Push local edits ----
echo
echo "[3/9] Pushing lifecycle/, canonical.py, launch scripts, CSVs..."
cd "$(dirname "$0")/.."
tar -czf /tmp/lifecycle.tar.gz lifecycle/
scp -o StrictHostKeyChecking=no /tmp/lifecycle.tar.gz configs/_canonical.py verify/overnight_lifecycle_real_eh_lambda_h100.py ubuntu@${H100_IP}:/tmp/
scp -o StrictHostKeyChecking=no data/real_eh_lambda_scaling/var_dataset_lambda_*.csv ubuntu@${H100_IP}:~/lifecycle_portfoliochoice/data/real_eh_lambda_scaling/
ssh -o StrictHostKeyChecking=no ubuntu@${H100_IP} "
  cd ~/lifecycle_portfoliochoice
  tar -xzf /tmp/lifecycle.tar.gz
  cp /tmp/_canonical.py configs/_canonical.py
  cp /tmp/overnight_lifecycle_real_eh_lambda_h100.py verify/
  sed -i 's/^TERM_PREMIUM_THETA = 1.0/TERM_PREMIUM_THETA = ${A100_CANONICAL_LAMBDA_VAL}/' configs/_canonical.py
  grep '^TERM_PREMIUM_THETA\|^TERM_PREMIUM_DATASET' configs/_canonical.py
"

# ---- 4. AWS credentials ----
echo
echo "[4/9] Copying AWS credentials..."
scp -o StrictHostKeyChecking=no ubuntu@${A100_IP}:~/.aws/credentials /tmp/aws_creds
ssh -o StrictHostKeyChecking=no ubuntu@${H100_IP} "mkdir -p ~/.aws && chmod 700 ~/.aws"
scp -o StrictHostKeyChecking=no /tmp/aws_creds ubuntu@${H100_IP}:~/.aws/credentials
ssh -o StrictHostKeyChecking=no ubuntu@${H100_IP} "chmod 600 ~/.aws/credentials && aws s3 ls s3://hugo-thesis-runs/ --region eu-north-1 | head -3"
rm -f /tmp/aws_creds

# ---- 5. Sanity-check imports ----
echo
echo "[5/9] Sanity-checking imports + JAX devices..."
ssh -o StrictHostKeyChecking=no ubuntu@${H100_IP} "cd ~/lifecycle_portfoliochoice && python -c '
from configs._canonical import BASE_CONFIG, TERM_PREMIUM_THETA, prepare_canonical_predictability_system
from lifecycle.policy_io import save_policy_bundle
import jax
print(\"theta=\", TERM_PREMIUM_THETA, \"gamma=\", BASE_CONFIG[\"gamma\"], \"jax_dev=\", jax.devices())
' 2>&1 | tail -3"

# ---- 6. Compute H100-derived checkpoint path (do not pre-compute on other GPU; BLAS varies) ----
echo
echo "[6/9] Computing H100-derived checkpoint path for lambda=${LAMBDA}, chunks=64..."
H100_PATH=$(ssh -o StrictHostKeyChecking=no ubuntu@${H100_IP} "cd ~/lifecycle_portfoliochoice && python -c '
import configs._canonical as c
c.TERM_PREMIUM_THETA = ${LAMBDA}
c.VAR_CSV_PATH = c.resolve_var_csv_path(${LAMBDA}, term_premium_dataset=c.TERM_PREMIUM_DATASET)
from configs._canonical import BASE_CONFIG, prepare_canonical_predictability_system
from lifecycle.model import DiscretizationConfig, SolverConfig
from lifecycle.precompute import build_model
from lifecycle.solver import _default_checkpoint_path
system = prepare_canonical_predictability_system(term_premium_theta=${LAMBDA})
model = build_model(BASE_CONFIG, system[\"var_config\"], verbose=False)
disc = DiscretizationConfig(n_wealth=100, wealth_min=0.01, wealth_max=500.0, n_savings=100, state_grid_sizes=(12,12,12), state_grid_mode=\"cholesky\", state_n_stds=(3.0,3.0,3.0), n_z=20, n_stds=3.0, n_eps_nodes=4, n_eta_nodes=3, n_ret_nodes_1d=(4,4), ret_lobatto_Z=None, n_state_quad_nodes=(4,4,4), state_lobatto_Z=None)
sc = SolverConfig(tol=1e-6, max_iter=15, init_alpha_s=0.85, init_alpha_b=0.44, use_line_search=True, delta_bequest=0.0, gather_precision=\"f32\", cell_vmap_chunks=64, wealth_dynamics_spec=\"ccv_log\", use_backward_age_warm_start=True, failure_seed_from_neighbor=True)
print(_default_checkpoint_path(model, disc, 22, sc))
' 2>&1 | tail -1")
echo "  H100-derived path: ${H100_PATH}"
if [ -z "${H100_PATH}" ] || ! echo "${H100_PATH}" | grep -q '^saved_runs/checkpoints/'; then
  echo "  ERROR: failed to compute H100 path. Aborting."
  exit 2
fi

# ---- 7. Seed checkpoint from S3 ----
echo
echo "[7/9] Seeding checkpoint from S3 (${A100_PATH}) -> H100 (${H100_PATH})..."
ssh -o StrictHostKeyChecking=no ubuntu@${H100_IP} "
  mkdir -p ~/lifecycle_portfoliochoice/${H100_PATH}
  aws s3 sync s3://hugo-thesis-runs/${A100_PATH}/ ~/lifecycle_portfoliochoice/${H100_PATH}/ --region eu-north-1 --exclude '*.tmp' 2>&1 | tail -3
  ls -lh ~/lifecycle_portfoliochoice/${H100_PATH}/
"

# ---- 8. Verify bundle integrity ----
echo
echo "[8/9] Verifying bundle integrity..."
ssh -o StrictHostKeyChecking=no ubuntu@${H100_IP} "cd ~/lifecycle_portfoliochoice && python -c '
import pickle, numpy as np, hashlib, json
path = \"${H100_PATH}\"
diag = pickle.load(open(path + \"/diagnostics.pkl\", \"rb\"))
mask = np.asarray(diag[\"solved_age_mask\"])
wg = np.load(path + \"/wealth_grid.npy\")
h = hashlib.sha256(np.ascontiguousarray(wg, dtype=np.float64).tobytes()).hexdigest()
meta = json.load(open(path + \"/metadata.json\"))
ages = np.where(mask)[0]
print(\"  solved ages:\", int(mask.sum()), \"/\", len(mask))
print(\"  youngest solved age:\", int(ages.min() + 22))
print(\"  oldest solved age:\", int(ages.max() + 22))
print(\"  wealth_grid_hash on H100:\", h[:16] + \"...\")
print(\"  hash match metadata:\", meta.get(\"wealth_grid_hash\") == h)
assert meta.get(\"wealth_grid_hash\") == h, \"WEALTH GRID HASH MISMATCH — resume will fail\"
'"

# ---- 9. Start ckpt_sync sidecar + launch ----
echo
echo "[9/9] Starting ckpt_sync + launching lifecycle_full..."
ssh -o StrictHostKeyChecking=no ubuntu@${H100_IP} "
  tmux new-session -d -s ckpt_sync 'while true; do aws s3 sync ~/lifecycle_portfoliochoice/saved_runs/ s3://hugo-thesis-runs/saved_runs/ --exclude \"*/jax-cache/*\" --region eu-north-1 --quiet; sleep 60; done'
  cd ~/lifecycle_portfoliochoice
  tmux new-session -d -s lifecycle_full 'PYTHONUNBUFFERED=1 LIFECYCLE_DISABLE_VIRTUAL_CPUS=1 python -u verify/overnight_lifecycle_real_eh_lambda_h100.py 2>&1 | tee /tmp/lifecycle_lambda_${LAMSTR}.log'
  sleep 3
  tmux list-sessions
"

echo
echo "============================================================"
echo "  Migration launched. Monitor with:"
echo "    ssh ubuntu@${H100_IP} \"tail -f /tmp/lifecycle_lambda_${LAMSTR}.log\""
echo
echo "  Within ~5-15 min, verify resume worked. Look for:"
echo "    'Resumed from checkpoint .* XX/78 ages already solved'"
echo
echo "  Then wait for first new age to appear (validates forward progress)."
echo "  ONLY AFTER confirming forward progress, kill A100 cleanly:"
echo "    ssh ubuntu@${A100_IP} \"tmux send-keys -t lifecycle_full C-c\""
echo "    # wait ~60s for save_on_interrupt to flush"
echo "    ssh ubuntu@${A100_IP} \"tmux kill-session -t lifecycle_full\""
echo "============================================================"
