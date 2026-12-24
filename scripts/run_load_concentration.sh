#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 1 ] || ! [[ "$1" =~ ^[0-9]+$ ]]; then
    echo "Usage: bash $0 SEED" >&2
    exit 2
fi
SEED="$1"
cd "$(dirname "$0")/.."
for SCENE in map site_a site_b site_c; do
    SCALE=1
    if [ "$SCENE" = "map" ]; then
        SCALE=10
    fi
    DATA="offline_data/rollouts_64/${SCENE}/train_manifest.json"
    TR="data/scenarios/${SCENE}/train_envs.json"
    TE="data/scenarios/${SCENE}/test_envs.json"

    # Train and select PM Gain (Eq. 31) comparison policy
    PM_DIR="results/load_concentration/${SCENE}/pm_gain_h5/seed_${SEED}"
    python train_link_mvd.py --dataset "$DATA" --output-dir "$PM_DIR" --history-length 5 --reward-objective pm_gain --seed "$SEED" --reward-scale "$SCALE"
    python eval_link_mvd.py --run-dir "$PM_DIR" --train-env-list "$TR" --test-env-list "$TE" --seed "$SEED"

    # Evaluate Table VIII & Appendix B metrics for all five policies
    python eval_load_concentration.py --policy static_cio --scene "$SCENE" --env-list "$TE" --output "results/load_concentration/${SCENE}/static_cio/seed_${SEED}/evaluation.json" --seed "$SEED"
    python eval_load_concentration.py --run-dir "results/main/${SCENE}/sac_h1/seed_${SEED}" --scene "$SCENE" --env-list "$TE" --output "results/load_concentration/${SCENE}/sac_h1/seed_${SEED}/evaluation.json" --seed "$SEED"
    python eval_load_concentration.py --run-dir "results/main/${SCENE}/sac_h5/seed_${SEED}" --scene "$SCENE" --env-list "$TE" --output "results/load_concentration/${SCENE}/sac_h5/seed_${SEED}/evaluation.json" --seed "$SEED"
    python eval_load_concentration.py --run-dir "results/main/${SCENE}/link_mvd_h5/seed_${SEED}" --scene "$SCENE" --env-list "$TE" --output "results/load_concentration/${SCENE}/link_mvd_h5/seed_${SEED}/evaluation.json" --seed "$SEED"
    python eval_load_concentration.py --run-dir "$PM_DIR" --scene "$SCENE" --env-list "$TE" --output "${PM_DIR}/evaluation.json" --seed "$SEED"
done
