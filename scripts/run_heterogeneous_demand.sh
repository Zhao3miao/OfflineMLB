#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 1 ] || ! [[ "$1" =~ ^[0-9]+$ ]]; then
    echo "Usage: bash $0 SEED" >&2
    exit 2
fi
SEED="$1"
cd "$(dirname "$0")/.."
for SCENE in map site_a site_b site_c; do
    TE="data/scenarios/${SCENE}/test_envs.json"
    python eval_heterogeneous_demand.py --policy static_cio --scene "$SCENE" --env-list "$TE" --output "results/heterogeneous_demand/${SCENE}/static_cio/seed_${SEED}/evaluation.json" --seed "$SEED"
    for METHOD in sac_h1 sac_h5 transformer_sac_h5 cql_h1 iql_h1 link_mvd_h5; do
        python eval_heterogeneous_demand.py --run-dir "results/main/${SCENE}/${METHOD}/seed_${SEED}" --scene "$SCENE" --env-list "$TE" --output "results/heterogeneous_demand/${SCENE}/${METHOD}/seed_${SEED}/evaluation.json" --seed "$SEED"
    done
done
