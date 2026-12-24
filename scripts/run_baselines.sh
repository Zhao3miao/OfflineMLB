#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 1 ] || ! [[ "$1" =~ ^[0-9]+$ ]]; then
    echo "Usage: bash $0 SEED" >&2
    exit 2
fi
SEED="$1"
cd "$(dirname "$0")/.."
python eval_baselines.py --env-list data/scenarios/map/train_envs.json --output-dir "results/main/map/rules/seed_${SEED}/train" --seed "$SEED" --policies static_cio random clairvoyant_greedy --greedy-mode current --num-candidates 64
python eval_baselines.py --env-list data/scenarios/map/test_envs.json --output-dir "results/main/map/rules/seed_${SEED}/test" --seed "$SEED" --policies static_cio random clairvoyant_greedy --greedy-mode current --num-candidates 64
python eval_baselines.py --env-list data/scenarios/map/train_envs.json --output-dir "results/main/map/rules/seed_${SEED}/train" --seed "$SEED" --policies clairvoyant_greedy --greedy-mode next --num-candidates 64
python eval_baselines.py --env-list data/scenarios/map/test_envs.json --output-dir "results/main/map/rules/seed_${SEED}/test" --seed "$SEED" --policies clairvoyant_greedy --greedy-mode next --num-candidates 64
for SCENE in site_a site_b site_c; do
    python eval_baselines.py --env-list "data/scenarios/${SCENE}/train_envs.json" --output-dir "results/main/${SCENE}/rules/seed_${SEED}/train" --seed "$SEED" --policies recorded_association static_cio random clairvoyant_greedy --greedy-mode current --num-candidates 64
    python eval_baselines.py --env-list "data/scenarios/${SCENE}/test_envs.json" --output-dir "results/main/${SCENE}/rules/seed_${SEED}/test" --seed "$SEED" --policies recorded_association static_cio random clairvoyant_greedy --greedy-mode current --num-candidates 64
    python eval_baselines.py --env-list "data/scenarios/${SCENE}/train_envs.json" --output-dir "results/main/${SCENE}/rules/seed_${SEED}/train" --seed "$SEED" --policies clairvoyant_greedy --greedy-mode next --num-candidates 64
    python eval_baselines.py --env-list "data/scenarios/${SCENE}/test_envs.json" --output-dir "results/main/${SCENE}/rules/seed_${SEED}/test" --seed "$SEED" --policies clairvoyant_greedy --greedy-mode next --num-candidates 64
done
