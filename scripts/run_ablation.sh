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

    # Global-state SAC H=5 (Shuffled TD / Matched TD / Matched TD+MVD)
    python train_sac.py --dataset "$DATA" --output-dir "results/ablation/shuffled_td/${SCENE}/sac_h5/seed_${SEED}" --history-length 5 --seed "$SEED" --reward-scale "$SCALE"
    python eval_sac.py --run-dir "results/ablation/shuffled_td/${SCENE}/sac_h5/seed_${SEED}" --train-env-list "$TR" --test-env-list "$TE" --seed "$SEED"
    python train_sac.py --dataset "$DATA" --output-dir "results/ablation/matched_td/${SCENE}/sac_h5_matched_td/seed_${SEED}" --history-length 5 --seed "$SEED" --reward-scale "$SCALE" --sampling matched
    python eval_sac.py --run-dir "results/ablation/matched_td/${SCENE}/sac_h5_matched_td/seed_${SEED}" --train-env-list "$TR" --test-env-list "$TE" --seed "$SEED"
    python train_sac_mvd.py --dataset "$DATA" --output-dir "results/ablation/matched_mvd/${SCENE}/sac_mvd_h5/seed_${SEED}" --history-length 5 --seed "$SEED" --reward-scale "$SCALE"
    python eval_sac_mvd.py --run-dir "results/ablation/matched_mvd/${SCENE}/sac_mvd_h5/seed_${SEED}" --train-env-list "$TR" --test-env-list "$TE" --seed "$SEED"

    # Link (Mean) H=5 (Shuffled TD / Matched TD+MVD)
    python train_link.py --dataset "$DATA" --output-dir "results/ablation/shuffled_td/${SCENE}/link_mean_h5/seed_${SEED}" --history-length 5 --link-pooling mean --seed "$SEED" --reward-scale "$SCALE"
    python eval_link.py --run-dir "results/ablation/shuffled_td/${SCENE}/link_mean_h5/seed_${SEED}" --train-env-list "$TR" --test-env-list "$TE" --seed "$SEED"
    python train_link_mvd.py --dataset "$DATA" --output-dir "results/ablation/matched_mvd/${SCENE}/link_mean_mvd_h5/seed_${SEED}" --history-length 5 --link-pooling mean --seed "$SEED" --reward-scale "$SCALE"
    python eval_link_mvd.py --run-dir "results/ablation/matched_mvd/${SCENE}/link_mean_mvd_h5/seed_${SEED}" --train-env-list "$TR" --test-env-list "$TE" --seed "$SEED"

    # Link (Attention) H=5 (Shuffled TD / Matched TD+MVD)
    python train_link.py --dataset "$DATA" --output-dir "results/ablation/shuffled_td/${SCENE}/link_attention_h5/seed_${SEED}" --history-length 5 --link-pooling attention --seed "$SEED" --reward-scale "$SCALE"
    python eval_link.py --run-dir "results/ablation/shuffled_td/${SCENE}/link_attention_h5/seed_${SEED}" --train-env-list "$TR" --test-env-list "$TE" --seed "$SEED"
    python train_link_mvd.py --dataset "$DATA" --output-dir "results/ablation/matched_mvd/${SCENE}/link_attention_mvd_h5/seed_${SEED}" --history-length 5 --link-pooling attention --seed "$SEED" --reward-scale "$SCALE"
    python eval_link_mvd.py --run-dir "results/ablation/matched_mvd/${SCENE}/link_attention_mvd_h5/seed_${SEED}" --train-env-list "$TR" --test-env-list "$TE" --seed "$SEED"

    # Link (Mean + Attention) H=5 (Shuffled TD / Matched TD / TD+Random / TD+Cross-group / Matched TD+MVD)
    python train_link.py --dataset "$DATA" --output-dir "results/ablation/shuffled_td/${SCENE}/link_h5/seed_${SEED}" --history-length 5 --seed "$SEED" --reward-scale "$SCALE"
    python eval_link.py --run-dir "results/ablation/shuffled_td/${SCENE}/link_h5/seed_${SEED}" --train-env-list "$TR" --test-env-list "$TE" --seed "$SEED"
    python train_link.py --dataset "$DATA" --output-dir "results/ablation/matched_td/${SCENE}/link_h5_matched_td/seed_${SEED}" --history-length 5 --seed "$SEED" --reward-scale "$SCALE" --sampling matched
    python eval_link.py --run-dir "results/ablation/matched_td/${SCENE}/link_h5_matched_td/seed_${SEED}" --train-env-list "$TR" --test-env-list "$TE" --seed "$SEED"
    python train_link_mvd.py --dataset "$DATA" --output-dir "results/ablation/random_pair/${SCENE}/link_h5_random_pair/seed_${SEED}" --history-length 5 --differential-pairing random --seed "$SEED" --reward-scale "$SCALE"
    python eval_link_mvd.py --run-dir "results/ablation/random_pair/${SCENE}/link_h5_random_pair/seed_${SEED}" --train-env-list "$TR" --test-env-list "$TE" --seed "$SEED"
    python train_link_mvd.py --dataset "$DATA" --output-dir "results/ablation/cross_group/${SCENE}/link_h5_cross_group/seed_${SEED}" --history-length 5 --differential-pairing cross_group --seed "$SEED" --reward-scale "$SCALE"
    python eval_link_mvd.py --run-dir "results/ablation/cross_group/${SCENE}/link_h5_cross_group/seed_${SEED}" --train-env-list "$TR" --test-env-list "$TE" --seed "$SEED"
    python train_link_mvd.py --dataset "$DATA" --output-dir "results/ablation/matched_mvd/${SCENE}/link_mvd_h5/seed_${SEED}" --history-length 5 --seed "$SEED" --reward-scale "$SCALE"
    python eval_link_mvd.py --run-dir "results/ablation/matched_mvd/${SCENE}/link_mvd_h5/seed_${SEED}" --train-env-list "$TR" --test-env-list "$TE" --seed "$SEED"
done
