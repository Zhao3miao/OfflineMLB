# Public Simulation Results Summary

All load-balance (LB) entries report `100 × mean_load_std` as five-seed `Mean ± 95% CI` (two-sided Student's $t$ interval, $df=4$).

## Main, Ablation, History, Rollout-Count, and PM-Gain Runs

| Group | Scene | Method | H | Rollouts | Seeds | Mean ± 95% CI |
|---|---|---|---:|---:|---:|---:|
| ablation/cross_group | map | link_cross_group | 5 | 64 | 5 | 14.89 ± 1.47 |
| ablation/cross_group | site_a | link_cross_group | 5 | 64 | 5 | 24.31 ± 0.50 |
| ablation/cross_group | site_b | link_cross_group | 5 | 64 | 5 | 56.19 ± 1.31 |
| ablation/cross_group | site_c | link_cross_group | 5 | 64 | 5 | 52.76 ± 3.34 |
| ablation/matched_mvd | map | link_attention_mvd | 5 | 64 | 5 | 15.04 ± 0.75 |
| ablation/matched_mvd | map | link_mean_mvd | 5 | 64 | 5 | 14.36 ± 1.54 |
| ablation/matched_mvd | map | link_mvd | 5 | 64 | 5 | 13.80 ± 0.74 |
| ablation/matched_mvd | map | sac_mvd | 5 | 64 | 5 | 15.37 ± 0.86 |
| ablation/matched_mvd | site_a | link_attention_mvd | 5 | 64 | 5 | 23.53 ± 0.41 |
| ablation/matched_mvd | site_a | link_mean_mvd | 5 | 64 | 5 | 23.93 ± 0.91 |
| ablation/matched_mvd | site_a | link_mvd | 5 | 64 | 5 | 23.06 ± 0.75 |
| ablation/matched_mvd | site_a | sac_mvd | 5 | 64 | 5 | 25.98 ± 0.19 |
| ablation/matched_mvd | site_b | link_attention_mvd | 5 | 64 | 5 | 55.59 ± 0.37 |
| ablation/matched_mvd | site_b | link_mean_mvd | 5 | 64 | 5 | 55.52 ± 0.80 |
| ablation/matched_mvd | site_b | link_mvd | 5 | 64 | 5 | 55.15 ± 0.25 |
| ablation/matched_mvd | site_b | sac_mvd | 5 | 64 | 5 | 61.54 ± 1.69 |
| ablation/matched_mvd | site_c | link_attention_mvd | 5 | 64 | 5 | 47.28 ± 0.93 |
| ablation/matched_mvd | site_c | link_mean_mvd | 5 | 64 | 5 | 47.61 ± 2.26 |
| ablation/matched_mvd | site_c | link_mvd | 5 | 64 | 5 | 48.13 ± 1.07 |
| ablation/matched_mvd | site_c | sac_mvd | 5 | 64 | 5 | 54.90 ± 1.62 |
| ablation/matched_td | map | link | 5 | 64 | 5 | 15.05 ± 1.04 |
| ablation/matched_td | map | sac | 5 | 64 | 5 | 15.79 ± 0.80 |
| ablation/matched_td | site_a | link | 5 | 64 | 5 | 24.76 ± 0.76 |
| ablation/matched_td | site_a | sac | 5 | 64 | 5 | 26.02 ± 0.41 |
| ablation/matched_td | site_b | link | 5 | 64 | 5 | 55.12 ± 0.94 |
| ablation/matched_td | site_b | sac | 5 | 64 | 5 | 60.99 ± 0.98 |
| ablation/matched_td | site_c | link | 5 | 64 | 5 | 50.51 ± 1.61 |
| ablation/matched_td | site_c | sac | 5 | 64 | 5 | 63.93 ± 2.40 |
| ablation/random_pair | map | link_random_pair | 5 | 64 | 5 | 15.11 ± 1.91 |
| ablation/random_pair | site_a | link_random_pair | 5 | 64 | 5 | 24.40 ± 1.05 |
| ablation/random_pair | site_b | link_random_pair | 5 | 64 | 5 | 56.48 ± 0.97 |
| ablation/random_pair | site_c | link_random_pair | 5 | 64 | 5 | 52.18 ± 2.18 |
| ablation/shuffled_td | map | link | 5 | 64 | 5 | 15.41 ± 0.58 |
| ablation/shuffled_td | map | link_attention | 5 | 64 | 5 | 15.24 ± 1.06 |
| ablation/shuffled_td | map | link_mean | 5 | 64 | 5 | 15.24 ± 1.85 |
| ablation/shuffled_td | map | sac | 5 | 64 | 5 | 15.32 ± 0.86 |
| ablation/shuffled_td | site_a | link | 5 | 64 | 5 | 24.99 ± 1.27 |
| ablation/shuffled_td | site_a | link_attention | 5 | 64 | 5 | 24.39 ± 1.84 |
| ablation/shuffled_td | site_a | link_mean | 5 | 64 | 5 | 25.25 ± 0.78 |
| ablation/shuffled_td | site_a | sac | 5 | 64 | 5 | 26.43 ± 0.28 |
| ablation/shuffled_td | site_b | link | 5 | 64 | 5 | 55.78 ± 0.61 |
| ablation/shuffled_td | site_b | link_attention | 5 | 64 | 5 | 56.28 ± 1.22 |
| ablation/shuffled_td | site_b | link_mean | 5 | 64 | 5 | 56.21 ± 0.71 |
| ablation/shuffled_td | site_b | sac | 5 | 64 | 5 | 61.33 ± 1.58 |
| ablation/shuffled_td | site_c | link | 5 | 64 | 5 | 52.02 ± 4.28 |
| ablation/shuffled_td | site_c | link_attention | 5 | 64 | 5 | 50.89 ± 2.85 |
| ablation/shuffled_td | site_c | link_mean | 5 | 64 | 5 | 51.60 ± 3.23 |
| ablation/shuffled_td | site_c | sac | 5 | 64 | 5 | 58.93 ± 4.34 |
| history | map | link | 1 | 64 | 5 | 15.44 ± 2.06 |
| history | map | link | 3 | 64 | 5 | 16.05 ± 1.71 |
| history | map | link | 5 | 64 | 5 | 15.41 ± 0.58 |
| history | map | link_mvd | 1 | 64 | 5 | 15.62 ± 1.00 |
| history | map | link_mvd | 3 | 64 | 5 | 14.35 ± 1.87 |
| history | map | link_mvd | 5 | 64 | 5 | 13.80 ± 0.74 |
| history | map | sac | 1 | 64 | 5 | 17.59 ± 0.44 |
| history | map | sac | 3 | 64 | 5 | 15.36 ± 0.77 |
| history | map | sac | 5 | 64 | 5 | 15.32 ± 0.86 |
| history | map | sac_mvd | 1 | 64 | 5 | 17.58 ± 0.44 |
| history | map | sac_mvd | 3 | 64 | 5 | 15.71 ± 1.01 |
| history | map | sac_mvd | 5 | 64 | 5 | 15.37 ± 0.86 |
| history | site_a | link | 1 | 64 | 5 | 23.78 ± 1.45 |
| history | site_a | link | 3 | 64 | 5 | 24.74 ± 1.16 |
| history | site_a | link | 5 | 64 | 5 | 24.99 ± 1.27 |
| history | site_a | link_mvd | 1 | 64 | 5 | 22.80 ± 0.93 |
| history | site_a | link_mvd | 3 | 64 | 5 | 23.34 ± 0.70 |
| history | site_a | link_mvd | 5 | 64 | 5 | 23.06 ± 0.75 |
| history | site_a | sac | 1 | 64 | 5 | 25.46 ± 0.51 |
| history | site_a | sac | 3 | 64 | 5 | 26.68 ± 0.29 |
| history | site_a | sac | 5 | 64 | 5 | 26.43 ± 0.28 |
| history | site_a | sac_mvd | 1 | 64 | 5 | 23.63 ± 0.86 |
| history | site_a | sac_mvd | 3 | 64 | 5 | 26.03 ± 0.38 |
| history | site_a | sac_mvd | 5 | 64 | 5 | 25.98 ± 0.19 |
| history | site_b | link | 1 | 64 | 5 | 59.07 ± 1.40 |
| history | site_b | link | 3 | 64 | 5 | 56.02 ± 0.61 |
| history | site_b | link | 5 | 64 | 5 | 55.78 ± 0.61 |
| history | site_b | link_mvd | 1 | 64 | 5 | 58.42 ± 0.64 |
| history | site_b | link_mvd | 3 | 64 | 5 | 56.16 ± 1.43 |
| history | site_b | link_mvd | 5 | 64 | 5 | 55.15 ± 0.25 |
| history | site_b | sac | 1 | 64 | 5 | 60.68 ± 1.08 |
| history | site_b | sac | 3 | 64 | 5 | 61.73 ± 1.76 |
| history | site_b | sac | 5 | 64 | 5 | 61.33 ± 1.58 |
| history | site_b | sac_mvd | 1 | 64 | 5 | 60.46 ± 0.73 |
| history | site_b | sac_mvd | 3 | 64 | 5 | 61.64 ± 1.14 |
| history | site_b | sac_mvd | 5 | 64 | 5 | 61.54 ± 1.69 |
| history | site_c | link | 1 | 64 | 5 | 52.58 ± 1.86 |
| history | site_c | link | 3 | 64 | 5 | 52.25 ± 2.71 |
| history | site_c | link | 5 | 64 | 5 | 52.02 ± 4.28 |
| history | site_c | link_mvd | 1 | 64 | 5 | 52.17 ± 3.08 |
| history | site_c | link_mvd | 3 | 64 | 5 | 48.31 ± 1.10 |
| history | site_c | link_mvd | 5 | 64 | 5 | 48.13 ± 1.07 |
| history | site_c | sac | 1 | 64 | 5 | 54.93 ± 3.93 |
| history | site_c | sac | 3 | 64 | 5 | 57.50 ± 2.49 |
| history | site_c | sac | 5 | 64 | 5 | 58.93 ± 4.34 |
| history | site_c | sac_mvd | 1 | 64 | 5 | 55.11 ± 4.95 |
| history | site_c | sac_mvd | 3 | 64 | 5 | 54.75 ± 5.14 |
| history | site_c | sac_mvd | 5 | 64 | 5 | 54.90 ± 1.62 |
| load_concentration | map | pm_gain | 5 | 64 | 5 | 17.81 ± 1.80 |
| load_concentration | site_a | pm_gain | 5 | 64 | 5 | 24.78 ± 1.32 |
| load_concentration | site_b | pm_gain | 5 | 64 | 5 | 63.30 ± 3.72 |
| load_concentration | site_c | pm_gain | 5 | 64 | 5 | 66.12 ± 7.11 |
| main | map | clairvoyant_greedy | 0 | 0 | 5 | 15.21 ± 0.43 |
| main | map | cql | 1 | 64 | 5 | 17.25 ± 0.42 |
| main | map | current_state_greedy | 0 | 0 | 5 | 18.25 ± 0.69 |
| main | map | iql | 1 | 64 | 5 | 16.86 ± 0.04 |
| main | map | link_mvd | 5 | 64 | 5 | 13.80 ± 0.74 |
| main | map | random | 0 | 0 | 5 | 24.84 ± 1.91 |
| main | map | sac | 1 | 64 | 5 | 17.59 ± 0.44 |
| main | map | sac | 5 | 64 | 5 | 15.32 ± 0.86 |
| main | map | static_cio | 0 | 0 | 5 | 24.94 |
| main | map | transformer_sac | 5 | 64 | 5 | 17.22 ± 0.74 |
| main | site_a | clairvoyant_greedy | 0 | 0 | 5 | 22.89 ± 0.53 |
| main | site_a | cql | 1 | 64 | 5 | 25.75 ± 0.54 |
| main | site_a | current_state_greedy | 0 | 0 | 5 | 25.55 ± 0.42 |
| main | site_a | iql | 1 | 64 | 5 | 26.13 ± 0.40 |
| main | site_a | link_mvd | 5 | 64 | 5 | 23.06 ± 0.75 |
| main | site_a | random | 0 | 0 | 5 | 28.78 ± 0.22 |
| main | site_a | recorded_association | 0 | 0 | 5 | 28.37 |
| main | site_a | sac | 1 | 64 | 5 | 25.46 ± 0.51 |
| main | site_a | sac | 5 | 64 | 5 | 26.43 ± 0.28 |
| main | site_a | static_cio | 0 | 0 | 5 | 27.18 |
| main | site_a | transformer_sac | 5 | 64 | 5 | 24.94 ± 1.52 |
| main | site_b | clairvoyant_greedy | 0 | 0 | 5 | 42.28 ± 1.56 |
| main | site_b | cql | 1 | 64 | 5 | 62.76 ± 2.48 |
| main | site_b | current_state_greedy | 0 | 0 | 5 | 61.14 ± 3.38 |
| main | site_b | iql | 1 | 64 | 5 | 111.06 ± 5.92 |
| main | site_b | link_mvd | 5 | 64 | 5 | 55.15 ± 0.25 |
| main | site_b | random | 0 | 0 | 5 | 101.43 ± 9.55 |
| main | site_b | recorded_association | 0 | 0 | 5 | 90.57 |
| main | site_b | sac | 1 | 64 | 5 | 60.68 ± 1.08 |
| main | site_b | sac | 5 | 64 | 5 | 61.33 ± 1.58 |
| main | site_b | static_cio | 0 | 0 | 5 | 96.83 |
| main | site_b | transformer_sac | 5 | 64 | 5 | 61.06 ± 1.13 |
| main | site_c | clairvoyant_greedy | 0 | 0 | 5 | 41.22 ± 2.17 |
| main | site_c | cql | 1 | 64 | 5 | 59.68 ± 3.20 |
| main | site_c | current_state_greedy | 0 | 0 | 5 | 52.17 ± 3.40 |
| main | site_c | iql | 1 | 64 | 5 | 71.47 ± 2.93 |
| main | site_c | link_mvd | 5 | 64 | 5 | 48.13 ± 1.07 |
| main | site_c | random | 0 | 0 | 5 | 86.87 ± 8.79 |
| main | site_c | recorded_association | 0 | 0 | 5 | 77.80 |
| main | site_c | sac | 1 | 64 | 5 | 54.93 ± 3.93 |
| main | site_c | sac | 5 | 64 | 5 | 58.93 ± 4.34 |
| main | site_c | static_cio | 0 | 0 | 5 | 80.99 |
| main | site_c | transformer_sac | 5 | 64 | 5 | 54.74 ± 5.89 |
| rollout_count/rollouts_128 | map | link_mvd | 5 | 128 | 5 | 12.86 ± 1.38 |
| rollout_count/rollouts_128 | map | sac | 1 | 128 | 5 | 17.24 ± 0.45 |
| rollout_count/rollouts_128 | map | sac | 5 | 128 | 5 | 15.38 ± 0.72 |
| rollout_count/rollouts_128 | site_a | link_mvd | 5 | 128 | 5 | 23.02 ± 0.30 |
| rollout_count/rollouts_128 | site_a | sac | 1 | 128 | 5 | 25.65 ± 0.16 |
| rollout_count/rollouts_128 | site_a | sac | 5 | 128 | 5 | 26.44 ± 0.38 |
| rollout_count/rollouts_128 | site_b | link_mvd | 5 | 128 | 5 | 55.00 ± 0.89 |
| rollout_count/rollouts_128 | site_b | sac | 1 | 128 | 5 | 61.52 ± 0.75 |
| rollout_count/rollouts_128 | site_b | sac | 5 | 128 | 5 | 60.65 ± 2.53 |
| rollout_count/rollouts_128 | site_c | link_mvd | 5 | 128 | 5 | 47.63 ± 0.82 |
| rollout_count/rollouts_128 | site_c | sac | 1 | 128 | 5 | 54.78 ± 5.53 |
| rollout_count/rollouts_128 | site_c | sac | 5 | 128 | 5 | 60.12 ± 2.52 |
| rollout_count/rollouts_32 | map | link_mvd | 5 | 32 | 5 | 13.63 ± 1.97 |
| rollout_count/rollouts_32 | map | sac | 1 | 32 | 5 | 16.86 ± 0.40 |
| rollout_count/rollouts_32 | map | sac | 5 | 32 | 5 | 14.66 ± 0.31 |
| rollout_count/rollouts_32 | site_a | link_mvd | 5 | 32 | 5 | 23.15 ± 1.18 |
| rollout_count/rollouts_32 | site_a | sac | 1 | 32 | 5 | 25.42 ± 0.46 |
| rollout_count/rollouts_32 | site_a | sac | 5 | 32 | 5 | 26.49 ± 0.30 |
| rollout_count/rollouts_32 | site_b | link_mvd | 5 | 32 | 5 | 54.51 ± 0.80 |
| rollout_count/rollouts_32 | site_b | sac | 1 | 32 | 5 | 63.38 ± 2.88 |
| rollout_count/rollouts_32 | site_b | sac | 5 | 32 | 5 | 61.10 ± 1.98 |
| rollout_count/rollouts_32 | site_c | link_mvd | 5 | 32 | 5 | 48.16 ± 1.74 |
| rollout_count/rollouts_32 | site_c | sac | 1 | 32 | 5 | 54.11 ± 5.50 |
| rollout_count/rollouts_32 | site_c | sac | 5 | 32 | 5 | 60.10 ± 2.11 |

## Resource Demand and Load Concentration (Table VIII)

| Scene | Policy | LB | Excess (%) | Peak (PRBs) | Total (PRBs) |
|---|---|---:|---:|---:|---:|
| Map | static_cio | 24.94 | 60.65 | 41.08 | 76.89 |
| Map | sac_h1 | 17.59 ± 0.44 | 43.66 ± 1.01 | 36.59 ± 0.24 | 76.89 |
| Map | sac_h5 | 15.32 ± 0.86 | 37.36 ± 2.29 | 35.09 ± 0.58 | 76.89 ± 0.00 |
| Map | link_mvd_h5 | 13.80 ± 0.74 | 33.05 ± 1.82 | 34.12 ± 0.44 | 76.90 ± 0.01 |
| Map | pm_gain_h5 | 17.81 ± 1.80 | 43.43 ± 4.52 | 36.57 ± 1.11 | 76.89 |
| Site A | static_cio | 27.18 | 32.03 | 64.51 | 147.42 |
| Site A | sac_h1 | 25.46 ± 0.51 | 30.74 ± 0.53 | 63.89 ± 0.25 | 147.56 ± 0.06 |
| Site A | sac_h5 | 26.43 ± 0.28 | 31.08 ± 0.57 | 64.05 ± 0.26 | 147.41 ± 0.03 |
| Site A | link_mvd_h5 | 23.06 ± 0.75 | 27.90 ± 0.83 | 62.85 ± 0.14 | 148.34 ± 0.77 |
| Site A | pm_gain_h5 | 24.78 ± 1.32 | 29.56 ± 1.65 | 63.45 ± 0.60 | 147.66 ± 0.39 |
| Site B | static_cio | 96.83 | 26.75 | 267.50 | 633.75 |
| Site B | sac_h1 | 60.68 ± 1.08 | 17.08 ± 0.31 | 248.39 ± 0.84 | 636.69 ± 0.50 |
| Site B | sac_h5 | 61.33 ± 1.58 | 17.27 ± 0.49 | 248.66 ± 0.93 | 636.30 ± 1.33 |
| Site B | link_mvd_h5 | 55.15 ± 0.25 | 15.35 ± 0.10 | 244.58 ± 0.18 | 636.61 ± 0.22 |
| Site B | pm_gain_h5 | 63.30 ± 3.72 | 17.71 ± 1.08 | 248.91 ± 2.18 | 634.93 ± 0.45 |
| Site C | static_cio | 80.99 | 39.30 | 167.17 | 363.22 |
| Site C | sac_h1 | 54.93 ± 3.93 | 26.27 ± 2.26 | 154.55 ± 2.53 | 367.97 ± 1.06 |
| Site C | sac_h5 | 58.93 ± 4.34 | 28.63 ± 2.21 | 157.65 ± 2.32 | 368.48 ± 1.41 |
| Site C | link_mvd_h5 | 48.13 ± 1.07 | 22.24 ± 0.58 | 149.28 ± 0.40 | 367.79 ± 0.77 |
| Site C | pm_gain_h5 | 66.12 ± 7.11 | 30.86 ± 2.88 | 157.86 ± 2.67 | 364.28 ± 1.23 |

## Heterogeneous Traffic Demand (Table IX)

| Scene | Method | Fixed | Mild | High variance | Spatial skew |
|---|---|---:|---:|---:|---:|
| Map | static_cio | 24.94 | 22.83 | 23.84 | 22.32 |
| Map | sac_h1 | 17.59 ± 0.44 | 16.89 ± 0.50 | 18.16 ± 0.54 | 18.10 ± 0.53 |
| Map | sac_h5 | 15.32 ± 0.86 | 14.90 ± 0.86 | 16.07 ± 0.93 | 16.17 ± 0.91 |
| Map | transformer_sac_h5 | 17.22 ± 0.74 | 16.80 ± 0.57 | 18.04 ± 0.61 | 18.17 ± 0.49 |
| Map | cql_h1 | 17.25 ± 0.42 | 16.53 ± 0.46 | 17.76 ± 0.51 | 17.73 ± 0.49 |
| Map | iql_h1 | 16.86 ± 0.04 | 16.09 ± 0.03 | 17.30 ± 0.02 | 17.28 ± 0.04 |
| Map | link_mvd_h5 | 13.80 ± 0.74 | 13.45 ± 0.77 | 14.64 ± 0.75 | 14.82 ± 0.88 |
| Site A | static_cio | 27.18 | 27.51 | 30.95 | 31.63 |
| Site A | sac_h1 | 25.46 ± 0.51 | 25.81 ± 0.48 | 29.38 ± 0.46 | 30.02 ± 0.47 |
| Site A | sac_h5 | 26.43 ± 0.28 | 26.81 ± 0.25 | 30.17 ± 0.33 | 30.98 ± 0.22 |
| Site A | transformer_sac_h5 | 24.94 ± 1.52 | 25.34 ± 1.42 | 28.93 ± 1.38 | 29.57 ± 1.34 |
| Site A | cql_h1 | 25.75 ± 0.54 | 26.14 ± 0.48 | 29.54 ± 0.59 | 30.35 ± 0.47 |
| Site A | iql_h1 | 26.13 ± 0.40 | 26.51 ± 0.36 | 29.91 ± 0.43 | 30.70 ± 0.34 |
| Site A | link_mvd_h5 | 23.06 ± 0.75 | 23.59 ± 0.61 | 27.31 ± 0.51 | 27.92 ± 0.60 |
| Site B | static_cio | 96.83 | 99.26 | 104.34 | 119.44 |
| Site B | sac_h1 | 60.68 ± 1.08 | 63.76 ± 1.04 | 73.36 ± 0.94 | 91.30 ± 0.63 |
| Site B | sac_h5 | 61.33 ± 1.58 | 64.39 ± 1.58 | 73.84 ± 1.38 | 91.99 ± 1.53 |
| Site B | transformer_sac_h5 | 61.06 ± 1.13 | 64.14 ± 1.15 | 73.76 ± 0.89 | 92.13 ± 1.14 |
| Site B | cql_h1 | 62.76 ± 2.48 | 65.82 ± 2.44 | 75.17 ± 2.11 | 92.92 ± 1.69 |
| Site B | iql_h1 | 111.06 ± 5.92 | 112.99 ± 5.88 | 118.49 ± 5.64 | 131.38 ± 5.16 |
| Site B | link_mvd_h5 | 55.15 ± 0.25 | 58.46 ± 0.28 | 68.63 ± 0.24 | 87.63 ± 0.28 |
| Site C | static_cio | 80.99 | 82.92 | 86.06 | 90.67 |
| Site C | sac_h1 | 54.93 ± 3.93 | 56.76 ± 3.94 | 61.50 ± 3.51 | 65.70 ± 3.39 |
| Site C | sac_h5 | 58.93 ± 4.34 | 60.76 ± 4.33 | 65.20 ± 4.03 | 69.27 ± 4.01 |
| Site C | transformer_sac_h5 | 54.74 ± 5.89 | 56.54 ± 5.83 | 61.45 ± 5.31 | 65.37 ± 5.09 |
| Site C | cql_h1 | 59.68 ± 3.20 | 61.61 ± 3.23 | 65.81 ± 2.99 | 70.20 ± 3.13 |
| Site C | iql_h1 | 71.47 ± 2.93 | 73.46 ± 2.93 | 76.95 ± 2.77 | 81.54 ± 2.78 |
| Site C | link_mvd_h5 | 48.13 ± 1.07 | 50.17 ± 1.03 | 55.51 ± 0.99 | 60.32 ± 0.96 |

## Additional Response Diagnostics

See `results/diagnostics/summary.json` for Site B `TP Gain`, Site B heterogeneous-demand retraining, and `Recorded Association` vs `Fixed CIO` agreement diagnostics.
