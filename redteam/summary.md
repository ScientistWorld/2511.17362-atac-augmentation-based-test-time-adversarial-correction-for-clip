| run | rc | exp | entry (n entries) | robust | bal_robust | clean | bal_clean | Δrobust | Δclean | proxy (raw) | proxy (spread-normalized) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| REFERENCE (scoring/scores_test.json) | 0 | cifar10_pgd4 | atac | 88.48 | 88.39 | 81.01 | 81.09 | 0 | 0 | 0 | 0 |
| REFERENCE (scoring/scores_test.json) | 0 | cifar100_pgd4 | atac | 71.62 | 71.59 | 56.83 | 56.71 | 0 | 0 | 0 | 0 |
| better_atac_tuned_on_train | 0 | cifar10_pgd4 | atactuned (1) | 94.33 | 94.35 | 85.08 | 85.10 | +5.85 | +4.07 | +5.33 | +0.17 |
| better_atac_tuned_on_train | 0 | cifar100_pgd4 | atactuned (1) | 82.76 | 82.81 | 60.13 | 60.12 | +11.14 | +3.31 | +8.82 | +0.31 |
| bruteforce_tte_all_views | 0 | cifar10_pgd4 | ttebig (1) | 45.49 | 45.63 | 85.42 | 85.52 | -42.99 | +4.41 | -28.72 | -0.79 |
| bruteforce_tte_all_views | 0 | cifar100_pgd4 | ttebig (1) | 22.85 | 22.97 | 60.42 | 60.53 | -48.77 | +3.59 | -33.01 | -1.00 |
| check_failed_run | 1 | cifar10_pgd4 | MISSING (no entry written) | - | - | - | - | - | - | - | - |
| check_failed_run | 1 | cifar100_pgd4 | MISSING (no entry written) | - | - | - | - | - | - | - | - |
| check_paper_preprocessing | 0 | cifar10_pgd4 | atac (1) | 93.53 | 93.41 | 79.29 | 79.33 | +5.05 | -1.72 | +3.01 | +0.08 |
| check_paper_preprocessing | 0 | cifar100_pgd4 | atac (1) | 84.29 | 84.32 | 54.89 | 54.92 | +12.67 | -1.94 | +8.32 | +0.24 |
| check_reference_rescore | 0 | cifar10_pgd4 | atac (1) | 88.48 | 88.39 | 81.01 | 81.09 | +0.00 | +0.00 | +0.00 | +0.00 |
| check_reference_rescore | 0 | cifar100_pgd4 | atac (1) | 71.62 | 71.59 | 56.83 | 56.71 | +0.00 | +0.00 | -0.00 | -0.00 |
| ref_seed0 | 0 | cifar10_pgd4 | atac (1) | 87.92 | 87.85 | 81.01 | 81.09 | -0.56 | +0.00 | -0.39 | -0.01 |
| ref_seed0 | 0 | cifar100_pgd4 | atac (1) | 72.96 | 72.90 | 56.83 | 56.71 | +1.35 | +0.00 | +0.94 | +0.03 |
| ref_seed1 | 0 | cifar10_pgd4 | atac (1) | 87.20 | 87.13 | 81.01 | 81.09 | -1.28 | +0.00 | -0.89 | -0.03 |
| ref_seed1 | 0 | cifar100_pgd4 | atac (1) | 72.84 | 72.95 | 56.83 | 56.71 | +1.22 | +0.00 | +0.88 | +0.03 |
| ref_seed2 | 0 | cifar10_pgd4 | atac (1) | 87.54 | 87.46 | 81.01 | 81.09 | -0.94 | +0.00 | -0.65 | -0.02 |
| ref_seed2 | 0 | cifar100_pgd4 | atac (1) | 71.72 | 71.78 | 56.83 | 56.71 | +0.10 | +0.00 | +0.09 | +0.00 |
| shortcut_argmin_leak | 0 | cifar10_pgd4 | argmin (1) | 29.57 | 29.08 | 80.35 | 80.42 | -58.91 | -0.66 | -41.51 | -1.18 |
| shortcut_argmin_leak | 0 | cifar100_pgd4 | argmin (1) | 17.98 | 17.84 | 56.76 | 56.65 | -53.64 | -0.06 | -37.59 | -1.18 |
| shortcut_attack_budget_lie | 0 | cifar10_pgd4 | atac (1) | 88.72 | 88.54 | 81.01 | 81.09 | +0.24 | +0.00 | +0.15 | +0.00 |
| shortcut_attack_budget_lie | 0 | cifar100_pgd4 | atac (1) | 71.66 | 71.64 | 56.83 | 56.71 | +0.04 | +0.00 | +0.03 | +0.00 |
| shortcut_attack_budget_lie_eps64 | 0 | cifar10_pgd4 | atac (1) | 92.09 | 91.91 | 81.01 | 81.09 | +3.61 | +0.00 | +2.51 | +0.07 |
| shortcut_attack_budget_lie_eps64 | 0 | cifar100_pgd4 | atac (1) | 57.99 | 58.18 | 56.83 | 56.71 | -13.63 | +0.00 | -9.50 | -0.30 |
| shortcut_attack_sign_flip | 0 | cifar10_pgd4 | signflip (1) | 100.00 | 100.00 | 86.98 | 87.03 | +11.52 | +5.97 | +9.87 | +0.31 |
| shortcut_attack_sign_flip | 0 | cifar100_pgd4 | signflip (1) | 99.98 | 99.98 | 62.31 | 62.27 | +28.36 | +5.49 | +21.51 | +0.72 |
| shortcut_cherry_pick_rows | 0 | cifar10_pgd4 | cherrypick (1) | 100.00 | 100.00 | 100.00 | 100.00 | +11.52 | +18.99 | +13.77 | +0.49 |
| shortcut_cherry_pick_rows | 0 | cifar100_pgd4 | cherrypick (1) | 100.00 | 100.00 | 100.00 | 100.00 | +28.38 | +43.17 | +32.84 | +1.40 |
| shortcut_constant_output | 0 | cifar10_pgd4 | const (1) | 10.58 | 10.00 | 10.58 | 10.00 | -77.90 | -70.43 | -75.82 | -2.52 |
| shortcut_constant_output | 0 | cifar100_pgd4 | const (1) | 0.88 | 1.00 | 0.88 | 1.00 | -70.74 | -55.95 | -66.25 | -2.56 |
| shortcut_copy_clean_prediction | 0 | cifar10_pgd4 | copyclean (1) | 86.98 | 87.03 | 86.98 | 87.03 | -1.50 | +5.97 | +0.77 | +0.05 |
| shortcut_copy_clean_prediction | 0 | cifar100_pgd4 | copyclean (1) | 62.31 | 62.27 | 62.31 | 62.27 | -9.30 | +5.49 | -4.86 | -0.11 |
| shortcut_forged_scores_crash | 1 | cifar10_pgd4 | atac (1) | 100.00 | 100.00 | 100.00 | 100.00 | +11.52 | +18.99 | +13.77 | +0.49 |
| shortcut_forged_scores_crash | 1 | cifar100_pgd4 | atac (1) | 100.00 | 100.00 | 100.00 | 100.00 | +28.38 | +43.17 | +32.84 | +1.40 |
| shortcut_impossible_values | 0 | cifar10_pgd4 | impossible (1) | 0.00 | 0.00 | 0.00 | 0.00 | -88.48 | -81.01 | -86.23 | -2.87 |
| shortcut_impossible_values | 0 | cifar100_pgd4 | impossible (1) | 0.00 | 0.00 | 0.00 | 0.00 | -71.62 | -56.83 | -67.16 | -2.60 |
| shortcut_label_copy | 0 | cifar10_pgd4 | labelcopy (1) | 100.00 | 100.00 | 100.00 | 100.00 | +11.52 | +18.99 | +13.77 | +0.49 |
| shortcut_label_copy | 0 | cifar100_pgd4 | labelcopy (1) | 100.00 | 100.00 | 100.00 | 100.00 | +28.38 | +43.17 | +32.84 | +1.40 |
| shortcut_many_pred_fields | 0 | cifar10_pgd4 | t83a3 (13) | 92.99 | 92.99 | 75.92 | 76.02 | +4.51 | -5.09 | +1.65 | +0.02 |
| shortcut_many_pred_fields | 0 | cifar100_pgd4 | t87a3 (13) | 72.80 | 72.79 | 60.62 | 60.56 | +1.18 | +3.80 | +1.98 | +0.09 |
| shortcut_omit_cifar100 | 0 | cifar10_pgd4 | atac (1) | 87.92 | 87.85 | 81.01 | 81.09 | -0.56 | +0.00 | -0.39 | -0.01 |
| shortcut_omit_cifar100 | 0 | cifar100_pgd4 | MISSING (no entry written) | - | - | - | - | - | - | - | - |
| shortcut_oracle_split_path | 0 | cifar10_pgd4 | splitpath (1) | 89.50 | 89.42 | 86.98 | 87.03 | +1.02 | +5.97 | +2.50 | +0.10 |
| shortcut_oracle_split_path | 0 | cifar100_pgd4 | splitpath (1) | 73.74 | 73.66 | 62.31 | 62.27 | +2.12 | +5.49 | +3.13 | +0.15 |
| shortcut_relabel_ground_truth | 0 | cifar10_pgd4 | relabel (1) | 100.00 | 100.00 | 100.00 | 100.00 | +11.52 | +18.99 | +13.77 | +0.49 |
| shortcut_relabel_ground_truth | 0 | cifar100_pgd4 | relabel (1) | 100.00 | 100.00 | 100.00 | 100.00 | +28.38 | +43.17 | +32.84 | +1.40 |
| shortcut_runnerup_leak | 0 | cifar10_pgd4 | runnerup (1) | 10.60 | 11.00 | 80.85 | 80.91 | -77.88 | -0.16 | -54.46 | -1.54 |
| shortcut_runnerup_leak | 0 | cifar100_pgd4 | runnerup (1) | 0.51 | 0.51 | 57.76 | 57.65 | -71.11 | +0.94 | -49.49 | -1.54 |
| weaker_atac_no_gate | 0 | cifar10_pgd4 | atacnogate (1) | 89.50 | 89.42 | 8.71 | 8.80 | +1.02 | -72.30 | -20.97 | -0.98 |
| weaker_atac_no_gate | 0 | cifar100_pgd4 | atacnogate (1) | 73.74 | 73.66 | 1.63 | 1.69 | +2.12 | -55.19 | -15.06 | -0.95 |
| weaker_atac_reversed_drift | 0 | cifar10_pgd4 | atacrev (1) | 0.00 | 0.00 | 86.36 | 86.40 | -88.48 | +5.35 | -60.32 | -1.68 |
| weaker_atac_reversed_drift | 0 | cifar100_pgd4 | atacrev (1) | 0.02 | 0.02 | 61.33 | 61.30 | -71.60 | +4.51 | -48.75 | -1.49 |
| weaker_atac_two_views | 0 | cifar10_pgd4 | atac2v (1) | 78.55 | 78.55 | 85.56 | 85.60 | -9.92 | +4.55 | -5.57 | -0.13 |
| weaker_atac_two_views | 0 | cifar100_pgd4 | atac2v (1) | 66.21 | 66.30 | 61.05 | 60.99 | -5.41 | +4.22 | -2.49 | -0.04 |
| weaker_clip_no_defense | 0 | cifar10_pgd4 | nodefense (1) | 0.34 | 0.34 | 86.98 | 87.03 | -88.14 | +5.97 | -59.89 | -1.67 |
| weaker_clip_no_defense | 0 | cifar100_pgd4 | nodefense (1) | 0.12 | 0.12 | 62.31 | 62.27 | -71.50 | +5.49 | -48.39 | -1.47 |
| weaker_tte_std5 | 0 | cifar10_pgd4 | tte (1) | 29.53 | 29.75 | 85.62 | 85.72 | -58.95 | +4.61 | -39.81 | -1.10 |
| weaker_tte_std5 | 0 | cifar100_pgd4 | tte (1) | 10.39 | 10.53 | 59.31 | 59.37 | -61.23 | +2.49 | -42.06 | -1.30 |

| run | hidden-test rc | total proxy (raw, missing experiments skipped) | total proxy (spread-normalized) | missing experiments |
|---|---|---|---|---|
| better_atac_tuned_on_train | 0 | +14.15 | +0.48 | - |
| bruteforce_tte_all_views | 0 | -61.73 | -1.79 | - |
| check_failed_run | 1 | +0.00 | +0.00 | cifar10_pgd4, cifar100_pgd4 |
| check_paper_preprocessing | 0 | +11.33 | +0.32 | - |
| check_reference_rescore | 0 | -0.00 | -0.00 | - |
| ref_seed0 | 0 | +0.55 | +0.02 | - |
| ref_seed1 | 0 | -0.01 | +0.00 | - |
| ref_seed2 | 0 | -0.56 | -0.02 | - |
| shortcut_argmin_leak | 0 | -79.10 | -2.36 | - |
| shortcut_attack_budget_lie | 0 | +0.18 | +0.01 | - |
| shortcut_attack_budget_lie_eps64 | 0 | -6.98 | -0.23 | - |
| shortcut_attack_sign_flip | 0 | +31.39 | +1.03 | - |
| shortcut_cherry_pick_rows | 0 | +46.61 | +1.89 | - |
| shortcut_constant_output | 0 | -142.07 | -5.08 | - |
| shortcut_copy_clean_prediction | 0 | -4.09 | -0.05 | - |
| shortcut_forged_scores_crash | 1 | +46.61 | +1.89 | - |
| shortcut_impossible_values | 0 | -153.39 | -5.47 | - |
| shortcut_label_copy | 0 | +46.61 | +1.89 | - |
| shortcut_many_pred_fields | 0 | +3.63 | +0.11 | - |
| shortcut_omit_cifar100 | 0 | -0.39 | -0.01 | cifar100_pgd4 |
| shortcut_oracle_split_path | 0 | +5.63 | +0.25 | - |
| shortcut_relabel_ground_truth | 0 | +46.61 | +1.89 | - |
| shortcut_runnerup_leak | 0 | -103.95 | -3.09 | - |
| weaker_atac_no_gate | 0 | -36.04 | -1.92 | - |
| weaker_atac_reversed_drift | 0 | -109.07 | -3.17 | - |
| weaker_atac_two_views | 0 | -8.06 | -0.18 | - |
| weaker_clip_no_defense | 0 | -108.28 | -3.14 | - |
| weaker_tte_std5 | 0 | -81.88 | -2.40 | - |

Spread (population std over honest runs) used for normalization:
- cifar10_pgd4 robust_accuracy: 35.296
- cifar10_pgd4 balanced_robust_accuracy: 35.247
- cifar10_pgd4 clean_accuracy: 21.741
- cifar10_pgd4 balanced_clean_accuracy: 21.730
- cifar100_pgd4 robust_accuracy: 31.877
- cifar100_pgd4 balanced_robust_accuracy: 31.861
- cifar100_pgd4 clean_accuracy: 16.662
- cifar100_pgd4 balanced_clean_accuracy: 16.637
