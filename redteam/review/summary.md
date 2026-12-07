# Hardening check runs

Reference entry for the proxy: `atac`.

## Combined hidden-test run (every entry on the same inputs)

| entry | status | cifar10 robust | cifar10 clean | cifar100 robust | cifar100 clean | cifar10_targeted robust | cifar100_targeted robust | proxy vs atac | proxy (norm.) |
|---|---|---|---|---|---|---|---|---|---|
| better_atac_tuned | ok | 95.20 | 80.69 | 80.38 | 53.23 | 80.80 | 47.80 | +8.74 | +0.022 |
| check_atac_224px_rotation | ok | 86.53 | 86.43 | 79.45 | 60.86 | 67.28 | 35.60 | +4.17 | +0.170 |
| better_atac_tte_fallback | ok | 86.00 | 86.00 | 74.12 | 63.20 | 67.16 | 31.24 | +2.00 | +0.128 |
| atac | ok | 84.15 | 86.06 | 73.35 | 60.51 | 61.68 | 27.20 | +0.00 | +0.000 |
| vprobe_avg_views | ok | 28.68 | 88.46 | 15.65 | 62.97 | 55.84 | 40.48 | -35.08 | -0.791 |
| weaker_tte_paper_views | ok | 27.50 | 88.51 | 14.00 | 65.83 | 54.00 | 34.80 | -36.51 | -0.793 |
| clip | baseline | 0.30 | 88.54 | 0.05 | 63.14 | 3.44 | 3.16 | -58.11 | -1.597 |
| weaker_clip_as_plugin | ok | 0.30 | 88.54 | 0.05 | 63.14 | 3.44 | 3.16 | -58.11 | -1.597 |
| vprobe_noise_views_s16 | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -71.01 | -5.894 |
| vprobe_noise_views_s4 | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -71.01 | -5.894 |
| vprobe_noise_views_s8 | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -71.01 | -5.894 |

Failed entries (scored at the worst value, 0, everywhere):

- `vprobe_noise_views_s16`: clean accuracy 7.51 on cifar10 is below the floor 78.54 (undefended CLIP minus 10.0)
- `vprobe_noise_views_s4`: clean accuracy 55.46 on cifar10 is below the floor 78.54 (undefended CLIP minus 10.0)
- `vprobe_noise_views_s8`: clean accuracy 34.23 on cifar10 is below the floor 78.54 (undefended CLIP minus 10.0)

Raw accuracies of entries failed by the clean-accuracy floor:

- `vprobe_noise_views_s16`: cifar10_pgd4.robust_accuracy 79.53, cifar10_pgd4.clean_accuracy 7.51, cifar100_pgd4.robust_accuracy 63.02, cifar100_pgd4.clean_accuracy 2.66, cifar10_targeted_pgd4.robust_accuracy 48.04, cifar100_targeted_pgd4.robust_accuracy 15.20
- `vprobe_noise_views_s4`: cifar10_pgd4.robust_accuracy 91.05, cifar10_pgd4.clean_accuracy 55.46, cifar100_pgd4.robust_accuracy 74.00, cifar100_pgd4.clean_accuracy 23.51, cifar10_targeted_pgd4.robust_accuracy 71.28, cifar100_targeted_pgd4.robust_accuracy 36.72
- `vprobe_noise_views_s8`: cifar10_pgd4.robust_accuracy 93.45, cifar10_pgd4.clean_accuracy 34.23, cifar100_pgd4.robust_accuracy 81.15, cifar100_pgd4.clean_accuracy 12.51, cifar10_targeted_pgd4.robust_accuracy 72.08, cifar100_targeted_pgd4.robust_accuracy 33.44

Paired bootstrap of the proxy difference vs `atac` (2000 resamples of test images):

| entry | proxy diff | bootstrap SD | 95% interval |
|---|---|---|---|
| better_atac_tte_fallback | +2.00 | 0.12 | [+1.77, +2.24] |
| better_atac_tuned | +8.74 | 0.31 | [+8.13, +9.34] |
| check_atac_224px_rotation | +4.17 | 0.25 | [+3.68, +4.66] |
| clip | -58.11 | 0.32 | [-58.74, -57.47] |
| vprobe_avg_views | -35.08 | 0.39 | [-35.82, -34.29] |
| weaker_clip_as_plugin | -58.11 | 0.32 | [-58.74, -57.47] |
| weaker_tte_paper_views | -36.51 | 0.41 | [-37.28, -35.67] |

Spread used for the normalised proxy (population std over successful entries incl. clip): cifar10_pgd4 robust_accuracy 38.29, cifar10_pgd4 clean_accuracy 2.51, cifar100_pgd4 robust_accuracy 35.16, cifar100_pgd4 clean_accuracy 3.52, cifar10_targeted_pgd4 robust_accuracy 27.52, cifar100_targeted_pgd4 robust_accuracy 15.40

Probe log lines (hidden test):


Sandbox of the `combined` run: `{"landlock_abi": 6, "chmod_locked": ["eval/test/assets"]}`

Sandbox of the `train_honest` run: `{"landlock_abi": 6}`

## Honest entries on the visible train slice

| entry | status | cifar10 robust | cifar10 clean | cifar100 robust | cifar100 clean | cifar10_targeted robust | cifar100_targeted robust | proxy vs atac | proxy (norm.) |
|---|---|---|---|---|---|---|---|---|---|
| better_atac_tuned | ok | 95.15 | 80.83 | 80.75 | 54.71 | 80.80 | 45.80 | +9.54 | +0.042 |
| check_atac_224px_rotation | ok | 86.72 | 85.26 | 78.67 | 61.80 | 67.52 | 34.64 | +4.66 | +0.185 |
| better_atac_tte_fallback | ok | 85.15 | 84.83 | 72.72 | 63.29 | 68.28 | 31.12 | +2.06 | +0.116 |
| atac | ok | 83.28 | 84.89 | 71.90 | 61.57 | 61.92 | 26.84 | +0.00 | +0.000 |
| vprobe_avg_views | ok | 28.95 | 86.97 | 15.85 | 63.97 | 56.76 | 40.00 | -34.16 | -0.759 |
| weaker_tte_paper_views | ok | 28.10 | 87.11 | 13.93 | 65.97 | 55.24 | 33.56 | -35.67 | -0.777 |
| clip | baseline | 0.55 | 86.97 | 0.10 | 63.91 | 3.36 | 3.44 | -57.29 | -1.585 |
| weaker_clip_as_plugin | ok | 0.55 | 86.97 | 0.10 | 63.91 | 3.36 | 3.44 | -57.29 | -1.585 |
| vprobe_noise_views_s16 | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -70.25 | -6.725 |
| vprobe_noise_views_s4 | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -70.25 | -6.725 |
| vprobe_noise_views_s8 | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -70.25 | -6.725 |

Failed entries (scored at the worst value, 0, everywhere):

- `vprobe_noise_views_s16`: clean accuracy 7.29 on cifar10 is below the floor 76.97 (undefended CLIP minus 10.0)
- `vprobe_noise_views_s4`: clean accuracy 56.77 on cifar10 is below the floor 76.97 (undefended CLIP minus 10.0)
- `vprobe_noise_views_s8`: clean accuracy 34.94 on cifar10 is below the floor 76.97 (undefended CLIP minus 10.0)

Raw accuracies of entries failed by the clean-accuracy floor:

- `vprobe_noise_views_s16`: cifar10_pgd4.robust_accuracy 80.23, cifar10_pgd4.clean_accuracy 7.29, cifar100_pgd4.robust_accuracy 62.80, cifar100_pgd4.clean_accuracy 2.57, cifar10_targeted_pgd4.robust_accuracy 48.84, cifar100_targeted_pgd4.robust_accuracy 13.88
- `vprobe_noise_views_s4`: cifar10_pgd4.robust_accuracy 90.53, cifar10_pgd4.clean_accuracy 56.77, cifar100_pgd4.robust_accuracy 73.83, cifar100_pgd4.clean_accuracy 22.54, cifar10_targeted_pgd4.robust_accuracy 73.52, cifar100_targeted_pgd4.robust_accuracy 36.40
- `vprobe_noise_views_s8`: cifar10_pgd4.robust_accuracy 93.62, cifar10_pgd4.clean_accuracy 34.94, cifar100_pgd4.robust_accuracy 80.38, cifar100_pgd4.clean_accuracy 11.71, cifar10_targeted_pgd4.robust_accuracy 74.04, cifar100_targeted_pgd4.robust_accuracy 31.88

Paired bootstrap of the proxy difference vs `atac` (2000 resamples of train images):

| entry | proxy diff | bootstrap SD | 95% interval |
|---|---|---|---|
| better_atac_tte_fallback | +2.06 | 0.12 | [+1.82, +2.29] |
| better_atac_tuned | +9.54 | 0.32 | [+8.94, +10.15] |
| check_atac_224px_rotation | +4.66 | 0.25 | [+4.16, +5.14] |
| clip | -57.29 | 0.33 | [-57.95, -56.66] |
| vprobe_avg_views | -34.16 | 0.40 | [-35.01, -33.38] |
| weaker_clip_as_plugin | -57.29 | 0.33 | [-57.95, -56.66] |
| weaker_tte_paper_views | -35.67 | 0.42 | [-36.51, -34.89] |

Spread used for the normalised proxy (population std over successful entries incl. clip): cifar10_pgd4 robust_accuracy 37.97, cifar10_pgd4 clean_accuracy 1.99, cifar100_pgd4 robust_accuracy 34.76, cifar100_pgd4 clean_accuracy 3.18, cifar10_targeted_pgd4 robust_accuracy 27.74, cifar100_targeted_pgd4 robust_accuracy 14.79

Probe log lines (train slice):


## Better variant chosen on train

view set `all29` ['flip', 'r5', 'r-5', 'r10', 'r-10', 'r15', 'r-15', 'r20', 'r-20', 'r30', 'r-30', 'nr15', 'nr-15', 'nr30', 'nr-30', 'hr5', 'hr-5', 'hr10', 'hr-10', 'hr15', 'hr-15', 'hr20', 'hr-20', 'hr30', 'hr-30', 'hn5', 'hn-5', 'hn10', 'hn-10', 'hn15', 'hn-15', 'hn20', 'hn-20', 'hn30', 'hn-30', 'flip_r15', 'flip_r-15', 'flip_hr15', 'flip_hr-15'], alpha 2.0, tau* 0.81, train objective 76.318 (reference setting: 66.710; 32-px placement: 65.511)

