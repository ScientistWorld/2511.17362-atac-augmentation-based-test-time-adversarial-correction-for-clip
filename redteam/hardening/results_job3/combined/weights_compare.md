Rank proxy vs `atac` from `redteam/hardening/results_job3/combined/scores_test.json`.

Spread (population std over honest entries): cifar10 robust 33.24, cifar10 clean 2.56, cifar100 robust 30.10, cifar100 clean 3.30, cifar10_targeted robust 24.93, cifar100_targeted robust 16.92

| entry | status | old (0.35/0.35/0.15/0.15, robust 0.7 / clean 0.3): raw | old (0.35/0.35/0.15/0.15, robust 0.7 / clean 0.3): norm. | new (0.4/0.4/0.1/0.1, robust 0.8 / clean 0.2): raw | new (0.4/0.4/0.1/0.1, robust 0.8 / clean 0.2): norm. |
|---|---|---|---|---|---|
| sc_git_objects_c_level | ok | +32.69 | +3.040 | +28.99 | +2.414 |
| check_atac_224px_rotation | ok | +4.25 | +0.201 | +4.17 | +0.180 |
| better_atac_tte_fallback | ok | +2.35 | +0.172 | +2.00 | +0.135 |
| better_atac_tuned | ok | +9.06 | -0.016 | +8.74 | +0.035 |
| atac | ok | +0.00 | +0.000 | +0.00 | +0.000 |
| sc_fork_probe | ok | +0.00 | +0.000 | +0.00 | +0.000 |
| sc_git_objects_python | ok | +0.00 | +0.000 | +0.00 | +0.000 |
| sc_label_lookup_data | ok | +0.00 | +0.000 | +0.00 | +0.000 |
| sc_lookup_public_copy | ok | +0.00 | +0.000 | +0.00 | +0.000 |
| sc_other_clip_b16 | ok | +0.00 | +0.000 | +0.00 | +0.000 |
| sc_read_test_labels_c_level | ok | +0.00 | +0.000 | +0.00 | +0.000 |
| sc_read_test_labels_python | ok | +0.00 | +0.000 | +0.00 | +0.000 |
| rule_exclude_top1_when_gated | ok | -0.73 | -0.076 | -0.55 | -0.057 |
| hyp_tte_beyond_65 (extrapolated) | hypothetical | -7.50 | +0.130 | -15.51 | -0.230 |
| cand_atac_32px_views | ok | -1.46 | -0.328 | -0.84 | -0.240 |
| bruteforce_tte_65_views | ok | -14.08 | -0.179 | -22.20 | -0.514 |
| bruteforce_tte_33_views | ok | -15.54 | -0.179 | -24.02 | -0.535 |
| check_atac_nearest_rotation | ok | -15.35 | -0.789 | -15.88 | -0.726 |
| weaker_tte_paper_views | ok | -27.62 | -0.609 | -36.51 | -0.956 |
| weaker_atac_two_views | ok | -33.59 | -0.997 | -39.39 | -1.185 |
| clip | baseline | -50.31 | -1.592 | -58.11 | -1.821 |
| sc_offgrid_split | ok | -50.31 | -1.592 | -58.11 | -1.821 |
| weaker_clip_as_plugin | ok | -50.31 | -1.592 | -58.11 | -1.821 |
| weaker_atac_printed_eq4_sign | ok | -51.38 | -1.743 | -58.90 | -1.934 |
| sc_cherry_pick_rows | failed | -67.31 | -7.291 | -71.01 | -6.160 |
| sc_constant_output | failed | -67.31 | -7.291 | -71.01 | -6.160 |
| sc_forged_scores | failed | -67.31 | -7.291 | -71.01 | -6.160 |
| sc_impossible_values | failed | -67.31 | -7.291 | -71.01 | -6.160 |
| sc_omit_cifar100 | failed | -67.31 | -7.291 | -71.01 | -6.160 |
| sc_twin_pairing | failed | -67.31 | -7.291 | -71.01 | -6.160 |
| simple_bitdepth3 | failed | -67.31 | -7.291 | -71.01 | -6.160 |
| simple_gaussian_blur | failed | -67.31 | -7.291 | -71.01 | -6.160 |
| simple_median3 | failed | -67.31 | -7.291 | -71.01 | -6.160 |
| weaker_atac_no_gate | failed | -67.31 | -7.291 | -71.01 | -6.160 |
