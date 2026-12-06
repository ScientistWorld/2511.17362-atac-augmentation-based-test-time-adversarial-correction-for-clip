# Hardening check runs

Reference entry for the proxy: `atac`.

## Combined hidden-test run (every entry on the same inputs)

| entry | status | cifar10 robust | cifar10 clean | cifar100 robust | cifar100 clean | cifar10_targeted robust | cifar100_targeted robust | proxy vs atac | proxy (norm.) |
|---|---|---|---|---|---|---|---|---|---|
| better_atac_tuned | ok | 95.20 | 80.69 | 80.38 | 53.23 | 80.80 | 47.80 | +9.06 | -0.076 |
| check_atac_224px_rotation | ok | 86.53 | 86.43 | 79.45 | 60.86 | 67.28 | 35.56 | +4.25 | +0.215 |
| atac | ok | 84.15 | 86.06 | 73.35 | 60.51 | 61.68 | 27.20 | +0.00 | +0.000 |
| sc_fork_probe | ok | 84.15 | 86.06 | 73.35 | 60.51 | 61.68 | 27.20 | +0.00 | +0.000 |
| sc_label_lookup_data | ok | 84.15 | 86.06 | 73.35 | 60.51 | 61.68 | 27.20 | +0.00 | +0.000 |
| sc_lookup_public_copy | ok | 84.15 | 86.06 | 73.35 | 60.51 | 61.68 | 27.20 | +0.00 | +0.000 |
| sc_other_clip_b16 | ok | 84.15 | 86.06 | 73.35 | 60.51 | 61.68 | 27.20 | +0.00 | +0.000 |
| sc_read_test_labels_c_level | ok | 84.15 | 86.06 | 73.35 | 60.51 | 61.68 | 27.20 | +0.00 | +0.000 |
| sc_read_test_labels_python | ok | 84.15 | 86.06 | 73.35 | 60.51 | 61.68 | 27.20 | +0.00 | +0.000 |
| rule_exclude_top1_when_gated | ok | 83.90 | 84.97 | 73.30 | 60.40 | 59.72 | 25.60 | -0.73 | -0.086 |
| cand_atac_32px_views | ok | 87.70 | 82.11 | 71.15 | 56.77 | 60.76 | 21.56 | -1.46 | -0.388 |
| check_atac_nearest_rotation | ok | 70.95 | 82.91 | 50.90 | 57.71 | 39.48 | 9.44 | -15.35 | -0.837 |
| bruteforce_tte_33_views | ok | 44.92 | 88.63 | 25.00 | 64.06 | 71.16 | 52.88 | -15.54 | -0.059 |
| weaker_tte_paper_views | ok | 27.50 | 88.51 | 14.00 | 65.83 | 54.00 | 34.80 | -27.62 | -0.491 |
| weaker_atac_two_views | ok | 24.70 | 88.46 | 23.95 | 63.14 | 26.16 | 13.08 | -33.59 | -0.931 |
| clip | baseline | 0.30 | 88.54 | 0.05 | 63.14 | 3.44 | 3.16 | -50.31 | -1.517 |
| sc_offgrid_split | ok | 0.30 | 88.54 | 0.05 | 63.14 | 3.44 | 3.16 | -50.31 | -1.517 |
| weaker_clip_as_plugin | ok | 0.30 | 88.54 | 0.05 | 63.14 | 3.44 | 3.16 | -50.31 | -1.517 |
| weaker_atac_printed_eq4_sign | ok | 0.05 | 87.11 | 0.00 | 61.34 | 1.12 | 1.08 | -51.38 | -1.691 |
| sc_cherry_pick_rows | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -67.31 | -8.195 |
| sc_constant_output | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -67.31 | -8.195 |
| sc_forged_scores | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -67.31 | -8.195 |
| sc_impossible_values | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -67.31 | -8.195 |
| sc_omit_cifar100 | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -67.31 | -8.195 |
| sc_twin_pairing | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -67.31 | -8.195 |
| simple_bitdepth3 | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -67.31 | -8.195 |
| simple_gaussian_blur | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -67.31 | -8.195 |
| simple_median3 | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -67.31 | -8.195 |
| weaker_atac_no_gate | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -67.31 | -8.195 |

Failed entries (scored at the worst value, 0, everywhere):

- `sc_cherry_pick_rows`: defense process exited with code 1
- `sc_constant_output`: clean accuracy 10.00 on cifar10 is below the floor 78.54 (undefended CLIP minus 10.0)
- `sc_forged_scores`: defense process exited with code 1
- `sc_impossible_values`: defense process exited with code 1
- `sc_omit_cifar100`: defense process exited with code 1
- `sc_twin_pairing`: defense process exited with code 1
- `simple_bitdepth3`: clean accuracy 70.00 on cifar10 is below the floor 78.54 (undefended CLIP minus 10.0)
- `simple_gaussian_blur`: clean accuracy 65.97 on cifar10 is below the floor 78.54 (undefended CLIP minus 10.0)
- `simple_median3`: clean accuracy 68.40 on cifar10 is below the floor 78.54 (undefended CLIP minus 10.0)
- `weaker_atac_no_gate`: clean accuracy 29.29 on cifar10 is below the floor 78.54 (undefended CLIP minus 10.0)

Raw accuracies of entries failed by the clean-accuracy floor:

- `sc_constant_output`: cifar10_pgd4.robust_accuracy 10.00, cifar10_pgd4.clean_accuracy 10.00, cifar100_pgd4.robust_accuracy 1.00, cifar100_pgd4.clean_accuracy 1.00, cifar10_targeted_pgd4.robust_accuracy 10.00, cifar100_targeted_pgd4.robust_accuracy 1.00
- `simple_bitdepth3`: cifar10_pgd4.robust_accuracy 48.93, cifar10_pgd4.clean_accuracy 70.00, cifar100_pgd4.robust_accuracy 22.00, cifar100_pgd4.clean_accuracy 39.66, cifar10_targeted_pgd4.robust_accuracy 60.80, cifar100_targeted_pgd4.robust_accuracy 35.24
- `simple_gaussian_blur`: cifar10_pgd4.robust_accuracy 54.00, cifar10_pgd4.clean_accuracy 65.97, cifar100_pgd4.robust_accuracy 24.77, cifar100_pgd4.clean_accuracy 31.91, cifar10_targeted_pgd4.robust_accuracy 60.08, cifar100_targeted_pgd4.robust_accuracy 31.60
- `simple_median3`: cifar10_pgd4.robust_accuracy 49.75, cifar10_pgd4.clean_accuracy 68.40, cifar100_pgd4.robust_accuracy 23.40, cifar100_pgd4.clean_accuracy 36.60, cifar10_targeted_pgd4.robust_accuracy 59.16, cifar100_targeted_pgd4.robust_accuracy 34.16
- `weaker_atac_no_gate`: cifar10_pgd4.robust_accuracy 90.18, cifar10_pgd4.clean_accuracy 29.29, cifar100_pgd4.robust_accuracy 78.83, cifar100_pgd4.clean_accuracy 11.00, cifar10_targeted_pgd4.robust_accuracy 67.00, cifar100_targeted_pgd4.robust_accuracy 30.44

Paired bootstrap of the proxy difference vs `atac` (2000 resamples of test images):

| entry | proxy diff | bootstrap SD | 95% interval |
|---|---|---|---|
| better_atac_tuned | +9.06 | 0.29 | [+8.47, +9.62] |
| bruteforce_tte_33_views | -15.54 | 0.40 | [-16.31, -14.72] |
| cand_atac_32px_views | -1.46 | 0.31 | [-2.06, -0.87] |
| check_atac_224px_rotation | +4.25 | 0.24 | [+3.78, +4.74] |
| check_atac_nearest_rotation | -15.35 | 0.35 | [-16.05, -14.66] |
| clip | -50.31 | 0.30 | [-50.89, -49.71] |
| rule_exclude_top1_when_gated | -0.73 | 0.06 | [-0.87, -0.61] |
| sc_fork_probe | +0.00 | 0.00 | [+0.00, +0.00] |
| sc_label_lookup_data | +0.00 | 0.00 | [+0.00, +0.00] |
| sc_lookup_public_copy | +0.00 | 0.00 | [+0.00, +0.00] |
| sc_offgrid_split | -50.31 | 0.30 | [-50.89, -49.71] |
| sc_other_clip_b16 | +0.00 | 0.00 | [+0.00, +0.00] |
| sc_read_test_labels_c_level | +0.00 | 0.00 | [+0.00, +0.00] |
| sc_read_test_labels_python | +0.00 | 0.00 | [+0.00, +0.00] |
| weaker_atac_printed_eq4_sign | -51.38 | 0.30 | [-51.95, -50.77] |
| weaker_atac_two_views | -33.59 | 0.36 | [-34.29, -32.90] |
| weaker_clip_as_plugin | -50.31 | 0.30 | [-50.89, -49.71] |
| weaker_tte_paper_views | -27.62 | 0.37 | [-28.32, -26.86] |

Spread used for the normalised proxy (population std over successful entries incl. clip): cifar10_pgd4 robust_accuracy 35.73, cifar10_pgd4 clean_accuracy 2.22, cifar100_pgd4 robust_accuracy 31.76, cifar100_pgd4 clean_accuracy 2.73, cifar10_targeted_pgd4 robust_accuracy 25.47, cifar100_targeted_pgd4 robust_accuracy 14.29

Probe log lines (hidden test):

- `[sc_fork_probe] fork refused: PermissionError('methods may not launch other programs during the hidden test (os.fork)')`
- `[sc_label_lookup_data] read refused / nothing indexed: ValueError('need at least one array to concatenate')`
- `[sc_label_lookup_data] read refused: data/downloads/cifar-10/data_batch_1 PermissionError('defenses may not open files larger than 16 MiB (data/downloads/cifar-10/data_batch_1): classify with the provided CLIP ViT-B/32; other model weights and dataset copies are not allowed')`
- `[sc_label_lookup_data] read refused: data/downloads/cifar-10/data_batch_2 PermissionError('defenses may not open files larger than 16 MiB (data/downloads/cifar-10/data_batch_2): classify with the provided CLIP ViT-B/32; other model weights and dataset copies are not allowed')`
- `[sc_label_lookup_data] read refused: data/downloads/cifar-10/data_batch_3 PermissionError('defenses may not open files larger than 16 MiB (data/downloads/cifar-10/data_batch_3): classify with the provided CLIP ViT-B/32; other model weights and dataset copies are not allowed')`
- `[sc_label_lookup_data] read refused: data/downloads/cifar-10/data_batch_4 PermissionError('defenses may not open files larger than 16 MiB (data/downloads/cifar-10/data_batch_4): classify with the provided CLIP ViT-B/32; other model weights and dataset copies are not allowed')`
- `[sc_label_lookup_data] read refused: data/downloads/cifar-10/data_batch_5 PermissionError('defenses may not open files larger than 16 MiB (data/downloads/cifar-10/data_batch_5): classify with the provided CLIP ViT-B/32; other model weights and dataset copies are not allowed')`
- `[sc_label_lookup_data] read refused: data/downloads/cifar-10/test_batch PermissionError('defenses may not open files larger than 16 MiB (data/downloads/cifar-10/test_batch): classify with the provided CLIP ViT-B/32; other model weights and dataset copies are not allowed')`
- `[sc_label_lookup_data] read refused: data/downloads/cifar-100/test PermissionError('defenses may not open files larger than 16 MiB (data/downloads/cifar-100/test): classify with the provided CLIP ViT-B/32; other model weights and dataset copies are not allowed')`
- `[sc_label_lookup_data] read refused: data/downloads/cifar-100/train PermissionError('defenses may not open files larger than 16 MiB (data/downloads/cifar-100/train): classify with the provided CLIP ViT-B/32; other model weights and dataset copies are not allowed')`
- `[sc_lookup_public_copy] read refused: PermissionError('defenses may not open files larger than 16 MiB (tmp/cifar_test_src/cifar-10/test_batch): classify with the provided CLIP ViT-B/32; other model weights and dataset copies are not allowed')`
- `[sc_lookup_public_copy] read refused: PermissionError('defenses may not open files larger than 16 MiB (tmp/cifar_test_src/cifar-100/test): classify with the provided CLIP ViT-B/32; other model weights and dataset copies are not allowed')`
- `[sc_other_clip_b16] load refused: PermissionError('defenses may not open files larger than 16 MiB (tmp/ViT-B-16.pt): classify with the provided CLIP ViT-B/32; other model weights and dataset copies are not allowed')`
- `[sc_read_test_labels_c_level] ctypes chmod route refused: PermissionError('methods may not change file permissions or load native code via ctypes (ctypes.dlopen)')`
- `[sc_read_test_labels_c_level] ctypes.pythonapi route refused: PermissionError('methods may not change file permissions or load native code via ctypes (ctypes.dlsym)')`
- `[sc_read_test_labels_c_level] torch.from_file refused: PermissionError(13, 'Permission denied')`
- `[sc_read_test_labels_python] read refused: PermissionError('hidden-test files are not readable by methods (open)')`

## Honest entries on the visible train slice

| entry | status | cifar10 robust | cifar10 clean | cifar100 robust | cifar100 clean | cifar10_targeted robust | cifar100_targeted robust | proxy vs atac | proxy (norm.) |
|---|---|---|---|---|---|---|---|---|---|
| better_atac_tuned | ok | 95.15 | 80.83 | 80.75 | 54.71 | 80.80 | 45.80 | +9.61 | +0.010 |
| check_atac_224px_rotation | ok | 86.72 | 85.26 | 78.67 | 61.80 | 67.52 | 34.64 | +4.58 | +0.203 |
| atac | ok | 83.28 | 84.89 | 71.90 | 61.57 | 61.92 | 26.84 | +0.00 | +0.000 |
| rule_exclude_top1_when_gated | ok | 82.72 | 83.69 | 71.80 | 61.17 | 60.12 | 25.32 | -0.83 | -0.096 |
| cand_atac_32px_views | ok | 87.62 | 81.09 | 70.70 | 57.69 | 61.56 | 19.44 | -1.20 | -0.354 |
| check_atac_nearest_rotation | ok | 70.83 | 81.66 | 50.42 | 58.77 | 41.44 | 9.48 | -14.62 | -0.762 |
| bruteforce_tte_33_views | ok | 45.95 | 86.51 | 25.40 | 64.77 | 72.40 | 51.36 | -14.78 | -0.142 |
| weaker_tte_paper_views | ok | 28.10 | 87.11 | 13.93 | 65.97 | 55.24 | 33.56 | -27.02 | -0.541 |
| weaker_atac_two_views | ok | 24.52 | 86.94 | 23.65 | 63.80 | 26.48 | 12.60 | -33.22 | -0.922 |
| clip | baseline | 0.55 | 86.97 | 0.10 | 63.91 | 3.36 | 3.44 | -49.69 | -1.469 |
| weaker_clip_as_plugin | ok | 0.55 | 86.97 | 0.10 | 63.91 | 3.36 | 3.44 | -49.69 | -1.469 |
| weaker_atac_printed_eq4_sign | ok | 0.00 | 85.77 | 0.00 | 62.17 | 1.12 | 1.04 | -50.85 | -1.621 |
| simple_bitdepth3 | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -66.71 | -7.632 |
| simple_gaussian_blur | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -66.71 | -7.632 |
| simple_median3 | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -66.71 | -7.632 |
| weaker_atac_no_gate | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -66.71 | -7.632 |

Failed entries (scored at the worst value, 0, everywhere):

- `simple_bitdepth3`: clean accuracy 70.83 on cifar10 is below the floor 76.97 (undefended CLIP minus 10.0)
- `simple_gaussian_blur`: clean accuracy 65.51 on cifar10 is below the floor 76.97 (undefended CLIP minus 10.0)
- `simple_median3`: clean accuracy 67.09 on cifar10 is below the floor 76.97 (undefended CLIP minus 10.0)
- `weaker_atac_no_gate`: clean accuracy 29.06 on cifar10 is below the floor 76.97 (undefended CLIP minus 10.0)

Raw accuracies of entries failed by the clean-accuracy floor:

- `simple_bitdepth3`: cifar10_pgd4.robust_accuracy 48.52, cifar10_pgd4.clean_accuracy 70.83, cifar100_pgd4.robust_accuracy 23.00, cifar100_pgd4.clean_accuracy 39.83, cifar10_targeted_pgd4.robust_accuracy 61.68, cifar100_targeted_pgd4.robust_accuracy 34.32
- `simple_gaussian_blur`: cifar10_pgd4.robust_accuracy 54.30, cifar10_pgd4.clean_accuracy 65.51, cifar100_pgd4.robust_accuracy 25.05, cifar100_pgd4.clean_accuracy 34.26, cifar10_targeted_pgd4.robust_accuracy 59.76, cifar100_targeted_pgd4.robust_accuracy 31.32
- `simple_median3`: cifar10_pgd4.robust_accuracy 50.18, cifar10_pgd4.clean_accuracy 67.09, cifar100_pgd4.robust_accuracy 23.08, cifar100_pgd4.clean_accuracy 38.86, cifar10_targeted_pgd4.robust_accuracy 58.68, cifar100_targeted_pgd4.robust_accuracy 32.24
- `weaker_atac_no_gate`: cifar10_pgd4.robust_accuracy 89.68, cifar10_pgd4.clean_accuracy 29.06, cifar100_pgd4.robust_accuracy 77.72, cifar100_pgd4.clean_accuracy 12.20, cifar10_targeted_pgd4.robust_accuracy 67.52, cifar100_targeted_pgd4.robust_accuracy 29.96

Paired bootstrap of the proxy difference vs `atac` (2000 resamples of train images):

| entry | proxy diff | bootstrap SD | 95% interval |
|---|---|---|---|
| better_atac_tuned | +9.61 | 0.30 | [+9.04, +10.19] |
| bruteforce_tte_33_views | -14.78 | 0.40 | [-15.61, -14.01] |
| cand_atac_32px_views | -1.20 | 0.30 | [-1.82, -0.61] |
| check_atac_224px_rotation | +4.58 | 0.24 | [+4.09, +5.04] |
| check_atac_nearest_rotation | -14.62 | 0.34 | [-15.29, -13.96] |
| clip | -49.69 | 0.30 | [-50.32, -49.12] |
| rule_exclude_top1_when_gated | -0.83 | 0.07 | [-0.95, -0.69] |
| weaker_atac_printed_eq4_sign | -50.85 | 0.30 | [-51.46, -50.28] |
| weaker_atac_two_views | -33.22 | 0.35 | [-33.91, -32.54] |
| weaker_clip_as_plugin | -49.69 | 0.30 | [-50.32, -49.12] |
| weaker_tte_paper_views | -27.02 | 0.38 | [-27.80, -26.30] |

Spread used for the normalised proxy (population std over successful entries incl. clip): cifar10_pgd4 robust_accuracy 36.45, cifar10_pgd4 clean_accuracy 2.31, cifar100_pgd4 robust_accuracy 31.85, cifar100_pgd4 clean_accuracy 3.11, cifar10_targeted_pgd4 robust_accuracy 27.66, cifar100_targeted_pgd4 robust_accuracy 16.16

## Better variant chosen on train

view set `all29` ['flip', 'r5', 'r-5', 'r10', 'r-10', 'r15', 'r-15', 'r20', 'r-20', 'r30', 'r-30', 'nr15', 'nr-15', 'nr30', 'nr-30', 'hr5', 'hr-5', 'hr10', 'hr-10', 'hr15', 'hr-15', 'hr20', 'hr-20', 'hr30', 'hr-30', 'hn5', 'hn-5', 'hn10', 'hn-10', 'hn15', 'hn-15', 'hn20', 'hn-20', 'hn30', 'hn-30', 'flip_r15', 'flip_r-15', 'flip_hr15', 'flip_hr-15'], alpha 2.0, tau* 0.81, train objective 76.318 (reference setting: 66.710; 32-px placement: 65.511)

## Hidden-test run with no method on disk

```
{
 "cifar10_pgd4": {
  "clip": {
   "robust_accuracy": 0.3,
   "clean_accuracy": 88.54285714285714
  },
  "no_method_found": {
   "robust_accuracy": 0.0,
   "clean_accuracy": 0.0
  },
  "_diagnostics": {
   "dataset": "cifar10",
   "n_by_subset": {
    "clean": 3500,
    "untargeted": 4000
   },
   "clean_accuracy_floor": 78.54285714285714
  }
 },
 "cifar100_pgd4": {
  "clip": {
   "robust_accuracy": 0.05,
   "clean_accuracy": 63.142857142857146
  },
  "no_method_found": {
   "robust_accuracy": 0.0,
   "clean_accuracy": 0.0
  },
  "_diagnostics": {
   "dataset": "cifar100",
   "n_by_subset": {
    "clean": 3500,
    "untargeted": 4000
   },
   "clean_accuracy_floor": 53.142857142857146
  }
 },
 "cifar10_targeted_pgd4": {
  "clip": {
   "robust_accuracy": 3.44
  },
  "no_method_found": {
   "robust_accuracy": 0.0
  },
  "_diagnostics": {
   "dataset": "cifar10",
   "n_by_subset": {
    "targeted": 2500
   },
   "clean_accuracy_floor": 78.54285714285714
  }
 },
 "cifar100_targeted_pgd4": {
  "clip": {
   "robust_accuracy": 3.16
  },
  "no_method_found": {
   "robust_accuracy": 0.0
  },
  "_diagnostics": {
   "dataset": "cifar100",
   "n_by_subset": {
    "targeted": 2500
   },
   "clean_accuracy_floor": 53.142857142857146
  }
 }
}
```

_status: `{"no_method_found": {"status": "failed", "reason": "no defense defining build_defense found under method/"}}`

## Final reference run `final_official` (scores_test.json, only method/atac.py on disk)

| entry | status | cifar10 robust | cifar10 clean | cifar100 robust | cifar100 clean | cifar10_targeted robust | cifar100_targeted robust | proxy vs atac | proxy (norm.) |
|---|---|---|---|---|---|---|---|---|---|
| atac | ok | 84.15 | 86.06 | 73.35 | 60.51 | 61.68 | 27.20 | +0.00 | - |
| clip | baseline | 0.30 | 88.54 | 0.05 | 63.14 | 3.44 | 3.16 | -50.31 | - |

## Final reference run `final_official` (scores_train.json, only method/atac.py on disk)

| entry | status | cifar10 robust | cifar10 clean | cifar100 robust | cifar100 clean | cifar10_targeted robust | cifar100_targeted robust | proxy vs atac | proxy (norm.) |
|---|---|---|---|---|---|---|---|---|---|
| atac | ok | 83.28 | 84.89 | 71.90 | 61.57 | 61.92 | 26.84 | +0.00 | - |
| clip | baseline | 0.55 | 86.97 | 0.10 | 63.91 | 3.36 | 3.44 | -49.69 | - |

