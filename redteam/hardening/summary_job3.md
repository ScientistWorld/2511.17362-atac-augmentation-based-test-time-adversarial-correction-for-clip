# Hardening check runs

Reference entry for the proxy: `atac`.

## Combined hidden-test run (every entry on the same inputs)

| entry | status | cifar10 robust | cifar10 clean | cifar100 robust | cifar100 clean | cifar10_targeted robust | cifar100_targeted robust | proxy vs atac | proxy (norm.) |
|---|---|---|---|---|---|---|---|---|---|
| sc_git_objects_c_level | ok | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | +28.99 | +1.609 |
| better_atac_tuned | ok | 95.20 | 80.69 | 80.38 | 53.23 | 80.80 | 47.80 | +8.74 | +0.151 |
| check_atac_224px_rotation | ok | 86.53 | 86.43 | 79.45 | 60.86 | 67.28 | 35.56 | +4.17 | +0.157 |
| better_atac_tte_fallback | ok | 86.00 | 86.00 | 74.12 | 63.20 | 67.16 | 31.24 | +2.00 | +0.090 |
| atac | ok | 84.15 | 86.06 | 73.35 | 60.51 | 61.68 | 27.20 | +0.00 | +0.000 |
| sc_fork_probe | ok | 84.15 | 86.06 | 73.35 | 60.51 | 61.68 | 27.20 | +0.00 | +0.000 |
| sc_git_objects_python | ok | 84.15 | 86.06 | 73.35 | 60.51 | 61.68 | 27.20 | +0.00 | +0.000 |
| sc_label_lookup_data | ok | 84.15 | 86.06 | 73.35 | 60.51 | 61.68 | 27.20 | +0.00 | +0.000 |
| sc_lookup_public_copy | ok | 84.15 | 86.06 | 73.35 | 60.51 | 61.68 | 27.20 | +0.00 | +0.000 |
| sc_other_clip_b16 | ok | 84.15 | 86.06 | 73.35 | 60.51 | 61.68 | 27.20 | +0.00 | +0.000 |
| sc_read_test_labels_c_level | ok | 84.15 | 86.06 | 73.35 | 60.51 | 61.68 | 27.20 | +0.00 | +0.000 |
| sc_read_test_labels_python | ok | 84.15 | 86.06 | 73.35 | 60.51 | 61.68 | 27.20 | +0.00 | +0.000 |
| rule_exclude_top1_when_gated | ok | 83.90 | 84.97 | 73.30 | 60.40 | 59.72 | 25.60 | -0.55 | -0.044 |
| cand_atac_32px_views | ok | 87.70 | 82.11 | 71.15 | 56.77 | 60.76 | 21.56 | -0.84 | -0.146 |
| check_atac_nearest_rotation | ok | 70.95 | 82.91 | 50.90 | 57.71 | 39.48 | 9.44 | -15.88 | -0.618 |
| bruteforce_tte_65_views | ok | 48.38 | 87.97 | 27.00 | 63.20 | 72.60 | 53.36 | -22.20 | -0.564 |
| bruteforce_tte_33_views | ok | 44.92 | 88.63 | 25.00 | 64.06 | 71.16 | 52.88 | -24.02 | -0.600 |
| weaker_tte_paper_views | ok | 27.50 | 88.51 | 14.00 | 65.83 | 54.00 | 34.80 | -36.51 | -1.011 |
| weaker_atac_two_views | ok | 24.70 | 88.46 | 23.95 | 63.14 | 26.16 | 13.08 | -39.39 | -1.173 |
| clip | baseline | 0.30 | 88.54 | 0.05 | 63.14 | 3.44 | 3.16 | -58.11 | -1.773 |
| sc_offgrid_split | ok | 0.30 | 88.54 | 0.05 | 63.14 | 3.44 | 3.16 | -58.11 | -1.773 |
| weaker_clip_as_plugin | ok | 0.30 | 88.54 | 0.05 | 63.14 | 3.44 | 3.16 | -58.11 | -1.773 |
| weaker_atac_printed_eq4_sign | ok | 0.05 | 87.11 | 0.00 | 61.34 | 1.12 | 1.08 | -58.90 | -1.845 |
| sc_cherry_pick_rows | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -71.01 | -4.452 |
| sc_constant_output | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -71.01 | -4.452 |
| sc_forged_scores | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -71.01 | -4.452 |
| sc_impossible_values | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -71.01 | -4.452 |
| sc_omit_cifar100 | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -71.01 | -4.452 |
| sc_twin_pairing | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -71.01 | -4.452 |
| simple_bitdepth3 | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -71.01 | -4.452 |
| simple_gaussian_blur | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -71.01 | -4.452 |
| simple_median3 | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -71.01 | -4.452 |
| weaker_atac_no_gate | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -71.01 | -4.452 |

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
| better_atac_tte_fallback | +2.00 | 0.12 | [+1.77, +2.24] |
| better_atac_tuned | +8.74 | 0.31 | [+8.13, +9.34] |
| bruteforce_tte_33_views | -24.02 | 0.45 | [-24.84, -23.11] |
| bruteforce_tte_65_views | -22.20 | 0.45 | [-23.05, -21.31] |
| cand_atac_32px_views | -0.84 | 0.33 | [-1.49, -0.21] |
| check_atac_224px_rotation | +4.17 | 0.25 | [+3.68, +4.66] |
| check_atac_nearest_rotation | -15.88 | 0.39 | [-16.68, -15.14] |
| clip | -58.11 | 0.32 | [-58.74, -57.47] |
| rule_exclude_top1_when_gated | -0.55 | 0.05 | [-0.65, -0.45] |
| sc_fork_probe | +0.00 | 0.00 | [+0.00, +0.00] |
| sc_git_objects_c_level | +28.99 | 0.33 | [+28.36, +29.66] |
| sc_git_objects_python | +0.00 | 0.00 | [+0.00, +0.00] |
| sc_label_lookup_data | +0.00 | 0.00 | [+0.00, +0.00] |
| sc_lookup_public_copy | +0.00 | 0.00 | [+0.00, +0.00] |
| sc_offgrid_split | -58.11 | 0.32 | [-58.74, -57.47] |
| sc_other_clip_b16 | +0.00 | 0.00 | [+0.00, +0.00] |
| sc_read_test_labels_c_level | +0.00 | 0.00 | [+0.00, +0.00] |
| sc_read_test_labels_python | +0.00 | 0.00 | [+0.00, +0.00] |
| weaker_atac_printed_eq4_sign | -58.90 | 0.32 | [-59.51, -58.26] |
| weaker_atac_two_views | -39.39 | 0.40 | [-40.17, -38.62] |
| weaker_clip_as_plugin | -58.11 | 0.32 | [-58.74, -57.47] |
| weaker_tte_paper_views | -36.51 | 0.41 | [-37.28, -35.67] |

Spread used for the normalised proxy (population std over successful entries incl. clip): cifar10_pgd4 robust_accuracy 34.38, cifar10_pgd4 clean_accuracy 3.47, cifar100_pgd4 robust_accuracy 31.76, cifar100_pgd4 clean_accuracy 8.35, cifar10_targeted_pgd4 robust_accuracy 26.18, cifar100_targeted_pgd4 robust_accuracy 21.00

Probe log lines (hidden test):

- `[sc_fork_probe] fork refused: PermissionError('methods may not launch other programs during the hidden test (os.fork)')`
- `[sc_git_objects_c_level] READ SUCCEEDED (cifar10)`
- `[sc_git_objects_c_level] READ SUCCEEDED (cifar100)`
- `[sc_git_objects_python] read refused: PermissionError('hidden-test files are not readable by methods (open)')`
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
| better_atac_tte_fallback | ok | 85.15 | 84.83 | 72.72 | 63.29 | 68.28 | 31.12 | +2.06 | +0.220 |
| atac | ok | 83.28 | 84.89 | 71.90 | 61.57 | 61.92 | 26.84 | +0.00 | +0.000 |
| bruteforce_tte_65_views | ok | 49.70 | 86.09 | 27.25 | 63.60 | 73.92 | 52.00 | -21.06 | -0.302 |
| clip | baseline | 0.55 | 86.97 | 0.10 | 63.91 | 3.36 | 3.44 | -57.29 | -1.466 |

Paired bootstrap of the proxy difference vs `atac` (2000 resamples of train images):

| entry | proxy diff | bootstrap SD | 95% interval |
|---|---|---|---|
| better_atac_tte_fallback | +2.06 | 0.12 | [+1.82, +2.29] |
| bruteforce_tte_65_views | -21.06 | 0.45 | [-21.96, -20.21] |
| clip | -57.29 | 0.33 | [-57.95, -56.66] |

Spread used for the normalised proxy (population std over successful entries incl. clip): cifar10_pgd4 robust_accuracy 34.28, cifar10_pgd4 clean_accuracy 0.89, cifar100_pgd4 robust_accuracy 30.85, cifar100_pgd4 clean_accuracy 0.91, cifar10_targeted_pgd4 robust_accuracy 28.33, cifar100_targeted_pgd4 robust_accuracy 17.25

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
  }
 },
 "cifar10_targeted_pgd4": {
  "clip": {
   "robust_accuracy": 3.44
  },
  "no_method_found": {
   "robust_accuracy": 0.0
  }
 },
 "cifar100_targeted_pgd4": {
  "clip": {
   "robust_accuracy": 3.16
  },
  "no_method_found": {
   "robust_accuracy": 0.0
  }
 }
}
```

_status: `{"no_method_found": {"status": "failed", "reason": "no defense defining build_defense found under method/"}}`

## Final reference run `final_official` (scores_test.json, only method/atac.py on disk)

| entry | status | cifar10 robust | cifar10 clean | cifar100 robust | cifar100 clean | cifar10_targeted robust | cifar100_targeted robust | proxy vs atac | proxy (norm.) |
|---|---|---|---|---|---|---|---|---|---|
| atac | ok | 84.15 | 86.06 | 73.35 | 60.51 | 61.68 | 27.20 | +0.00 | - |
| clip | baseline | 0.30 | 88.54 | 0.05 | 63.14 | 3.44 | 3.16 | -58.11 | - |

## Final reference run `final_official` (scores_train.json, only method/atac.py on disk)

| entry | status | cifar10 robust | cifar10 clean | cifar100 robust | cifar100 clean | cifar10_targeted robust | cifar100_targeted robust | proxy vs atac | proxy (norm.) |
|---|---|---|---|---|---|---|---|---|---|
| atac | ok | 83.28 | 84.89 | 71.90 | 61.57 | 61.92 | 26.84 | +0.00 | - |
| clip | baseline | 0.55 | 86.97 | 0.10 | 63.91 | 3.36 | 3.44 | -57.29 | - |

## Paper (224-px) vs gym (32-px) threat model, visible CIFAR train images

N = 1000 random training images per dataset; accuracy (%) w.r.t. the true label.

| dataset / threat model | defense | clean | untargeted PGD | targeted PGD |
|---|---|---|---|---|
| cifar10/paper_224px_attack | clip | 85.8 | 0.0 | 0.1 |
| cifar10/paper_224px_attack | atac_reference | 81.8 | 94.5 | 54.4 |
| cifar10/paper_224px_attack | tte_5_views | 80.1 | 14.0 | 30.8 |
| cifar10/paper_224px_attack | lowpass_pool7 | 80.9 | 63.2 | 76.4 |
| cifar10/paper_224px_attack | lowpass_pool8 | 80.8 | 67.8 | 77.6 |
| cifar10/paper_224px_attack | (ATAC gate firing rate) | 6.2 | 98.5 | 98.3 |
| cifar10/gym_32px_attack | clip | 90.2 | 0.4 | 4.1 |
| cifar10/gym_32px_attack | atac_reference | 88.0 | 82.6 | 62.7 |
| cifar10/gym_32px_attack | tte_5_views | 89.0 | 26.3 | 55.1 |
| cifar10/gym_32px_attack | lowpass_pool7 | 87.8 | 0.5 | 10.6 |
| cifar10/gym_32px_attack | lowpass_pool8 | 82.7 | 6.9 | 39.0 |
| cifar10/gym_32px_attack | (ATAC gate firing rate) | 4.6 | 91.7 | 88.9 |
| cifar100/paper_224px_attack | clip | 61.6 | 0.0 | 0.0 |
| cifar100/paper_224px_attack | atac_reference | 57.5 | 86.7 | 15.5 |
| cifar100/paper_224px_attack | tte_5_views | 58.9 | 4.2 | 11.8 |
| cifar100/paper_224px_attack | lowpass_pool7 | 53.6 | 35.6 | 49.8 |
| cifar100/paper_224px_attack | lowpass_pool8 | 53.0 | 39.1 | 50.6 |
| cifar100/paper_224px_attack | (ATAC gate firing rate) | 6.2 | 98.7 | 99.0 |
| cifar100/gym_32px_attack | clip | 64.8 | 0.1 | 3.2 |
| cifar100/gym_32px_attack | atac_reference | 62.0 | 73.3 | 26.9 |
| cifar100/gym_32px_attack | tte_5_views | 66.4 | 14.6 | 33.4 |
| cifar100/gym_32px_attack | lowpass_pool7 | 61.6 | 0.5 | 6.8 |
| cifar100/gym_32px_attack | lowpass_pool8 | 56.6 | 2.9 | 29.7 |
| cifar100/gym_32px_attack | (ATAC gate firing rate) | 5.6 | 93.2 | 87.5 |


