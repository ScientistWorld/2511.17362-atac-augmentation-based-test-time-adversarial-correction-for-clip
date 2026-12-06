# Paper (224-px) vs gym (32-px) threat model, visible CIFAR train images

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
