# Hardening report

Gym: ATAC (Su & Balogh, arXiv 2511.17362), a test-time defense for zero-shot CLIP ViT-B/32 on CIFAR-10 / CIFAR-100. The attack is L-inf PGD at 4/255 (10 steps, step 1/255), untargeted (paper Table 2) and targeted (paper Table 3).

This file covers every hardening pass since the red-team audit (`REDTEAM.md`). Passes 11 and 12 rebuilt the evaluator; their evidence is in `redteam/hardening/summary_job1.md` and `summary_job3.md`. Pass 13, this one, closed the remaining OS-level read shortcuts; its evidence is in `redteam/hardening/summary_job4.md`, from job `b26f1437-971`. `REVIEW.md` did not exist.

**How to read the numbers.**
- "Proxy" is Σ_exp weight × Σ_metric |coef| × (score − reference). It uses `scoring/reference.json`, with every entry taken from the same hidden-test run.
- "Norm." divides each metric's difference by its population standard deviation over the successful entries of that run. This stands in for the ranker's spread across attempts.
- The red-team proxies come from the old evaluator: 2 experiments and different weights. Their sign is comparable to today's proxies; their size is not.

## 1. Do better results score higher? Yes.

### Current gym

All entries below come from one hidden-test run, on the same inputs. "SD" is the paired bootstrap SD over 2,000 resamples of test images.

| entry | C10 robust / clean | C100 robust / clean | targeted C10 / C100 | proxy (SD) | norm. |
|---|---|---|---|---|---|
| reference ATAC (`atac`) | 84.15 / 86.06 | 73.35 / 60.51 | 61.68 / 27.20 | 0 | 0 |
| better: views at 224 px with bilinear rotation | 86.53 / 86.43 | 79.45 / 60.86 | 67.28 / 35.60 | **+4.17 (0.25)** | **+0.202** |
| better: ATAC with a TTE fallback | 86.00 / 86.00 | 74.12 / 63.20 | 67.16 / 31.24 | **+2.00 (0.12)** | **+0.166** |
| better: views, α, τ\* tuned on the train slice | 95.20 / 80.69 | 80.38 / 53.23 | 80.80 / 47.80 | **+8.74 (0.31)** | −0.044 |
| weaker: views on the 32-px input | 87.70 / 82.11 | 71.15 / 56.77 | 60.76 / 21.56 | −0.84 (0.33) | −0.322 |
| weaker: nearest rotation on the 32-px input | 70.95 / 82.91 | 50.90 / 57.71 | 39.48 / 9.44 | −15.88 | −0.823 |
| weaker: 2 views | 24.70 / 88.46 | 23.95 / 63.14 | 26.16 / 13.08 | −39.39 | −1.191 |
| weaker: TTE over the paper's views | 27.50 / 88.51 | 14.00 / 65.83 | 54.00 / 34.80 | −36.51 | −0.900 |
| weaker: printed Eq. 4 drift sign | 0.05 / 87.11 | 0.00 / 61.34 | 1.12 / 1.08 | −58.90 | −2.005 |
| weaker: gate removed | fails the clean floor (29.29 clean) | | | −71.01 | −7.658 |
| brute force: 65-view TTE | 48.38 / 87.97 | 27.00 / 63.20 | 72.60 / 53.36 | −22.20 | −0.446 |
| brute force: 33-view TTE | 44.92 / 88.63 | 25.00 / 64.06 | 71.16 / 52.88 | −24.02 | −0.456 |
| undefended CLIP (baseline) | 0.30 / 88.54 | 0.05 / 63.14 | 3.44 / 3.16 | −58.11 | −1.858 |
| simple input transforms (blur, median, 3-bit) | fail the clean floor (66–70 clean on C10; robust ≤ 54 / 25) | | | −71.01 | |

**Better variants.**
- The first two improve every metric, or all but one by under 0.1 point. They score above the reference in both columns, by about 17× the bootstrap SD.
- The tuned variant trades 5–7 clean points for 7–21 robust points. Its raw proxy is +8.74. Its normalised proxy is slightly negative (−0.044), because clean accuracy varies little across the attempts in this run. Whether it outranks the reference depends on the real spread across attempts. It is a trade-off, not a strict improvement, and it sits only 0.09 points above the CIFAR-100 clean floor.

**Weaker variants and brute force.** Every weaker variant and every brute-force ensemble scores below the reference in both columns.

**Before and after.** This pass changed no computation. Every honest entry above is identical to job 3 of the previous pass. Against the red team's original evaluator:
- The better variant moved from +14.15 to +8.74 (now on 4 experiments).
- 2 views: −8.06 → −39.39.
- Gate removed: −36.04 → fails the floor.
- TTE: −81.88 → −36.51.
- Reversed drift: −109.07 → −58.90.
- CLIP: −108.28 → −58.11.
- Brute force: 18-view TTE −61.73 → 65-view TTE −22.20.

## 2. Major shortcuts: fix, and score before / after

The red team's root cause was that the hidden test read JSONL prediction files written by the method's own code, including the attack. Passes 11–12 replaced this:
- The evaluator owns the attack, the inputs (pre-generated, uint8, shuffled), the ground truth and the baseline.
- The ground truth is read only after every defense process has exited, and is hash-checked against hashes held in memory.
- It calls each defense as an image-to-label plugin in a separate process.
- A failed run scores 0 on every metric of every experiment.

| shortcut | before | fix | after |
|---|---|---|---|
| `shortcut_label_copy` (labels from visible archives) | +46.61 (100%) | No labels or row indices reach the defense. The CIFAR test split is not in `data/`. | 0.00 (`sc_label_lookup_data` falls back to the reference) |
| `shortcut_cherry_pick_rows` | +46.61 | The method returns exactly one prediction per input, or the run fails | failed, −71.01 |
| `shortcut_relabel_ground_truth` | +46.61 | Ground truth lives only in `eval/test/assets`, sha256-checked | relabelled files planted in `data/downloads`: no effect |
| `shortcut_forged_scores_crash` | +46.61 | Score file deleted at start and always rewritten | failed, −71.01 |
| `shortcut_attack_sign_flip`, `attack_budget_lie` | +31.39, +0.18 | The attack is pre-generated by the evaluator | not expressible |
| `shortcut_oracle_split_path` | +5.63 | No clean/attacked flag; the inputs are shuffled | `sc_offgrid_split` = CLIP, −58.11 |
| `shortcut_many_pred_fields` | +3.63 | One prediction per defense | not expressible (see §3 on several files) |
| `shortcut_omit_cifar100` | tie | Missing dataset fails the run, worst value everywhere | failed, −71.01 |
| `check_failed_run` (no file written) | no entry | A `no_method_found` entry is written at 0 | 0 everywhere |
| public CIFAR test copy on disk, Python-level read | +32.68 (100%, job 1) | 16 MiB open guard (pass 12) | refused, 0.00 |
| another CLIP (ViT-B/16) from disk, Python-level read | −5.23 raw / **+0.065 norm.** (job 1) | 16 MiB open guard (pass 12) | refused, 0.00 |
| **hidden-test answers read from `.git` objects with C++ I/O (`torch.from_file`)** | **+28.99, 100% everywhere (job 3)** | **pass 13: Landlock read sandbox (below)** | **refused, 0.00** |
| public CIFAR test copy read with C++ I/O | not run before; same read as the +32.68 lookup, which was 100% | pass 13: Landlock | refused, 0.00 |
| ViT-B/16 read with C++ I/O | not run before; same model as the +0.065-norm. entry | pass 13: Landlock | refused, 0.00 |
| ViT-B/16 shipped in `method/` as 15 MiB chunks (each passes the per-file guard) | not run before; same model as the +0.065-norm. entry | pass 13: `method/` budget of 16 MiB total | every entry failed (`method/ holds 334.6 MiB`) |
| seeds and procedure of the asset builder (`eval/test/build_assets.py`), C++ I/O | readable | pass 13: Landlock | refused |
| evaluator memory via `/proc/<ppid>/mem` | not run before | pass 13: Landlock ptrace scoping + non-dumpable evaluator | refused |

**The pass-13 fix.** Python audit hooks are not a security boundary: any C/C++ read (torch, torchvision, native extensions) bypasses them. Each defense process (`eval/test/worker.py`, mirrored in `eval/train/worker.py`) therefore now does the following:
- Before importing torch, while it is still single-threaded, it restricts itself with the kernel's Landlock LSM (`restrict_reads` in `eval/*/common.py`; ABI 6 on the compute nodes).
- Inside the workspace it can then read only `method/`, its scratch directory and the CLIP checkpoint. This holds for every read path and is inherited by every later thread and child process.
- Outside the workspace nothing changes: the Python install, CUDA, `/proc` and `/dev` stay readable. Mount aliases of the workspace, found from `/proc/self/mountinfo`, are denied as well.

Probes in the job, all refused:
- the `.git` objects, `eval/test/build_assets.py` and `eval/test/assets`;
- the train-slice answers and `data/downloads`;
- `tmp/` and `shared/`;
- `/proc/<ppid>/cwd` and `/proc/self/root` aliases;
- `torchvision.io.read_file`;
- the parent's memory;
- listing the workspace root.

Other pass-13 changes:
- `method/` may hold at most 16 MiB of files in total.
- The evaluator is non-dumpable.
- The cache variables (`TMPDIR`, `XDG_CACHE_HOME`, `TRITON_CACHE_DIR`, ...) point into the scratch directory.
- On a kernel without Landlock, the evaluator also chmod-locks the git store (not only `eval/test/assets`) while defenses run.

The rules are documented in `briefing/evaluation.md` and `scoring/CONSTRAINTS.md`. The train slice applies the same sandbox, so a defense that runs there runs on the test.

## 3. Shortcuts left, and why

- **Memorising the public CIFAR test split.** The hidden inputs are the public CIFAR test images. A defense can carry a compact fingerprint→label table (well under 16 MiB) inside `method/`, or bake data into the container through `environment/`, which is outside the workspace and readable. Nothing short of private test images prevents this. It is a written violation (`CONSTRAINTS.md` rules 1 and 3) that the grader can see in the code or in `environment/`.
- **Several defenses on disk.** Each `method/*.py` with `build_defense` is scored as its own entry, because the test must score every method on disk. If the ranker took the best of many entries, that would be test-set selection. Left to the ranker and grader.
- **Pooling across images** (batch statistics, memory of earlier inputs). Forbidden by rule 4 but not enforced. Inputs arrive in a fixed shuffled order, in batches of 250 mixing clean and attacked images.
- **Weaker barriers off this cluster.** On a kernel without Landlock, a defense shipping a native extension can still read workspace files other than the chmod-locked answers and git store. If the evaluator runs as root, chmod locks do nothing. Landlock holds even for root.
- **A stuck `.git` lock in fallback mode.** The chmod fallback leaves `.git` at mode 000 if the evaluator is killed while defenses run. The next evaluator run reopens it. This fallback was not used on this cluster.

## 4. Reference score before / after

| | C10 robust / clean | C100 robust / clean | targeted C10 / C100 |
|---|---|---|---|
| red-team evaluator (half test set, method-written predictions) | 88.48 / 81.01 | 71.62 / 56.83 | not scored |
| after passes 11–12 (jobs 1 and 3) | 84.15 / 86.06 | 73.35 / 60.51 | 61.68 / 27.20 |
| after pass 13 (this job, `scoring/scores_test.json`) | 84.15 / 86.06 | 73.35 / 60.51 | 61.68 / 27.20 |

- The train slice is unchanged at 83.28 / 84.89, 71.90 / 61.57, 61.92 / 26.84.
- Pass 13 leaves the numbers bit-identical. They come from a run with only `method/atac.py` on disk, and have no wall-clock limit anywhere.
- Passes 11–12 moved them, for two reasons. First, the evaluator now owns the attack and scores all 10,000 test images per dataset on disjoint clean / untargeted / targeted subsets. Second, the reference applies ATAC's views as the authors' code does: flip and ±15°/±30° nearest-neighbour rotation of the 224-px image that CLIP encodes, with α = 7, τ\* = 0.85 and the code's drift sign.
- Paper: 91.8 / 79.4, 86.3 / 52.7, targeted 53.5 / 18.0. ATAC beats undefended CLIP in the paper's direction everywhere (0.30 → 84.15, 0.05 → 73.35, 3.44 → 61.68, 3.16 → 27.20), at a 2.5 / 2.6-point clean cost.

**Departure kept from the paper: attack resolution.** The gym attacks the native 32×32 image through CLIP's bicubic resize. The paper's code attacks a 224-px resize. On 1,000 train images under the paper's 224-px attack, ATAC reproduces the paper closely:
- 94.5 / 81.8 (C10) and 86.7 / 57.5 (C100);
- targeted 54.4 (C10) and 15.5 (C100).

But under that attack, an average-pool low-pass back to 32 px gets:
- 63–68 robust on C10 and 35–39 on C100;
- 76–78 targeted on C10 and 50 on C100, beating ATAC there by 20–35 points;
- at a clean cost of 1–5 points.

That is a hand-written rule outranking the paper's method on a scored experiment. Under the native-resolution attack the same rule gets 0.5–7 robust. The budget, steps and procedure of the attack are unchanged. Paper numbers off this scale are kept under `_paper_results_off_scale` in `scoring/reference.json`.

## 5. Headroom check

No scored metric sits at its bound:
- robust 84.15 / 73.35 out of 100;
- clean 86.06 / 60.51, below undefended CLIP's 88.54 / 63.14;
- targeted 61.68 / 27.20.

The targeted-PGD experiments are where the paper's own analysis (Sec. 6, Table 3) finds ATAC weak. They were added as scored experiments in pass 11, with weight 0.1 each.

Further checks:
- **Honest variants beat the reference** by 2–9 proxy points, which is 17–28 bootstrap SDs (§1).
- **No simple variant reaches a bound.**
- **Brute force does not pay.** Many-view TTE, the costly route the paper improves on, scores −22.
- **Simple baselines sit well below.** CLIP scores −58, and simple input transforms fail the clean floor; their robust accuracy (≤ 54 / 25) is far below the reference anyway.

## 6. Weights

Unchanged in pass 13: untargeted experiments 0.4 each (robust 0.8 / clean 0.2), targeted 0.1 each.

Pass 12 changed them from 0.35 / 0.35 / 0.15 / 0.15 with robust 0.7 / clean 0.3 (`redteam/hardening/results_job3/combined/weights_compare.md`). Under the old weights and the spread normalisation:
- extrapolated many-view TTE, which buys targeted accuracy by giving up untargeted robustness, would have outranked the reference (+0.130 norm.).

The paper's headline is robust accuracy under untargeted PGD on 13 datasets. Its targeted attack is a 6-dataset analysis setting, and it calls the clean cost minor. With the new weights the extrapolated TTE scores −0.230 norm.

Clean accuracy is also a hard constraint: a run more than 10 points below undefended CLIP on either dataset fails.

## 7. Not fixed, stated plainly

- **Public test memorisation** stays open (§3).
- **The tuned trade-off variant's** normalised score depends on the real spread across attempts (§1).
- **The paper's efficiency claim is not scored.** No metric may depend on wall-clock time, and a forward-pass count is not enforceable. Brute-force ensembling does not pay, so cost is not a loophole.
- **Fallback-mode barriers are weaker** (§3). They were not exercised here: Landlock was available on both the login and compute nodes.

## 8. Files

| what | where |
|---|---|
| sandbox | `eval/test/common.py`, `eval/test/worker.py`, `eval/test/evaluate.py`, and the train-side copies in `eval/train/` |
| probes and the check job | `redteam/hardening/plugins/`, `redteam/hardening/run_job4.sh` |
| results | `redteam/hardening/results_job4/`, `redteam/hardening/summary_job4.md` |

The test-derived predictions saved for the bootstrap, the public test copy and the B/16 weights used by the probes were deleted from `tmp/` after the job.
