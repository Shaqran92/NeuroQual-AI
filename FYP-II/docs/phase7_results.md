# Phase 7 validation results

Snapshot on 27 December 2026. The [protocol](phase7_protocol.md) covers the main comparisons. See verified neural results (local file ../runs/phase7/neural_metrics.csv) for completed runs from local evaluation.

## Scope

The frozen split contains 53,104 training images and 12,364 validation images from 170 validation patients (8,210 GOOD and 4,154 REJECT). Checks cover patient groups, parents, hashes and prior checkpoints. These are synthetic v2.2 quality labels. Validation informed model selection. No held-out evaluation or clinical validation is claimed. PBA means patient-weighted balanced accuracy. Counts refer to images.

## Bias-field correction

A separate gradient-boosted detector uses intensity summaries and spatial gradients across an 8 by 8 grid. It learns from bias rejects and GOOD images only. A fifth of training groups was reserved for threshold selection. The chosen cutoff of 0.885516 triggered 37 alerts among 7,495 calibration GOOD images. The combined system rejects if either detector fires. Combined scores are decision margins.

| Compact CNN seed | Original hits / 89 | With nonspatial detector | With spatial detector | Extra GOOD rejected | Original → spatial PBA |
|---|---:|---:|---:|---:|---:|
|42|7|10|34|39|97.25% → 97.36%|
|17|1|4|34|40|97.03% → 97.22%|
|73|10|13|36|37|97.50% → 97.61%|

The paired patient bootstrap (local file ../runs/phase7/paired_intervals.csv) includes zero for the overall gain over the original in two seeds. The spatial comparison against the nonspatial detector was positive across seeds. Detailed metrics (local file ../runs/phase7/ablation_metrics.csv) include other artifacts.

An exploratory lower threshold of 0.398929 sends uncertain images to REVIEW. It flags 59/89 severe cases including automatic rejects for each seed. This leaves 30 undetected. The review workload (local file ../runs/phase7/review_tradeoff.csv) is 321, 314 and 311 images respectively, including 294, 287 and 287 GOOD images. Keep REVIEW separate from binary recall. Confirm the operating point independently before use.

## Shortcut investigation

Matched random forests reached 91.46% PBA with full-frame summaries, 86.45% with the center, 73.34% with corners alone and 91.48% with full-frame plus spatial features. The latter gain is inconclusive. Corner information predicts labels, potentially through genuine artifacts or simulation cues.

Exchanging the outer 12.9% of pixels between different patients changed 36/12,364 Compact seed 42 decisions. PBA moved from 97.25% to 97.17%. This stress test (local file ../runs/phase7/swap_metrics.csv) indicates limited dependence on those corners. It cannot exclude other shortcuts. Repeat across seeds and test acquisition and simulator shifts before claiming robustness.

## Neural experiments

Frozen ImageNet MobileNetV2 with a trained linear head reached mean PBA 95.47% (sample SD 0.07 percentage points). Seeds 42, 17 and 73 detected 3, 1 and 3 severe bias cases. Two exploratory seed 42 loss ablations used the same embeddings.

| Loss | PBA | Bias hits / 89 | False rejects | Zipper hits / 259 |
|---|---:|---:|---:|---:|
|Weighted BCE|95.46%|3|218|182|
|Focal, gamma 2|95.13%|4|236|179|
|Bias positives weighted 8 times|93.70%|7|309|136|

Neither loss warrants replacement of the baseline on this evidence. All three Residual CNN runs completed. Mean validation PBA was 97.66% (sample SD 0.58 percentage points). Seeds 42, 17 and 73 finished 14, 8 and 19 epochs respectively. Their selected checkpoints detected 33, 1 and 26 of 89 severe bias cases. This variation warrants further investigation.

## Reproduction and verification

From FYP-II, run python tests/check_phase7.py to check data isolation, feature replay, donor pairing and decisions. Run python src/p7_report.py to refresh verified neural tables after completed runs. Use python src/p7_train.py residual to resume an interrupted queue after the worker exits. Each seed has a 30-epoch maximum and patience of five. The [inference wrapper](../src/p7_predict.py) expects normalized 128 by 128 images. Four validation slices reproduced saved seed 42 scores within 0.000001 for Compact, MobileNetV2 and both loss variants. Only the Compact wrapper applies the experimental review rule.
