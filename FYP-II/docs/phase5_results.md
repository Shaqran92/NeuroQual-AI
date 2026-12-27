# Phase 5 | Development results and readiness decision

**Decision:** The loader, baseline training and evaluation pipeline passed verification. The models have a serious bias-field weakness. Proceed to controlled training experiments with mandatory artifact and shortcut checks. Do not present the pooled scores as evidence of clinical reliability.

[Experimental design](phase5_design.md) · Run directory (local file ../runs/phase5/) · Scoring table (local file ../runs/phase5/metrics.csv) · Predictions (local file ../runs/phase5/validation_predictions.csv) · Artifact breakdown (local file ../runs/phase5/by_artifact.csv) · Paired differences (local file ../runs/phase5/paired_differences.csv)

## Cohorts and verification

Phase 4 v2.2 proxy targets were used with REJECT positive. Training comprised 53,104 images (35,051 GOOD and 18,053 REJECT) from 736 groups. Validation comprised 12,364 images (8,210 GOOD and 4,154 REJECT) from 170 groups. All 65,468 eligible images were read, range and checksum checked. No duplicate image hash or overlapping group was found between these development sets. Borderline rows were excluded. No calibration, internal test, external or reserve images entered this pilot. The loader reads the shared index to select the requested partition.

All models saw the same eligible IDs. Only normalized pixels or descriptors computed from those pixels entered prediction. The majority rule used training prevalence. The Laplacian rule maximized patient-weighted sensitivity plus specificity over both directions on training data, selecting high variance at or above 0.072036296 as REJECT. This can detect noise but misses blur. The logistic model standardized 12 image descriptors using training statistics. The 100-tree forest used these same features. The border diagnostic used three summaries of the outer six pixels. The compact CNN had 41,077 parameters and trained for one complete epoch. Class balancing used training data. Probability scores used 0.5 without calibration.

## Validation results

The first column gives group-weighted balanced accuracy and a 95% percentile interval from 2,000 paired whole-patient bootstrap resamples. Remaining columns use image counts. The intervals reflect variation across validation groups with fixed models, not seed variability. All percentages are agreement with simulator-derived proxies.

| Model | Weighted balanced accuracy (95% interval) | Accuracy | Reject recall | Good specificity | Missed rejects | False rejects |
|---|---:|---:|---:|---:|---:|---:|
| Majority | 50.00 (50.00–50.00) | 66.40 | 0.00 | 100.00 | 4,154 | 0 |
| Laplacian | 65.12 (64.71–65.52) | 74.79 | 35.80 | 94.52 | 2,667 | 450 |
| Logistic regression | 88.54 (87.58–89.50) | 88.35 | 87.46 | 88.81 | 521 | 919 |
| Random forest | 93.58 (92.95–94.21) | 94.28 | 90.80 | 96.04 | 382 | 325 |
| Border-only forest | 77.54 (76.97–78.08) | 83.49 | 59.17 | 95.80 | 1,696 | 345 |
| Compact CNN, one epoch | 92.37 (91.35–93.31) | 92.02 | 92.63 | 91.71 | 306 | 681 |

The forest led the one-epoch CNN by 1.21 percentage points (paired 95% interval 0.36 to 2.17). The CNN missed 76 fewer rejects but falsely rejected 356 more GOOD images. No conclusion about a fully trained CNN follows. The forest is the classical reference for Phase 6.

## What the pooled scores hide

| Validation subset | Forest caught | CNN caught |
|---|---:|---:|
| Severe bias field | 1 / 89 | 2 / 89 |
| Severe zipper | 170 / 259 | 113 / 259 |
| Moderate motion | 187 / 294 | 289 / 294 |

A reference-based score can detect a gain change that is difficult to infer from one observed slice. These failures do not by themselves identify a cause. For Phase 6 inspect training examples, check class exposure by family, and compare fixed full-image versus foreground-only inputs. Compare a family-balanced sampler against ordinary sampling as a separate ablation. Keep standard evaluation prevalence fixed. Investigate bias using multiscale intensity descriptors and zipper using row/column residual descriptors. Do not supply the clean reference to an inference model. The border result suggests nuisance information is predictive, but does not establish what the full model learned.

## Compute and reproduction

CPU training took 261.08 seconds and validation including loading took 20.21 seconds. A 30-epoch ceiling at this rate is approximately 2 hours 21 minutes for one full v2.2 compact run, or 7 hours for three seeds, before additional analyses. This is a linear estimate. It does not predict GPU time, paired challenge timing or larger architectures. GPU timing remains pending. Feature extraction and integrity checks took 243.04 seconds.

From FYP-II use the environment recorded in config/phase5_requirements.txt and runs/phase5/classical.json. The CPU build of torch is recorded in cnn.json. To check this run without training, use the following commands.

    python src/p5_verify.py
    python -m unittest discover -s tests

To reproduce in a fresh directory, set a new name in PowerShell. Stop if a step fails.

    $env:ULF_PILOT = 'phase5_replication'
    $env:OPENBLAS_NUM_THREADS = '1'
    python src/p5_features.py
    python src/p5_classical.py
    python src/p5_cnn.py
    python src/p5_evaluate.py
    python src/p5_verify.py

The verifier compares the saved confusion matrices and patient-weighted scores with scikit-learn, checks cohort coverage, and fingerprints the inputs, design, scripts and outputs. A frozen run rejects normal writes. The checksum record (local file ../runs/phase5/checksums.json) is a local reproducibility aid, not external registration. Keep checkpoints, predictions and per-image data private.

