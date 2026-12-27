# Phase 4 | Regenerated v2.2 dataset

Dataset (local file ../runs/phase4/) · Summary (local file ../runs/phase4/summary.json) · Image index (local file ../runs/phase4/index.csv) · Artifact counts (local file ../runs/phase4/distribution.csv) · Settings (local file ../runs/phase4/settings.json)

## What the release contains

This release covers all retained source positions in the Phase 2 manifests, not every axial plane in every raw archive. Four previously quarantined pediatric volumes were excluded. The 720-row pilot and Colab mirrors are not additional sources. Use this release instead of the historical slice manifest for subsequent training experiments.

Every accepted source plane produces a noisy control and three severities of motion, Rician noise, Fourier truncation, resolution loss, bias field, FOV cropping, zipper and mixed degradation. The model should see only the simulated single-channel image. Source images, masks, artifact names, reference metrics and simulation parameters are privileged information for labeling and auditing.

BraTS uses native T1 and aligned segmentation volumes in canonical orientation. OASIS uses the paired brain-masked T88 111 GFC product in the same session as the verified unmasked volume. We checked the unmasked payload against the Phase 2 digest. We assume the documented LAS axis order and reverse the first axis for the masked Analyze volumes. OASIS has no tumor annotations. Its zero ROI placeholders are not labels. Reserve MEN and PED segmentations are cohort-specific.

Each old axial index is interpreted in the canonical volume. We keep indices with at least 15% positive foreground before resize and substitute the nearest unused eligible index otherwise. See requested_z and actual_z. These are zero-based indices. The same index need not correspond to an identical slice under historical preprocessing. The original mask defines foreground. Intensity normalization uses the positive-volume 0.5 and 99.5 percentiles. Each plane is rotated for display, resized to 128 by 128 and clipped. Masks use nearest-neighbor interpolation.

## Access

Run from FYP-II. The default loader returns only GOOD (0) and REJECT (1). It rejects reserve and excludes all flagged groups. Use binary=False for analysis including BORDERLINE, whose target is None.

    from src.phase4_dataset import rows, image
    row = next(rows("train"))
    x, y = image(row), row["target"]

Use train for fitting, validation for selection, calibration for thresholds, test for internal scoring and external_oasis for transfer. Do not tune on test or external data. Split labels refer to source patients. MEN and PED remain reserve. Two external OASIS groups with high clean-slice correlation are present but marked review_hold=1. They are not proven duplicates. No record in the original split manifest was altered.

The refs directory stores normalized float32 references, masks, indices and normalization limits per volume. The shards directory contains one compressed NPZ per volume. Each holds images, limits and a JSON string named records with source keys, parameter draws, scores and hashes. The row index is local to a volume. Scoring uses the pre-quantization float32 images. Values are subsequently rounded to 16-bit unsigned integers on [0,65535] and compressed losslessly. Divide by 65535 to recover the normalized image. Select rows by volume when practical to reduce decompression overhead.

## Reproduction and integrity

From FYP-II, the scripts use the original sibling archive paths in read-only mode. The following order is for the same verified input manifests and frozen configuration. They reuse completed volumes. For a different protocol or source revision, use a fresh copy of the code and manifests with an empty runs/phase4 directory. Never mix caches between versions.

    python src/p4_extract.py oasis
    python src/p4_extract.py brats
    python src/p4_generate.py 4
    python src/p4_pack.py
    python src/p4_screen.py
    python src/p4_verify.py
    python tests/check_phase4.py

The screen compares centered normalized thumbnails then full resolution across groups. The integrity audit checks every image hash, unique reference and variant content, split membership, severity/family coverage and grade rule. The spot replay compares 25 reconstructions from one volume of each active partition and each reserve cohort against stored values. This checks reproducibility, not clinical validity. Treat the full dataset and per-image metadata as restricted research material. Keep them out of Git and public uploads.

The [v2.2 quality rule](phase3_quality_v2.md) remains provisional. These are simulated degradations of high-field data. No real low-field equivalence or diagnostic accuracy is established. Confirm reader agreement and run background-only and foreground-only shortcut checks before interpreting model performance.

## Completed release

The audit found 1,871 volumes, 1,733 conservative groups, 6,339 distinct references and 158,475 distinct generated images. Four source positions were replaced. All 175 replayed examples matched the pre-storage scoring results and stored hashes. Maximum observed rounding error was 0.000007630. The release occupies approximately 5.18 GB.

| Partition | All variants | GOOD | BORDERLINE | REJECT | Binary loader |
|---|---:|---:|---:|---:|---:|
| Training | 62,625 | 35,051 | 9,521 | 18,053 | 53,104 |
| Validation | 14,550 | 8,210 | 2,186 | 4,154 | 12,364 |
| Calibration | 9,750 | 5,484 | 1,467 | 2,799 | 8,283 |
| Internal test | 9,300 | 5,228 | 1,400 | 2,672 | 7,900 |
| External OASIS | 34,650 | 21,268 | 4,651 | 8,731 | 29,872 |
| Reserve | 27,600 | 15,440 | 4,252 | 7,908 | 0 |

The near-duplicate report (local file ../runs/phase4/near_duplicates.csv) lists three similar pairs belonging to the same two external groups, covering 150 generated rows including borderline variants. No cross-partition pairs were flagged by this screen.

All 2,505 training controls were GOOD. Among the highest grade variants, eight bias examples and 75 zipper examples remained GOOD. Review these cases before interpreting the label as diagnostic utility. Mean background standard deviation on controls was 0.01245 for training and 0.01279 for OASIS. Similar means do not rule out shortcuts.
