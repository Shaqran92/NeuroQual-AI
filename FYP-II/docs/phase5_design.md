# ULF-QA | Phase 5 experimental design, version 1

**Decision.** Use the synthetic robustness branch of the roadmap. No independent reader reference or adequately validated downstream task is available here. The primary question is whether a broader mix of simulated degradations improves separation of mild and strong previously unseen corruptions on new BraTS groups. The secondary study measures agreement with v2.2 labels. Neither task establishes clinical acceptability. If independent labels become available, register a separate analysis before viewing its outcomes.

## Data boundaries

The [regenerated dataset](phase4.md) is frozen by the Phase 4 index digest recorded in coverage.json (local file ../runs/phase5/coverage.json). Use only the verified loader, preserving all visits and derivatives per group. No Phase 1–4 pilot checkpoint may enter a main experiment. The existing pilot history makes this retrospective. Never use identifiers, source metadata, reference-derived masks, family, severity, utility, parameters or labels as inference features. Leave review holds, reserve cases and quarantines excluded. Stop on a changed digest or missing ID. This protocol is a local versioned record, not formal preregistration.

| Role | Partition | Allowed use |
|---|---|---|
| Fit | 736 training groups | Weights, training statistics, augmentation, baselines |
| Select | 170 validation groups | Checkpoints, model selection, diagnostic plots |
| Calibrate | 114 calibration groups | Frozen secondary model only. Never select a model here. |
| Confirm | 113 internal test groups | One evaluation after code and models are frozen |
| Transfer | OASIS external, after holds | No refitting or recalibration. Report separately. |

## Primary experiment

- Use [p5_design.py](../src/p5_design.py) and the compact model in [p5_cnn.py](../src/p5_cnn.py). Start both arms from identical randomly initialized weights within seed. No pretrained or pilot weights. Use original 128 × 128 intensities in [0,1], one channel. No extra augmentation. Record data-order and initialization seeds.
- Compare simple training (motion, Rician and truncation) with diverse training (three of eight families sampled per source without replacement from a fixed source-keyed seed). Draws remain fixed across all model seeds. Use the control plus grades 1–3 of each selected family. Select with binary=False so utility does not filter the primary comparison. The stress target is 0 for control and grade 1, 1 for grades 2–3. This separate endpoint measures stress level. No v2.2 training labels enter this comparison.
- Each arm gets 10 images per source, 25,050 training rows across 2,505 identical source slices, 10,020 low and 15,030 high. Use the same development panel in both arms, comprising all 25 variants per validation source (14,550 rows) with the stress target. No evaluation on held-out families during selection.
- At the locked test run, apply the independent challenge generator to every internal clean reference. Produce paired mild/strong displaced ghosts (half-height or half-width shift with 4% / 38% mixing), periodic modulation (5% / 55%) and focal attenuation (8% / 93%). Noise, geometry and random fields are paired within source and family. Each has two levels. Use six images per source, 2,232 expected examples from 372 sources. Never tune challenge strengths after inspection. One procedural generator per family limits what this can establish.
- Primary endpoint is diverse minus simple patient-weighted balanced accuracy averaged across seeds, at sigmoid threshold 0.5. For each group divide its confusion counts by its number of eligible examples, sum normalized counts, then average sensitivity and specificity. Resample patients with replacement 2,000 times using seed 42, sharing draws across arms and seeds. Report the percentile 95% interval, seed-specific differences and number of patients. Call superiority supported only if the lower confidence limit exceeds zero. A result spanning zero is inconclusive. A negative upper limit favors simple training. No family-specific significance claims.
- Align IDs, labels and groups exactly before passing binary decisions to paired_primary. Save one row per challenge image and seed, including source, patient group, family, strength, image hash and both scores. Do not pool repeated seeds as patients.

## Training recipe

Use seeds 17, 42 and 73. AdamW, learning rate 0.001, weight decay 0.0001, batch size 32, weighted binary cross-entropy with training-only negative/positive ratio. Shuffle training volumes each epoch and shuffle examples within blocks of eight volumes. Use the same ordered source blocks per arm. Retain the partial batch. No learning-rate schedule. Validate after each epoch. Save the first checkpoint and subsequently require improvement greater than 0.001 in validation patient-weighted balanced accuracy at 0.5. Stop after five consecutive non-improving epochs or 30 total. Reload the selected checkpoint and verify predictions before scoring. Archive all runs including failed attempts. A modified protocol requires a new version and explanation.

## Secondary studies

1. Train the same compact architecture on all 53,104 eligible v2.2 binary training examples, with REJECT positive. Evaluate the validation benchmark against majority, Laplacian, logistic and forest models. Keep the original clinical interpretation provisional. Use residual CNN and MobileNetV2 comparisons only after primary runs fit the budget, under the same patient splits, targets and selection rule. Model comparisons beyond the primary pair are descriptive.
2. Retain borderline examples in a separate analysis of review behavior. Report image confusion counts, REJECT recall, GOOD specificity, precision, F1, accuracy, ROC-AUC, average precision, patient-weighted balanced accuracy and uncertainty. Include per-family/grade denominators and leave undefined rates blank. Compare severity and SSIM proxy labels descriptively. A composite rule evaluated against itself cannot validate the quality target.
3. Run full-image, foreground-only and border-only controls before interpreting learned features. Use a consistent image-derived mask for any deployable foreground model. The border diagnostic uses edge pixels and may contain anatomy. A nontrivial border score triggers analysis of shortcuts, never a claim of anatomical reasoning.
4. Use the seed-42 compact v2.2 checkpoint for exploratory triage. Sort calibration patient keys by SHA-256 of the UTF-8 string "42|" followed by the key. Use the first 57 groups for positive temperature fitting by patient-weighted log loss and the remaining 57 for threshold selection. Choose a and b from 0 to 1 in steps of 0.01 with a < b. ACCEPT when p < a, REJECT when p > b, otherwise REVIEW. Among rules with at most 5% of bad images accepted and 10% of good images rejected, maximize patient-weighted automatic coverage, then minimize the sum of class-specific errors, then take smallest a followed by smallest b. Apply patient weighting to each constraint. If coverage is zero or the rule cannot be estimated, report failure. Publish coverage, class-specific risks, review counts, Brier score, reliability plot and ECE with ten equal-width bins. Treat error rates as empirical. No conformal or clinical guarantee.
5. After selection and calibration are frozen, score internal and OASIS v2.2 binary rows once, without target adaptation. Report domain differences and patient intervals. Do not generalize to physical 64 mT scans. Real ULF, reader validation and deployment benchmarks remain separate extensions.

## Reproducibility and release gate

The pilot uses seed 42, one CPU epoch and no calibration. It measures pipeline viability. For Phase 6, preserve checkpoint digests, package versions, full manifest identity, optimizer settings, stopping history, device timing and prediction IDs. Time one full target-device epoch before expanding the model roster. Rerun verification and tests after environment changes. Only release deidentified aggregates and permitted code. Keep all data, prediction rows and weights private pending permissions.

## Pilot-driven reporting requirements

Before interpreting a pooled result, publish separate denominators and confusion counts for grade 3 bias, grade 3 zipper, grade 2 motion, and each remaining family and grade. Report macro-average recall across families with positive support and minimum supported recall alongside pooled recall. Include counts excluded by the utility band. Report the border-only diagnostic beside the full model. These are exploratory breakdowns selected after validation, not additional primary endpoints. The Phase 5 results motivate these checks, but no primary confirmatory scores have been observed.
