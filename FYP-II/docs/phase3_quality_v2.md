# Phase 3 follow-up | Full-reference quality v2.2

Use the v2.2 comparison (local file ../runs/phase3_v2_2/comparison.csv) and per-image records (local file ../runs/phase3_v2_2/labels.csv). Prior experiments in phase3_v2 and phase3_v2_final are exploratory v2.0 and v2.1 snapshots. They overreacted to anatomical cropping. The unchanged phase3 directory remains the v1 baseline.

## What changed

The simulator, random seeds, strengths, source selection, global utility weights and category boundaries are unchanged. All scoring features are computed from the observed image, clean reference and its foreground mask. Metadata and segmentation never decide a grade. The lesion mask is optional and used only for descriptive outputs.

1. Start with global U from [the original methodology](phase3.md).
2. Fit observed minus reference intensity to reference intensity times a quadratic spatial field. Fit three times, removing large residuals with a median absolute deviation rule. Limit this fit to reference intensity at least 0.1 and observed intensity above 25% of reference. The 95th minus 5th percentile of the fitted field measures spatial drift independently of its constant offset. Divide by 1.2 and subtract from one.
3. For each row and column containing at least 20 eligible foreground pixels, measure the median absolute error where observed intensity exceeds 20% of reference. Compare each line with a seven-line median, subtract four robust noise scales and retain the largest positive excess. Divide by 0.35 and subtract from one. Without adequate support the corresponding check contributes no penalty.
4. Clip both scores at zero and take the minimum of the original U and the two new scores. This conservative rule can lower a score only. It keeps strong localized errors from disappearing in the whole-brain average. Below 0.70 is REJECT, above 0.80 is GOOD, and both boundaries belong to BORDERLINE.

These scale choices are exploratory, in normalized units for 128 by 128 slices. They are not clinical thresholds. Partial or wide stripes, signal voids and nonquadratic fields may escape detection. The limiting metric is a diagnostic for the scoring rule, not proof of the underlying artifact. The three grades describe training proxies, not the eventual classifier's triage decisions.

## Reproduce

Run from FYP-II. Use a fresh output name. Existing directories cannot be overwritten.

    python src/pilot_v2.py repeat_quality
    python -m unittest discover -s tests
    python tests/check_quality_run.py

The final command checks the archived v2.2 experiment against the earlier arrays. The pilot also checks all 300 original hashes and original utility values before writing new results. Both cohorts are training-only. The extra 12 groups were inspected during refinement, so they are development data. Do not describe them as external validation. The original blinded worksheet maps to the first 300 indices only. Keep human ratings separate and compare them against both score versions by image index before freezing the scoring rule. The v1 review script reads the v1 labels by default when run on the original directory.

## Verified results on the 600 development examples

| Grade 3 family | Mean v1 | Mean v2.2 | GOOD | BORDERLINE | REJECT |
|---|---:|---:|---:|---:|---:|
| Bias | 0.9538 | 0.7202 | 0 | 18 | 6 |
| Zipper | 0.9807 | 0.7125 | 1 | 12 | 11 |

The first 300 images exactly match the previous pilot. Their v2.2 counts are 175 GOOD, 40 BORDERLINE and 85 REJECT. The additional 300 yield 168, 42 and 90 respectively. All 24 controls and 48 mild target variants remained GOOD. No other artifact family changed grade. One moderate bias case moved to BORDERLINE.

For 23 of 24 severe zipper examples the strongest line matched the simulated column. The remaining stripe crossed only 12 foreground pixels at column 32, below the 20-pixel support requirement. Its GOOD label needs review. Keep that limitation visible rather than changing the rule to force a result. Test peripheral streaks separately in future development. The observed shift measures sensitivity to simulated changes, not reader agreement. No human ratings were supplied. Phase 4 has not started.
