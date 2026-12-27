# Phase 3 | MRI simulator and development labels

## Run locally

From FYP-II use the environment in requirements.txt. Run these commands in PowerShell.

    python -m unittest discover -s tests -p test_simulator.py
    python src/pilot.py phase3_repeat

Choose a fresh run name. The generator refuses to replace an existing directory. The original run lives in runs/phase3 (local file ../runs/phase3). The volume manifest supplies only training GLI records. The sampler chooses 12 distinct groups by seeded rank. It verifies the T1n payload hash and cross-checks the training allocation against the stamped slice manifest. Reorientation uses the NIfTI affine, followed by the middle axial plane among planes with at least 15% positive foreground, foreground volume percentiles 0.5 and 99.5, and 128 by 128 resizing. Positive intensity is a foreground approximation for skull-stripped GLI. The aligned segmentation is resampled with nearest-neighbor interpolation. It never determines the label.

## Simulation contract

Call simulate(image, source_key, family, level) with a finite nonconstant 2D magnitude image scaled to [0,1] and a globally unique source ID. The clean control uses level 0. Other families use levels 1–3. These are relative stress levels, without physical calibration to a scanner. The reference has zero assumed phase. The simulator adds shared real and imaginary Gaussian background noise per source with sigma sampled uniformly in [0.005,0.03], then takes magnitude and clips. Sharing the draw pairs the controls and corruptions. This does not prove background matching across scanners.

- Motion replaces 2, 4 or 6 of 10 phase-encode blocks. Each uses an in-plane rotation plus Fourier translation phase ramp. Configured shift and rotation bounds are pixels and degrees.
- Rician adds independent Gaussian channels before magnitude. Truncation uses a hard rectangular frequency cutoff. Low resolution uses a smooth Gaussian frequency response.
- Bias uses a spatially varying multiplicative field. FOV removes part of the foreground bounding box. Zipper uses a synthetic narrow readout stripe with random phase. These simplified effects do not reproduce full scanner acquisition.
- Mixed applies bias, motion, truncation and noise in that order. All eight modes have been seen in development. Reserve a separate generator for an unseen-artifact experiment.

## Proxy label

Call score(reference, observed, brain, lesion) using the original image and its fixed foreground mask. U is 0.50 times masked mean local SSIM (7-pixel window, range 1, clipped to [0,1]), plus 0.30 times edge retention and 0.20 times contrast retention. Edge strength is Laplacian variance after Gaussian smoothing. Contrast is the 90th minus 10th percentile. Retention uses the smaller divided by the larger value with epsilon stabilization to penalize artificial increases as well as losses. Tumor SSIM and contrast-to-noise ratio relative to a five-pixel outer ring are descriptive only. Blank ROI fields indicate insufficient support. Neither clean references nor masks should be model inputs.

The draft rule uses REJECT below 0.70, GOOD above 0.80 and BORDERLINE including both endpoints. Exclude borderline cases from binary training and retain them for separate analysis. These are experimental labels, separate from predicted triage actions. The comparison script assesses SSIM, severity and the composite. Do not optimize against the test set.

## Pilot checks and interpretation

All 300 serialized arrays have distinct hashes matching their manifest entries. Each of 12 sources has one noisy control and 24 degraded versions. Nine sources had adequate lesion support, yielding 225 ROI values. Mean utility decreased by grade within each family. All 12 controls were GOOD. Every severe bias and zipper variant was also GOOD. Inspect localized effects before relying on a global score. No human judgment or clinical validity follows from these results.

| Center | GOOD | BORDERLINE | REJECT |
|---|---:|---:|---:|
| 0.70 | 212 | 28 | 60 |
| 0.75 | 198 | 24 | 78 |
| 0.80 | 177 | 35 | 88 |

## Blinded development review

Use only the blinded folder with authorized reviewers. Keep private_key.csv, the score sheets and examples out of view. Copy the template for each reviewer. On each coded slice assess whether the visible brain boundary and internal anatomical landmarks can be distinguished. Use GOOD for clearly assessable, BORDERLINE for uncertain and REJECT for obscured or missing features. Note localized defects and uncertainty. This rubric is for technical review only. Obtain any required approval before human evaluation.

    python src/review.py runs/phase3 runs/phase3/reader1.csv

The script requires one rating per code. It prints raw agreement and recall by grade. Missing classes have blank recalls. The 100 random variants include related examples from 12 training groups. They are suitable for rubric development only. Run a separate grouped validation study before freezing weights and cutoffs. Preserve independent calibration and test cohorts. Phase 4 must regenerate new data and repeat leakage, duplicate and shortcut checks.
