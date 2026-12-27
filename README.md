# AI-Assisted 2D Quality Assurance for Point-of-Care Ultra-Low-Field MRI

**Advanced working title:** Diagnostic-Utility-Aware Quality Assurance for Point-of-Care Ultra-Low-Field MRI: Physics-Based Simulation, Task-Driven Labels and Risk-Controlled Triage  
**Department:** Software Engineering, MUET Shaheed Zulfiqar Ali Bhutto Campus, Khairpur  
**Supervisor:** [Supervisor Name]

| Member | Roll no. | Role | Responsibilities |
|---|---|---|---|
| Shaqran Hussain | withheld | Group Leader | Simulator, utility labels, data governance, evaluation protocol |
| Sameer Ahmed | withheld | Assistant Group Leader | CNN models, calibration, conformal triage, Grad-CAM |
| Inam Ali | withheld | Member | Preprocessing, generalization cohorts, latency, INT8/ONNX |

---

## 1. Summary

Point-of-care ultra-low-field (ULF) MRI (about 0.064 T, e.g. Hyperfine Swoop) allows bedside brain imaging, but its low signal-to-noise ratio makes images vulnerable to motion, noise and field-of-view problems. Where no expert is present, an automatic check can tell the operator to re-scan before the patient leaves.

This project builds a lightweight 2D slice-level quality classifier (GOOD / REJECT) trained on conventional-field brain MRI with simulated ULF-like degradations, plus risk-controlled triage (ACCEPT / REVIEW / REJECT), and measures how far the approach transfers to real ULF data.

## 2. Scope and honesty rules

> **Scope.** Experiments use OASIS-1 (1.5 T) and BraTS 2023 (multi-institutional, 1.5 T and 3 T) with *synthetic* corruptions. Nothing has been validated on real ULF scanners or against radiologist ratings. No result may be read as clinical validity.

1. **No result is written in this README.** Every metric, table and figure must come from an executed notebook with saved output.
2. A fix is marked **Verified** only after the notebook has run end to end and the output is saved. "Implemented" means the code exists but has not been checked.
3. No hardcoded results, no silent fallbacks (a missing file raises an error), and every printed verdict depends on a computed value.
4. All splits are by subject; thresholds, calibrators and normalisers are fitted on training or validation data only.

## 3. Status of the review fixes

Status values: **Implemented** (code written, not run), **Verified** (run, output saved), **Open** (not done).

| ID | Issue | Status | What must be shown to mark it Verified |
|---|---|---|---|
| E1-E3, E9 | Hand-typed results and pre-written conclusions | Implemented | Searching the notebooks for literal metric values finds nothing |
| E4, E5 | Full training of all three models (about 30 epochs); Residual CNN present | Implemented | Training logs and saved checkpoints for each model |
| E6, E15 | Same test slice IDs for all models; McNemar runs | Implemented | McNemar output on identical IDs |
| E7, A3 | Simulator feeds the data | **Open until the dataset is regenerated** | Manifest shows the new corruptions and noise floor |
| E8, A4 | Conformal triage (see 5.5) | Implemented | Empirical test miss rate vs target, with interval |
| E10, A2 | Utility-based labels (see 5.3) | Implemented | Score-vs-severity table; threshold-sensitivity table |
| E11 | One label coding: GOOD = 0, REJECT = 1 | Implemented | Single `assign_label` used by all notebooks |
| E12, A1 | Noise-floor fix (see 5.2) | **Open until the dataset is regenerated** | Background-noise audit shows no BraTS/OASIS gap |
| E13 | No silent fallbacks | Implemented | Wrong path raises an error |
| E14 | Raw volume extraction code | Implemented | Run locally (see 9), manifest regenerated |
| E16, E17 | Extra-cohort evaluation; manifest columns | Implemented | Manifest column check passes |
| E18 | 1,000 bootstrap replicates; BCE vs focal | Implemented | Both results in output |
| E19, A6 | OASIS to BraTS and BraTS to OASIS | Implemented | Both directions, also with mask-trained models |
| A7 | **3+ seeds** | **Open** | Mean and spread over seeds |
| A7 | **Simulator ablation** (image-domain vs k-space) to answer RQ1 | **Open** | Ablation table |
| A6 | **Leave-site-out** on the 23 BraTS sites | **Open** | Per-site held-out results |
| A5 | **Real-ULF probe** (LISA, ds006557) | **Open** | Results with limitations stated |
| A8 | CPU latency (median, 95th percentile), INT8, ONNX | Implemented | Output saved |
| A9 | Multi-task head (artifact type) | Open (optional) | |

## 4. Data governance (corrected)

**Sources**
- **BraTS 2023 adult glioma (GLI), 1,251 subjects:** multi-institutional, 1.5 T and 3 T, skull-stripped and co-registered. Used: native T1 (t1n); T2w and T2-FLAIR are planned additions (Hyperfine scanners acquire T1, T2 and FLAIR). Tumour masks (`seg`) are used only to define a lesion region, never as quality labels. Site metadata allows leave-site-out testing.
- **OASIS-1, 416 subjects / 436 sessions, T1 MPRAGE:** per the OASIS-1 fact sheet, each session provides raw individual scans (3-4 repeats), an averaged image, an atlas-registered gain-field-corrected image, a brain-masked version, and a tissue segmentation. Only the brain-masked version is skull-stripped. **State which version was used for the slices.** Raw scans keep realistic background noise.
- **Extra cohorts:** BraTS-PED (99 subjects, 2,376 slices) and BraTS-MEN (89 subjects, 2,136 slices). They share the BraTS pipeline, so they test pathology and age, not scanner shift.

**Slices:** 52,350 primary slices (128 x 128, float32), split 70.4 / 14.8 / 14.7 % by subject root (36,870 / 7,770 / 7,710 slices); binary test subset 5,397 slices (771 GOOD, 4,626 REJECT, severity 1 excluded). Repeat OASIS sessions stay in one partition.

**Excluded, and why**

| Excluded | Reason |
|---|---|
| T1 post-contrast (t1c) | ULF bedside scanners do not use contrast |
| Slices with under 15% brain area | Mostly background; would create trivial shortcuts |
| Raw archives (about 50 GB) | Too large for Colab; processed slices kept instead |
| Redundant repeat scans | Treated as one subject group to avoid pseudo-replication |

BraTS T2w and FLAIR are co-registered, so they are *not* excluded for misalignment; they are simply not yet used. OASIS-1 is Analyze (.hdr/.img), not DICOM.

**Terms of use:** OASIS-1 and BraTS are used under their own data use terms (check each before sharing any slices; do not assume a Creative Commons licence).

## 5. Methods (corrected)

### 5.1 Pipeline
Reorient to RAS+, select slices (at least 15% brain area), robust percentile normalisation (0.5 / 99.5), resize to 128 x 128, add noise floor, apply degradations on the fly, label, split by subject.

### 5.2 Noise floor (replaces the fixed sigma = 0.005)
Add a Rician noise floor to **every** image, clean and degraded, with sigma drawn per image from a range matched to the measured OASIS background (your audit shows OASIS background std above 0.01), for example sigma0 ~ Uniform(0.005, 0.03). A fixed value would itself become a "constant noise = clean" shortcut. Degradation noise is added on top. Re-run the background-noise audit after regenerating the data; the BraTS-OASIS gap should disappear.

### 5.3 Degradations
| Family | Implementation | Name to use |
|---|---|---|
| Motion | Split ky lines into segments; per segment apply a small translation (linear phase ramp in k-space) and, for rotation, rotate then re-transform; severity sets shift size and number of corrupted segments | Rigid motion ghosting |
| (If kept) smooth phase modulation S(kx,ky)·exp(iα sin(...)) | Phase-encode ghosting; do **not** call it rigid motion |
| Rician noise | Magnitude of image plus two Gaussian channels, calibrated to ULF SNR | Rician noise |
| FOV truncation | Remove a fraction of the **brain bounding box** from one side | Anatomical FOV cut |
| k-space truncation | Zero the outer k-space (low resolution, Gibbs ringing) | Resolution loss / Gibbs ringing (a k-space cut-off does not cause wrap-around; wrap-around comes from an undersampled FOV) |
| Bias field | Smooth multiplicative coil sensitivity | RF bias field |

### 5.4 Labels (one definition only)
Keep severity (0-3) for stratified reporting, but define the **label** from a continuous utility score:

- `SSIM_brain`: mean local SSIM over the brain mask, with the mask taken from the **clean** image.
- `ER_brain`: edge retention (Laplacian variance ratio inside the brain mask). It saturates for noise (noise raises Laplacian variance), so use it with SSIM and contrast loss, not alone.
- `U = w1·SSIM_brain + w2·min(ER_brain, 1) + w3·contrast retention`; set the weights by a small validation experiment, not by fiat.
- For BraTS, add **lesion-region** metrics (lesion CNR and ROI SSIM) from the tumour mask.
- REJECT if `U < theta`; choose `theta` on validation data after a blinded visual check of about 100 random images by the group, and report a +/-0.05 sensitivity table.
- BORDERLINE = a band of width delta around theta; excluded from binary training, analysed in the REVIEW zone.

### 5.5 Risk-controlled triage (corrected)
Let `p = P(REJECT | x)` from the calibrated model. Use calibration slices from validation subjects (one slice per subject, or subject-level resampling, because slices from one person are not exchangeable).

- **Accept threshold** (controls missed rejects): with `n` calibration REJECT scores sorted ascending, set `tau_accept` = the `floor(alpha·(n+1))`-th smallest score (0 if that index is 0). A new REJECT slice then falls below `tau_accept` with probability at most `alpha`.
- **Reject threshold** (controls false rejections of good scans): with `m` calibration GOOD scores sorted ascending, set `tau_reject` = the `ceil((1-beta)·(m+1))`-th smallest score.
- Zones: ACCEPT if `p < tau_accept`; REJECT if `p >= tau_reject`; otherwise REVIEW. If `tau_accept > tau_reject`, there is no REVIEW zone; set both to the same value and report it.
- Report the **empirical** test miss rate (with an interval), the false-reject rate and the zone fractions next to alpha and beta. The guarantee is marginal and only holds under exchangeability; say so.

### 5.6 McNemar
`chi2 = (|b-c|-1)^2/(b+c)`, where `b` = model A correct and B wrong, `c` = the reverse, on identical test slice IDs.

## 6. Experiments

| ID | Experiment | Notes |
|---|---|---|
| X1 | Main benchmark: 3 CNNs + 5 classical baselines on the full binary test set | BCE main, focal comparison; same full train and test sets for every model |
| X2 | Per-family, per-severity, per-dataset tables | From saved predictions |
| X3 | 3 seeds | Report mean and spread |
| X4 | Simulator ablation: image-domain vs k-space; noise floor on/off | Answers RQ1 |
| X5 | Label ablation: severity labels vs utility labels | Answers RQ2 |
| X6 | Shortcut tests: metadata probes; model trained on masked input vs unmasked | Verdict computed, not typed |
| X7 | OASIS to BraTS, BraTS to OASIS (also mask-trained variant) | Otherwise the background gap dominates |
| X8 | Leave-site-out (23 BraTS sites) | |
| X9 | Calibration (ECE) from real logits; triage on test | Section 5.5 |
| X10 | Extra cohorts (PED, MEN), severity-1 excluded, sorted and stratified | |
| X11 | Real ULF (LISA, ds006557) | Read LISA's QA label description first; qualitative if no labels |
| X12 | CPU latency (median, 95th percentile), INT8, ONNX | No fixed millisecond "rule"; a QA check does not need one |

Statistics: subject-clustered bootstrap with 1,000 replicates; paired tests on identical slice IDs.

## 7. Models

| Model | Parameters | Notes |
|---|---|---|
| CompactCustomCNN | printed by `count_parameters` (earlier code gave 248,929) | 4 conv stages, BatchNorm, LeakyReLU, global pooling, small head |
| ResidualCNN | **print from the class; do not copy an old number** (the old code gave 627,169, the old table said 618,977) | 4 residual stages |
| PretrainedMobileNetV2 | printed (about 2.22 M) | ImageNet weights, 1-to-3 channel replication |

Do not copy any of these figures into a report without printing them from the run.

## 8. Compute plan
Training all three models for about 30 epochs on the full train set takes many hours on CPU; use Colab GPU (T4), save checkpoints to Drive after each epoch so a disconnected session can resume, and run seeds one at a time. Keep executed notebooks as the record.

## 9. How to run
1. **Extraction and dataset regeneration (local machine, raw volumes needed):** run the extraction section of Notebook 02 where the raw OASIS-1 and BraTS files are, then regenerate the manifest and slices with the noise floor and new corruptions. The raw archives are not in the Colab folder.
2. **Colab:** upload `Google Colab/` (notebooks + `data/`), mount Drive, choose a T4 GPU, run Notebooks 01, 02, 03 in order, and save the executed notebooks.
3. **Local:** `pip install torch torchvision numpy pandas scipy scikit-learn matplotlib nibabel`, then `jupyter lab`.

## 10. Verification checklist before any number is quoted
- [ ] Dataset regenerated; manifest has all columns the notebooks use
- [ ] Background-noise audit shows no BraTS/OASIS gap
- [ ] All three models trained; checkpoints and logs saved
- [ ] All models evaluated on the same full test slice IDs
- [ ] McNemar, bootstrap, calibration, triage outputs saved
- [ ] 3 seeds, ablations X4-X6, cross-dataset X7, leave-site-out X8 done
- [ ] Parameter counts printed from the code
- [ ] README updated only from saved outputs

## 11. Open items
1. Confirm the institution; fill in the supervisor name.
2. Get supervisor approval for the advanced topic.
3. Request LISA (Synapse) and OpenNeuro ds006557 access now.
4. Verify every reference against its original source.
5. Check OASIS-1 and BraTS data use terms before sharing data.

---

## Appendix: what changed from the previous README
- Status changed from "RESOLVED" to Implemented / Verified / Open with evidence required.
- Fixed noise floor replaced by a randomised range; motion, truncation and wrap-around descriptions corrected.
- One label definition (utility score), with threshold sensitivity.
- Conformal formulas rewritten (accept threshold from REJECT scores, reject threshold from GOOD scores, subject-level calibration).
- Added missing items: 3 seeds, simulator ablation, leave-site-out, mask-trained cross-dataset runs, compute plan, where extraction runs.
- Corrected dataset notes (BraTS field strength, T2w co-registration, OASIS format and versions, licence wording) and removed copied parameter counts.
