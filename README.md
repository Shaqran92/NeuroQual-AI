# NeuroQual-AI

**Brain MRI quality assessment with simulated artifacts and lightweight neural networks**

[Quick start](#quick-start) · [Architecture](#architecture) · [Methodology](#methodology) · [Results](#results) · [Research guide](#research-guide) · [Roadmap](#roadmap)

NeuroQual-AI investigates whether a model can detect degradation in a single brain MRI slice without seeing a clean reference. The project began with quality control for point-of-care, ultra-low-field MRI. The current experiments use conventional-field images with simulated artifacts.

**The main finding through Phase 7** is that a strong average score can hide systematic failures. The Residual CNN averaged **97.66% patient-weighted balanced accuracy** on synthetic validation images. Across three training seeds, it detected **1 to 33 of 89** severe bias-field cases. That gap motivates the artifact-specific evaluation below.

> **Research use only.** These results measure agreement with synthetic quality labels. They do not establish diagnostic utility, scanner performance or clinical readiness. Independent testing on real ultra-low-field acquisitions and expert-rated scans remains open.

## Quick start

The simulator and labeling tests run without MRI datasets, model weights or a GPU. The commands below use PowerShell and the project's Python 3.14 environment.

```powershell
git clone https://github.com/Shaqran92/NeuroQual-AI.git
cd NeuroQual-AI/FYP-II
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p "test_simulator.py"
python -m unittest discover -s tests -p "test_quality_v2.py"
```

The two suites contain 14 tests. To try one example, start Python in `FYP-II/` and paste the following code. It creates an artificial image, applies three levels of bias-field corruption and prints the quality score, label and limiting measurement.

```python
import sys
import numpy as np

sys.path.insert(0, "src")
from simulator import simulate
from quality_v2 import score_v2

y, x = np.mgrid[-1:1:128j, -1:1:128j]
mask = x**2 + y**2 < 0.65
reference = mask * (0.55 + 0.20 * np.cos(24 * x) + 0.12 * np.sin(20 * y))

for level in (1, 2, 3):
    observed, _ = simulate(reference, "demo", "bias", level)
    result = score_v2(reference, observed, mask)
    print(level, round(result["utility"], 3), result["proxy_label"], result["limiting_metric"])
```

Expected output with the released configuration

```text
1 0.919 GOOD gain_score
2 0.812 GOOD gain_score
3 0.653 REJECT gain_score
```

This example computes a reference-based training label. A trained classifier instead receives only the observed image.

## Architecture

```mermaid
flowchart TD
    A[Authorized MRI volumes] --> B[Audit and group patients]
    B --> C[Normalize and extract 128 x 128 slices]
    C --> D[Simulate controls and artifacts]
    C -->|Reference and foreground mask| E[Quality labeling v2.2]
    D -->|Observed slice| E
    D -->|Observed slice only| F[Image classifier]
    E -->|Training targets| G[Fit and evaluate]
    F -->|Predictions| G
    G --> H[Patient-weighted and artifact-specific results]
    D --> I[Spatial bias detector]
    I --> J[Experimental review policy]
    F -->|Compact CNN score| J
```

The three neural architectures are alternatives. The experimental bias detector augments the Compact CNN.

| Model | Implementation | What was trained |
| --- | --- | --- |
| [Compact CNN](FYP-II/src/p5_cnn.py) | Four strided convolution blocks with 12, 24, 48 and 64 channels, global average pooling and a binary head | All layers |
| [Residual CNN](FYP-II/src/p7_train.py) | Three downsampling stages with 12, 24 and 48 channels, residual blocks, batch normalization and SiLU | All 68,245 parameters |
| [MobileNetV2](FYP-II/src/p7_mobile.py) | Grayscale replicated across RGB channels, ImageNet normalization and a frozen pretrained encoder | A 1,281-parameter linear head on 1,280 features |
| [Bias detector](FYP-II/src/p7_ablation.py) | Gradient-boosted trees using intensity summaries and spatial measurements from an 8 × 8 grid | Bias-related rejects versus GOOD training images |

The [inference wrapper](FYP-II/src/p7_predict.py) checks checkpoint integrity and accepts a finite 128 × 128 image scaled to [0, 1]. Trained weights are excluded from Git.

## Methodology

### 1. Group patients before generating variants

The [audit](FYP-II/docs/audit.md) examines patient overlap, repeated visits, duplicate images and conflicting assignments. Related slices and simulated derivatives inherit the same patient partition. BraTS GLI native T1 supplies the development cohort. OASIS is reserved for transfer analysis, while meningioma and pediatric cohorts remain in reserve.

| BraTS GLI partition | Patient groups | Simulated images | Binary quality examples | Role |
| --- | ---: | ---: | ---: | --- |
| Training | 736 | 62,625 | 53,104 | Fit parameters |
| Validation | 170 | 14,550 | 12,364 | Select checkpoints and investigate failures |
| Calibration | 114 | 9,750 | 8,283 | Reserved for probability and threshold calibration |
| Internal test | 113 | 9,300 | 7,900 | Reserved for evaluation after model selection |

The split is retrospective. Earlier pilot work involved some of these sources, including OASIS. The internal split does not represent an unseen hospital. See the [cohort boundaries](FYP-II/docs/protocol.md) and [complete dataset counts](FYP-II/docs/phase4.md).

### 2. Simulate eight degradation families

Each retained source plane produces **25 variants** comprising one noisy control and three severity levels for each family.

| Family | Simulated change |
| --- | --- |
| Motion | Movement during acquisition |
| Rician noise | Magnitude noise |
| Fourier truncation | Loss of high-frequency information and ringing |
| Resolution loss | Reduced spatial detail |
| Bias field | Smooth intensity variation |
| Field-of-view cropping | Missing peripheral anatomy |
| Zipper | Narrow line interference |
| Mixed | Combined degradations |

The [simulator](FYP-II/src/simulator.py) uses deterministic seeds and [versioned settings](FYP-II/config/simulator.json). These are approximations derived from reconstructed magnitude images. The original scanner k-space is unavailable.

### 3. Derive quality labels independently of the artifact name

The [v2.2 rule](FYP-II/docs/phase3_quality_v2.md) compares an observed slice with its clean reference inside a fixed foreground region. The global score combines structural similarity, edge retention and contrast retention. Two additional measurements penalize smooth intensity drift and narrow line errors that global averaging can hide.

```text
global score = 0.50 × masked SSIM + 0.30 × edge retention + 0.20 × contrast retention
quality      = min(global score, spatial gain score, line score)
```

| Score | Label | Binary training |
| --- | --- | --- |
| Above 0.80 | GOOD | Negative class |
| 0.70 through 0.80, inclusive | BORDERLINE | Excluded |
| Below 0.70 | REJECT | Positive class |

The reference, masks, patient ID, corruption parameters and artifact family are withheld from the image classifier. The simulator's severity level and the quality label answer different questions. A BORDERLINE reference label is also distinct from a model deciding to send an image for REVIEW.

### 4. Evaluate two separate outcomes

- **Simulated stress.** The Phase 6 experiment compares simple and diverse artifact training on matched source slices. Controls and grade 1 are low stress. Grades 2 and 3 are high stress. Evaluation uses all 14,550 validation variants.
- **Quality agreement.** The binary task predicts the v2.2 label on 12,364 validation images, including 8,210 GOOD and 4,154 REJECT images. The other 2,186 validation images are BORDERLINE.

[Patient-weighted balanced accuracy](FYP-II/src/p5_stats.py) gives each patient equal total weight across their images, then averages weighted sensitivity and specificity. Patient-level bootstrap intervals use 2,000 resamples. Variation across training seeds measures a different source of uncertainty.

## Results

**All 17 Phase 6–7 training runs completed.** Results below use validation data. Seed columns report patient-weighted balanced accuracy as percentages. The multi-seed experiments used a maximum of 30 epochs and early stopping after five epochs without sufficient improvement.

### Simulated stress · Phase 6

| Compact CNN training | Seed 17 | Seed 42 | Seed 73 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Simple · three families | 79.53 | 79.40 | 77.80 | 78.91 |
| Diverse · sampled from eight families | 91.41 | 92.22 | 92.01 | 91.88 |

Diverse training improved validation performance by about **13 percentage points** on the shared panel. The planned independent-generator challenge remains pending.

### Binary quality agreement · Phases 5–7

| Model | Seed 17 | Seed 42 | Seed 73 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Compact CNN | 97.03 | 97.25 | 97.50 | 97.26 |
| Residual CNN | 97.00 | 97.88 | 98.09 | **97.66** |
| Frozen MobileNetV2 + linear head | 95.41 | 95.46 | 95.54 | 95.47 |

The [Phase 5 baselines](FYP-II/docs/phase5_results.md) scored 50.00% for the majority rule, 65.12% for the Laplacian threshold, 88.54% for logistic regression and 93.58% for the random forest. The neural model comparison is descriptive. The highest validation mean alone does not establish superiority on unseen data.

### Failure analysis · Phase 7

**Severe bias fields.** The Residual CNN's selected checkpoints detected 33, 1 and 26 of 89 cases for seeds 42, 17 and 73. The following paired study tested a separate spatial detector with the Compact CNN. Its automatic rejection threshold was selected using a reserved subset of training groups.

| Compact CNN seed | Original hits / 89 | With spatial detector / 89 | Extra GOOD images rejected / 8,210 | Total flagged with REVIEW / 89 |
| --- | ---: | ---: | ---: | ---: |
| 42 | 7 | 34 | 39 | 59 |
| 17 | 1 | 34 | 40 | 59 |
| 73 | 10 | 36 | 37 | 59 |

The exploratory review policy sent 311–321 of 12,364 images for review, depending on the seed. **30 severe cases remained undetected** for every seed. Flagged counts include both automatic rejections and referrals.

**Shortcut learning.** A corner-only random forest scored 73.34%, showing that peripheral pixels contain predictive information. Swapping corners between different patients changed 36 of 12,364 Compact CNN decisions for seed 42. This measures sensitivity to one perturbation and cannot rule out other shortcuts.

**Loss ablations.** On MobileNetV2 seed 42, standard weighted binary cross-entropy detected 3 severe bias cases at 95.46% balanced accuracy. Focal loss detected 4 at 95.13%, and eightfold bias-positive weighting detected 7 at 93.70%. Both alternatives reduced overall performance.

See the [Phase 7 protocol](FYP-II/docs/phase7_protocol.md) and [detailed findings](FYP-II/docs/phase7_results.md) for the controls and trade-offs.

## Research guide

| Phase | Documentation | Code entry points |
| --- | --- | --- |
| 1–2 | [Protocol](FYP-II/docs/protocol.md) · [Data audit](FYP-II/docs/audit.md) | [Audit](FYP-II/audit.py) · [Verify splits](FYP-II/tests/verify.py) |
| 3 | [Simulator](FYP-II/docs/phase3.md) · [Quality v2.2](FYP-II/docs/phase3_quality_v2.md) | [Simulation](FYP-II/src/simulator.py) · [Labeling](FYP-II/src/quality_v2.py) |
| 4 | [Dataset generation](FYP-II/docs/phase4.md) | [Generate](FYP-II/src/p4_generate.py) · [Verify](FYP-II/src/p4_verify.py) |
| 5 | [Study design](FYP-II/docs/phase5_design.md) · [Pilot results](FYP-II/docs/phase5_results.md) | [Design](FYP-II/src/p5_design.py) · [Evaluate](FYP-II/src/p5_evaluate.py) |
| 6 | [Training](FYP-II/docs/phase6.md) · [Recovery](FYP-II/docs/phase6_recovery.md) | [Train](FYP-II/src/p6_train.py) · [Track](FYP-II/src/p6_progress.py) |
| 7 | [Ablations and neural comparisons](FYP-II/docs/phase7_results.md) | [Train](FYP-II/src/p7_train.py) · [Report](FYP-II/src/p7_report.py) · [Check](FYP-II/tests/check_phase7.py) |

### Reproducing the full study

1. Read the [FYP-II setup guide](FYP-II/README.md) before running the audit. The scripts expect separately authorized source archives, legacy manifests and the original sibling directory layout.
2. Review the [training dependencies](FYP-II/config/phase5_requirements.txt). The recorded environment used Windows, Python 3.14 and CPU PyTorch. The Phase 7 trainer uses Windows file locking. MobileNetV2 also requires a compatible torchvision installation and the [expected local pretrained weights](FYP-II/src/p7_mobile.py).
3. Follow the phases in order. Generate and verify local manifests and shards before fitting models. Later integrity checks depend on prior run records. The public repository excludes scans, individual predictions, manifests, checkpoints and run caches.
4. Keep calibration, test and transfer cohorts separate from model selection. Use the [planned evaluation protocol](FYP-II/docs/phase5_design.md) before opening reserved outcomes.

The [original notebooks](notebooks/) and [historical changelog](README_WHAT_CHANGED.md) document FYP-I. Use the [v1.0.0 snapshot](https://github.com/Shaqran92/NeuroQual-AI/tree/v1.0.0) for that workflow and the [v2.0.0 snapshot](https://github.com/Shaqran92/NeuroQual-AI/tree/v2.0.0/FYP-II) for the Phase 1–7 source release.

## Roadmap

The following work is proposed. The order prioritizes independent evidence and preserves the existing evaluation plan.

| Stage | Next question | Planned work |
| --- | --- | --- |
| 8–10 · Artifact robustness | Can we improve the weakest artifact family without excessive false rejection? | Audit failure cases, test bias-field estimation and compare spatial, frequency and multi-task models with matched ablations. |
| 11–12 · Transfer | Do slice-level findings hold across volumes and real acquisitions? | Generate consistent neighboring slices, compare 2D and 2.5D inputs and prepare an independent expert-rated motion cohort. |
| 13–14 · Calibration and testing | How often can the model decide automatically at a specified error rate? | Freeze models, calibrate review thresholds, run the independent challenge and evaluate reserved cohorts with patient-level uncertainty. |
| 15–17 · Interpretation and deployment | Can reviewers inspect failures and run the model efficiently? | Test explanations, prototype a volume viewer and API, benchmark CPU inference and add deployment regression tests. |
| 18 · Reporting | Which findings replicate and where do they fail? | Publish aggregate comparisons, failure cases, reproducibility instructions and a research manuscript. |

## Project team

Shaqran Hussain · Sameer Ahmed · Inam Ali

Department of Software Engineering, Mehran University of Engineering and Technology, Shaheed Zulfiqar Ali Bhutto Campus, Khairpur
