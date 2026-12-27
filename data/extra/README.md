# Extra Dataset Catalog & Research Extension Guide

**Location:** `project/data/extra/`  
**Purpose:** Supplementary medical neuroimaging cohorts and clinical metadata to extend the AI-Assisted 2D MRI Quality Assurance framework.

---

## 1. Directory Structure

```text
extra/
├── README.md                              # This documentation file
├── extra_slices_manifest.csv              # Master manifest (4,512 slices across 188 subjects)
│
├── metadata/                              # Clean CSV and Excel metadata spreadsheets
│   ├── oasis_clinical_demographics.csv    # 436 sessions, Age (18-96), CDR Dementia (0-2), MMSE, Brain Volume (nWBV)
│   ├── oasis_clinical_demographics.xlsx   # Original Excel version
│   ├── oasis_test_retest_reliability.csv  # 20 repeat scan pairs with test-retest delay days (1-89 days)
│   ├── oasis_test_retest_reliability.xlsx # Original Excel version
│   ├── brats_hospital_sites_mapping.csv   # 1,255 subjects mapped across 23 clinical hospital sites (Site No)
│   ├── brats_hospital_sites_mapping.xlsx  # Original Excel version
│   ├── meningioma_clinical_imaging_parameters.csv # 1,141 patients with WHO Histological Grade & voxel resolution
│   ├── meningioma_clinical_imaging_parameters.xlsx # Original Excel version
│   └── consolidated_clinical_catalog.csv  # Consolidated cross-cohort patient lookup (2,832 subjects)
│
├── pediatric/                             # Pediatric Brain Tumor Cohort (BraTS-2023-PED)
│   ├── manifest.csv                       # Slice manifest (2,376 slices across 99 subjects)
│   └── images/                            # Standardized 2D axial slices (.npy, 128x128 float32)
│
├── meningioma/                            # Intracranial Meningioma Cohort (BraTS-2023-MEN)
│   ├── manifest.csv                       # Slice manifest (2,136 slices across 89 subjects)
│   └── images/                            # Standardized 2D axial slices (.npy, 128x128 float32)
│
└── sample_3d_volumes/                     # Uncompressed 3D NIfTI volumes for visual inspection (ITK-SNAP / 3D Slicer)
    ├── BraTS-PED-XXXXX-XXX-t1n.nii.gz
    ├── BraTS-PED-XXXXX-XXX-t1n.nii.gz
    ├── BraTS-PED-XXXXX-XXX-t1n.nii.gz
    ├── BraTS-MEN-XXXXX-XXX-t1n.nii.gz
    ├── BraTS-MEN-XXXXX-XXX-t1n.nii.gz
    └── BraTS-MEN-XXXXX-XXX-t1n.nii.gz
```

---

## 2. How to Use These Extra Datasets in Your Research

### A. Multi-Center Hospital Site Generalization Audit
Load `metadata/brats_hospital_sites_mapping.csv` to partition your test evaluations by hospital site (`Site No 1`, `Site 18`, `Site 4`, etc.). This verifies whether your QA model maintains diagnostic specificity across different imaging facilities and scanner manufacturers.

### B. Clinical Subgroup & Dementia Stratification
Load `metadata/oasis_clinical_demographics.csv` to group OASIS test slices by:
- Age bracket (Young Adults 18-45 vs Elderly 70-96)
- Dementia Severity (`CDR 0` Cognitively Normal vs `CDR 0.5/1.0/2.0` Alzheimer's Dementia)
- Normalized Whole Brain Volume (`nWBV`) to prove cortical atrophy does not cause false-positive image rejections.

### C. Pediatric Zero-Shot Domain Transfer
Load `pediatric/manifest.csv` and evaluate your trained model on the pediatric slice cohort. Children have unique intracranial volume ratios, thinner skulls, and distinct tissue contrast. Demonstrating strong degradation sensitivity on children establishes clinical readiness for pediatric bedside imaging.

### D. Tumor Pathology Generalization (Glioma vs. Meningioma)
Evaluate on `meningioma/manifest.csv`. Meningiomas are extra-axial dural-based tumors, whereas gliomas are intra-axial parenchymal tumors. Showing invariant QA performance proves the network detects physical acquisition artifacts rather than specific tumor morphologies.
