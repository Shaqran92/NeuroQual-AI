# Phase 1 | Research protocol, draft for supervisor review

The original Colab experiment is a historical pilot. Never resume its checkpoints for a claim of independent testing. Use the new volume allocation before generating any additional examples. Patient groups have been exposed to prior pilot development, so the internal evaluation is retrospective. OASIS also appeared in previous mixed-source development. A future untouched cohort is preferable for confirmatory claims.

## Primary question

Does the same compact CNN trained with structural quality labels improve patient-weighted balanced accuracy relative to severity training on an independent reference outcome? Freeze the endpoint and eligible population before training. Seek qualified blinded reader assessments under appropriate permission or a compatible, independently validated downstream endpoint. If neither is available, compare simple and expanded simulators on a separate generator with held-out degradations and identical severity targets. Report synthetic robustness only.

## Data boundaries

Use grouped BraTS GLI native T1 for model development. Aim for 65% training, 15% validation, 10% calibration and 10% testing by conservative group. Interleave site strata, shuffle within each using seed 42. This is not a held-out hospital test. Keep OASIS outside training, threshold selection and tuning. Keep MEN and PED in reserve pending source and label review. Do not reuse the old pilot CSV or notebooks as training entry points. Discard prior split assignments. Maintain the same partition for all visits, slices, modalities and synthesized variants.

Train with seeds 17, 42, 73. Choose models on validation only. Prespecify how to separate probability fitting from decision calibration. Use common test IDs, report raw counts, both classes, review workload, grouped uncertainty and failure cases. Evaluate once after freezing configuration and code. Rebuild every downstream artifact if identity reconciliation changes a split.

## Responsibilities and open decisions

Supervisor review, allowed data uses, independent labels and GPU costs are pending. Time a full epoch and multiply by seeds, epochs and planned model runs before committing GPU resources.

## Historical notebook migration

See reports/notebook_inventory.csv and reports/notebook_changes.diff for code comparisons. Replace notebook 01's old inventories and notebook 02's original split logic with the FYP-II audit. Preserve their original outputs elsewhere. Do not port notebook 03's positional test selection, capped training or threshold fallback. Regenerate synthetic variants with provenance and field-specific quality checks in phases 3–4. The current legacy labels are usable only to debug the pipeline.
