# Phase 1–2 audit | 26 December 2026

**Decision:** Use manifests/volumes.csv for future regeneration. The new allocation passes the available identity and duplicate checks. Old model results remain historical. No model was retrained. No original data or historical notebook was rewritten.

## What changed

The original 52,350-row manifest treated 1,251 BraTS GLI scan IDs as independent. Grouping the first five numeric digits within the cohort produces 1,133 conservative groups. We found 56 prefixes spanning the old partitions. The local mapping covers every GLI scan and its 264 available nonempty cohort/local identifiers did not link different prefixes. Prefix grouping is a precaution. Full clinical patient identity cannot be established from these files.

A replay of the saved notebook's seed-42 sampling, checked against pandas, found two shared training/test prefixes affecting 84 of 600 test rows, 12 training/validation prefixes affecting 19 validation rows and 300 exact validation files reused for calibration. This reconstruction assumes the historical file order and code match the saved copies. It is not an original prediction log. See sampling evidence (local file ../reports/pilot_replay.json).

All 20 OASIS repeat IDs matched the reliability table. Keep the 436 sessions from 416 groups together as an external cohort. The prior pilot used mixed-source development. This is a retrospective transfer cohort for a newly trained BraTS-only model, not a never-seen prospective cohort.

## Verified allocation

| Role | Groups | Volumes | Original slices | Manifest rows | Binary rows after exclusions |
|---|---:|---:|---:|---:|---:|
| Training | 736 | 815 | 2,505 | 25,050 | 17,430 |
| Validation | 170 | 186 | 582 | 5,820 | 4,059 |
| Calibration | 114 | 126 | 390 | 3,900 | 2,718 |
| Internal test | 113 | 124 | 372 | 3,720 | 2,592 |
| OASIS external | 416 | 436 | 1,386 | 13,860 | 9,702 |
| MEN/PED reserve | 184 | 184 | 1,104 | 4,416 | Disabled |
| Quarantine | 4 | 4 | 24 | 96 | Disabled |

Eligible binary counts exclude borderline severity 1 and redundant variants. The loader also excludes reserve and quarantine. The 720-row pilot is indexed separately in the image cache and excluded entirely. No active partition shares a derived patient key, volume ID, source slice ID, checked volume digest, file digest or normalized float32 pixel digest with another. The tests also check order independence and repeat-session examples. See counts (local file ../reports/binary_counts.csv) and verification stamp (local file ../reports/verified.sha256).

## Source and data quality

- Inspected 114,444 NPY files across both trees. The 56,862 main and supplemental files have byte-identical Colab counterparts. One canonical copy is referenced. Files passed 128 by 128, finite and nonconstant checks.
- All 12,626 BraTS manifest member paths matched ZIP directories. For included BraTS T1n files we compared decompressed bytes after the standard 352-byte prefix. For OASIS we inspected 12 TAR archives, matched header/image pairs and hashed image payloads. This does not establish that old derived pixels were generated correctly from those volumes. No unrelated archive or modality is certified.
- The OASIS manifest's disc-number field disagreed with its archive name or was blank in 397 rows. Use the actual archive and member fields. Reconciled 144 incorrect archive/member references (local file ../reports/oasis_path_corrections.csv) by session. Future preprocessing must use the actual averaging count and validate source geometry.
- Found 4,175 redundant variants within source slices across the main and supplemental sets. Of these, 323 disagree with the retained label, including 144 main-cohort examples. The loader prefers the clean or lowest-severity version and records the omitted paths in duplicates.csv (local file ../reports/duplicates.csv). Rebuild and verify the truncation generator before final training. Recounting old labels cannot validate quality.
- Compared 6,363 clean images using centered normalized 16 by 16 thumbnails, then full-resolution correlation for candidates at or above 0.995. Quarantined both members of each pair passing 0.99 full-resolution correlation. One pediatric pair also shared identical T1n payloads and 18 pixel hashes. The other is a similarity flag only. See conflicts (local file ../reports/conflicts.csv). This heuristic may miss transformed duplicates. It does not prove clinical identity.
- Only the historical pilot metadata and image signatures were audited. No expert reference labels or clinical performance were established. Require a fresh full audit after source changes.

## Next gate

Resolve quarantined cases with authoritative metadata before reuse. Keep them excluded if unresolved. Confirm dataset permissions and reference outcomes with the supervisor. Preserve the current allocation, regenerate new corruptions and labels by source volume, then repeat the overlap and duplicate checks on the regenerated data.
