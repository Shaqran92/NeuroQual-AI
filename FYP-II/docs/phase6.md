# Phase 6 | Local training guide

Current progress (local file ../runs/phase6/progress.md) · Latest worker update (local file ../runs/phase6/status.json) · Locked plan (local file ../runs/phase6/plan.json) · [Research design](phase5_design.md)

The local CPU worker runs independently of chat. Leave Windows awake and powered for continued progress. No sleep or power settings were changed. The worker uses three PyTorch threads and one active model. The live report refreshes after changes to status.json. Reopen the file if your editor does not auto-refresh.

## Experiments

- Simple and diverse runs use seeds 17, 42 and 73, in pairs. Both start with the same Compact CNN weights per seed and use 25,050 training images (2,505 source slices). Both use the same 14,550 validation examples. The label is simulated stress level. High grades 2 and 3 count as positive. These runs do not estimate diagnostic quality.
- Utility runs use the same three seeds, starting with 42, and 53,104 training and 12,364 validation images. They predict v2.2 GOOD versus REJECT. The prior one-epoch checkpoint is not reused. The border-only forest, bias and zipper concerns from Phase 5 remain relevant.
- Do not pool endpoints. The independent challenge, calibration, test and external scoring are reserved for later phases. Residual CNN and MobileNetV2 are outside this nine-run core queue. Timing and resources for those larger architectures still require assessment.

The queue uses a maximum of 30 epochs per fit. Stop after five consecutive epochs without improvement greater than 0.001 in patient-weighted validation balanced accuracy. At each epoch, deterministic ordering uses seed times 1000 plus epoch number. Validation decisions use 0.5. Each selected checkpoint is reloaded and scored before marking a run complete. Only completed runs enter results.csv. Early stopping can substantially reduce runtime.

## Local evidence and controls

Each run directory stores the sample list, initialization fingerprint, history, selected state, latest restart checkpoint and validation scores. complete.json is created only after the final replay. The monitor validates the final checkpoint and prediction hashes and recomputes confusion counts from the prediction file. All identifiers and model artifacts are private.

To request a pause at the end of the active epoch, create an empty runs/phase6/pause.flag. To resume after the worker exits, rename that flag if present and run .\resume_phase6.ps1 in PowerShell from FYP-II. This also recovers after reboot. The current epoch is repeated if interrupted. Do not start two workers. Resume requires the same code, environment, Phase 4 index and Phase 5 fingerprints. If an error occurs, inspect the most recent errors log before resuming.

To refresh the report once, run python src/p6_progress.py from FYP-II. This reads saved predictions and metrics only.
