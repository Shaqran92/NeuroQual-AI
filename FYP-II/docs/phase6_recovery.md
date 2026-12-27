# Phase 6 recovery

Follow the recovery dashboard (local file ../runs/phase6_recovery/progress.md), worker status (local file ../runs/phase6_recovery/status.json) and resumed training log (local file ../runs/phase6_recovery/resumed.log). The original runs/phase6 folder is an unchanged historical snapshot. Its status still shows the original error.

All 63 files were copied and compared by SHA-256 before resuming. The source hashes are in original_hashes.json. The first seven runs were complete. Utility seed 17 resumed from its epoch 5 model and AdamW state, keeping the selected epoch 4 model. The last pending experiment is utility seed 73. No locked cohort is involved.

The recovery launcher uses the same trainer and plan. It redirects outputs into this copy and uses unique temporary files, retries Windows sharing errors and treats progress-display failures as nonfatal. It does not suppress failures to persist checkpoints. Progress reporting runs synchronously after status changes. The original standalone monitor is unnecessary. Status updates occur every 5,000 examples and the dashboard refreshes at epoch boundaries. An old errors.log in the copy belongs to the historical run. New errors go to resumed_errors.log.

Keep Windows awake for training. For a deliberate pause create runs/phase6_recovery/pause.flag. The worker exits after the current epoch. After an interruption, verify that the worker has exited, rename any pause flag, and run python -u src/p6_recover.py from FYP-II to resume. The original resume_phase6.ps1 targets the old folder and should not be used for this queue.
