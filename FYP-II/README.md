# NeuroQual-AI v2.0.0 | FYP-II

Phases 1–7 cover patient grouping, MRI artifact simulation, quality labels, dataset generation, baseline studies and neural model evaluation. Results measure agreement with synthetic labels on development data. Clinical performance remains unverified.

- [Simulation and labeling](docs/phase3_quality_v2.md)
- [Dataset generation](docs/phase4.md)
- [Experimental design](docs/phase5_design.md) and [pilot results](docs/phase5_results.md)
- [Phase 6 training](docs/phase6.md) and [recovery](docs/phase6_recovery.md)
- [Phase 7 protocol](docs/phase7_protocol.md) and [results](docs/phase7_results.md)

The release contains source, configuration, tests and aggregate documentation. References to runs, reports, manifests and caches point to local artifacts excluded from Git. Full reproduction requires separately authorized source data and the original directory layout. Later training also uses config/phase5_requirements.txt and locally supplied MobileNetV2 weights.

Run the synthetic simulator and quality tests from this folder with Python and the required dependencies.

    python -m unittest discover -s tests -p "test_simulator.py"
    python -m unittest discover -s tests -p "test_quality_v2.py"


This workspace references the original sibling directories through relative paths. It writes only beneath FYP-II. Keep those sibling folders in place. Do not run old notebooks to generate FYP-II splits.

## Start here

- [Audit findings](docs/audit.md) and [research protocol](docs/protocol.md)
- [Allocation settings](config/protocol.json) and historical sampling replay (local file reports/pilot_replay.json)
- Volume allocation (local file manifests/volumes.csv) for the next regeneration stage
- Legacy slice index (local file manifests/slices.csv) for loader testing only
- Historical to new split mapping (local file reports/transitions.csv) and verified binary counts (local file reports/binary_counts.csv)

## Reproduce

From this directory, use Python 3.14 and NumPy from requirements.txt. No model downloads, credentials or GPU are needed. Python runs locally.

    python audit.py

The full scan streams large raw archives and reads every NPY file. If the source data has not changed and a full scan already completed, reuse the caches with the following command.

    python audit.py --cached

Independently check the manifests and refresh the verification stamp with the following command.

    python tests/verify.py

Test the legacy binary loader in Python.

    from src.dataset import select, load_image
    rows = select("train", binary=True)
    image = load_image(rows[0])

Use train for fitting, validation for model selection, calibration for decision thresholds, test for internal scoring, external_oasis for separate transfer evaluation. Never concatenate these partitions. Reserve and quarantine cannot be selected. The slice index preserves duplicate rows for provenance. Always use select to omit duplicate variants, and set binary=True to omit borderline severity 1 rows. Use the volume allocation to propagate grouping to new images. Importing the manifest alone into an old notebook will not repair its assumptions.

## Directory guide

| Directory | Purpose |
|---|---|
| config | Seed, allocation fractions and duplicate screening thresholds |
| src | Historical inventory and replay, archive inspection, image checks, split generation and loader |
| tests | Independent grouped partition checks |
| manifests | Derived volume and legacy image records |
| reports | Local audit evidence, historical code comparison, excluded rows and source references |
| cache | Regenerable checksums, archive members and thumbnails |
| docs | Decisions, caveats and experimental protocol |
| runs | Future output directory for model artifacts |

Keep input datasets, individual records and trained weights outside version control.

## Phase 3

[Simulator, proxy labels, development results and blinded review](docs/phase3.md)
