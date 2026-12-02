# Annotation Phase 2: Sampling Freeze, Pilot Calibration, and Independent Audit

## Goal and scope

- **Observable outcome:** Execute MMCultureQA English MENA annotation v0.2 in three gated stages using the local two-pass Streamlit workspace: (1) frozen stratified sampling manifest (`results/annotation/sampling_v0.2`), (2) two 30-item Train codebook calibration rounds (`pilot_round_1`, `pilot_round_2`) followed by an explicit protocol freeze, and (3) an independent 240-item stratified Human Audit (`audit`: 192 Train, 48 Dev) with schema-validated paired Pass A / Pass B exports.
- **Branch and starting revision:** `EDA` at `38ad997`. The sampling implementation is committed at `214e4fd`.
- **Owner:** MMQA annotation workflow contributor.
- **Files and datasets affected:**
  - Protocol and code: [annotation/README.md](../../../annotation/README.md), [annotation/sampling.py](../../../annotation/sampling.py), [annotation/store.py](../../../annotation/store.py), [annotation/app.py](../../../annotation/app.py), [annotation/validator.py](../../../annotation/validator.py).
  - Local datasets (read-only): `data/mmcqa/rows/qa_mena_train_en.parquet`, `data/mmcqa/rows/qa_mena_dev_en.parquet`, `data/mmcqa/images/`.
  - Git-ignored runtime artifacts: `results/annotation/sampling_v0.2/` (frozen manifests), `results/annotation/runtime/annotation.sqlite3` (SQLite store), `results/annotation/exports/` (paired JSONL/ZIP exports).
- **Exclusions:** `devtest` is strictly excluded from sampling, annotation, and exposure collection. Downloaded datasets, frozen manifests, SQLite state, and exports stay out of Git.
- **Approvals:** Explicit reviewer protocol freeze is required after Pilot Round 1 and Pilot Round 2 before unlocking the Independent Audit batch.

## Inputs and constraints

- **Controlling protocol and decisions:** [Annotation protocol v0.2](../../../annotation/README.md), [ROADMAP](../../ROADMAP.md), [DECISIONS](../../DECISIONS.md), and §§4–7 of the [research report](../../../output/pdf/MMCultureQA_Task2_English_Research_Report.pdf).
- **Dataset and freeze provenance:**
  - Pinned dataset revision: `41c0b5…` (Train and Dev labeled splits only; Devtest excluded).
  - Frozen manifest directory: `results/annotation/sampling_v0.2/` containing `audit.jsonl`, `pilot_round_1.jsonl`, `pilot_round_2.jsonl`, `exclusion_provenance.json`, and `freeze_metadata.json`.
  - Eligible frame after exclusions: **9,754 Train + 969 Dev** (**277 excluded** across prior-exposed items and exact-SHA-256 / `pHash <= 6` near-duplicate connected components).
  - Inclusion probabilities estimate only the eligible unexposed Train/Dev frame; Pilot Round 1 and Pilot Round 2 probabilities are conditional on the remaining Train pool after excluding exposed and audit groups.
- **Blindness and separation constraints:** Pass A reads only `("id", "image", "question")` via `prepare_input("a", row)` and locks immutably in SQLite before Pass B can read the reference answer. Exported Pass A and Pass B records remain separate JSONLs joined by `sample_id`.

## Steps and exit checks

| Step | Action | Acceptance / exit check | Status |
| --- | --- | --- | --- |
| 1. Task 1 sampling freeze | Generate and verify frozen manifests at `results/annotation/sampling_v0.2` (192 Train / 48 Dev audit; 30 + 30 Train pilot; 277 excluded; Devtest excluded). | `python -m annotation.sampling` and `python -m annotation.sampling --verify` exit 0 and confirm all 5 locked files (`audit.jsonl`, `pilot_round_1.jsonl`, `pilot_round_2.jsonl`, `exclusion_provenance.json`, `freeze_metadata.json`). | **Done** |
| 2. Offline validation and regression tests | Verify schemas and run the full suite, including sampler, store and AppTest checks. | Both schemas match the taxonomy. `python -m pytest -q -ra` reports 107 passed. The existing Windows symlink fixture is skipped. | **Done** |
| 3. Real-data app smoke check | Launch Streamlit on loopback and exercise Pilot Round 1 against the frozen manifests with a scratch SQLite database. | Server health responds. AppTest uses a real image, checks zoom, refuses invalid Pass A, reveals the reference after lock, completes Pass B, checks matching export IDs, and clears the reference on navigation to a fresh Pass A. | **Done** |
| 4. Pilot Round 1 & Round 2 calibration | Complete all 30 items in `pilot_round_1` and 30 items in `pilot_round_2` (Pass A blind, then Pass B), logging calibration notes in the feedback panel. | 60/60 paired `(Pass A, Pass B)` records completed in SQLite; exported `pass_a.jsonl` and `pass_b.jsonl` pass `python -m annotation.validator --pass a/b`. | Pending |
| 5. Protocol freeze | Review pilot feedback, finalize any codebook/schema refinements (if needed, regenerate schemas and re-verify tests), and record the explicit reviewer protocol freeze in SQLite. | Protocol freeze persisted; `audit` batch unlocked in the workspace. | Pending |
| 6. Independent Human Audit (240 items) | Annotate all 240 items in `audit` (192 Train, 48 Dev) under the frozen protocol (blind Pass A, then Pass B). | 240/240 paired `(Pass A, Pass B)` records completed; single-snapshot paired export in `results/annotation/exports/` passes `python -m annotation.validator --pass a/b`. | Pending |

## Execution notes

- **2026-12-02 (Task 1 freeze verified):** Generated and verified the default freeze at `results/annotation/sampling_v0.2` using `python -m annotation.sampling` and `python -m annotation.sampling --verify`. Verified counts: **192 Train / 48 Dev** audit, **30 + 30 Train** pilot rounds, **277 excluded**, eligible frame **9,754 Train + 969 Dev** at pinned dataset revision `41c0b5…`.
- **2026-12-02 (Documentation alignment):** Updated [annotation/README.md](../../../annotation/README.md) with the exact default paths (`results/annotation/sampling_v0.2`, `results/annotation/runtime/annotation.sqlite3`, `results/annotation/exports`), default CLI commands, Task 1 sample design/thresholds, locked manifest file list, probability scope caveats, and `tests/test_annotation_sampling.py` test command. No shell or git commands were run during this documentation-only update.
- **2026-12-02 (App verified):** The loopback server returned `ok`. A real-image AppTest session persisted one test annotation pair in a scratch database and returned to a blind Pass A view. Strict startup rejected a copy of the frozen manifest after a file checksum changed. The default annotation database was absent at handoff.
- **Next unchecked step:** Start Pilot Round 1 and collect codebook feedback during manual annotation.

## Closure

*In progress.* Update this section and move the plan to [completed](../completed/) once all exit checks are verified or the work is explicitly closed, then update [STATUS](../../STATUS.md) with verified check results.
