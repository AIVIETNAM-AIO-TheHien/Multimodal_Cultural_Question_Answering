# Annotation Phase 2: Sampling Freeze, Pilot Calibration, and Independent Audit

## Goal and scope

- **Observable outcome:** Calibrate annotation v0.2 on the two frozen 30-item Train pilots and compare both DeepInfra candidates against independent Human Audit labels (192 Train, 48 Dev). If a candidate qualifies, use one explicitly selected model for bulk annotation and error analysis on the 1,000-item labeled Dev split. See the [annotation runbook](../../../annotation/README.md#31-model-calibration-and-audit) for the candidate IDs and protocol.
- **Branch and starting revision:** `EDA` at `38ad997`. The sampling implementation is committed at `214e4fd`.
- **Owner:** MMQA annotation workflow contributor.
- **Files and datasets affected:**
  - Protocol and code: [annotation/README.md](../../../annotation/README.md), [annotation/sampling.py](../../../annotation/sampling.py), [annotation/store.py](../../../annotation/store.py), [annotation/app.py](../../../annotation/app.py), [annotation/validator.py](../../../annotation/validator.py), [annotation/runner.py](../../../annotation/runner.py), [annotation/api_cost_pilot.py](../../../annotation/api_cost_pilot.py), [annotation/reasoning_pilot.py](../../../annotation/reasoning_pilot.py), and [.github/workflows/annotation-ci.yml](../../../.github/workflows/annotation-ci.yml).
  - Local datasets (read-only): `data/mmcqa/rows/qa_mena_train_en.parquet`, `data/mmcqa/rows/qa_mena_dev_en.parquet`, `data/mmcqa/images/`.
  - Git-ignored runtime artifacts (under `results/annotation`): `sampling_v0.2/` (frozen manifests), `runtime/annotation.sqlite3` (SQLite store), `exports/` (paired JSONL/ZIP exports), and `api_cost_pilot/` (cost-pilot reports).
- **Exclusions:** Bulk annotation is limited to Dev. `devtest` is excluded from sampling, annotation and exposure collection for this protocol. The separate Train QA baseline retains its own protocol. Downloaded datasets, frozen manifests, SQLite state, and exports stay out of Git.
- **Approvals:** Taxonomy or schema changes require approval. Explicit reviewer protocol freeze is required after both pilots and before Human Audit. Obtain separate approval before the pending live qualification smoke or human-labeled calibration run (independent of past cost-only API runs) and before any live Qwen reasoning smoke.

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
| 4. Pilot Round 1 & Round 2 calibration | Complete all 30 items in `pilot_round_1` and 30 items in `pilot_round_2` (Pass A blind, then Pass B), logging calibration notes in the feedback panel. | 60/60 paired `(Pass A, Pass B)` records completed in SQLite, with exported `pass_a.jsonl` and `pass_b.jsonl` passing `python -m annotation.validator --pass a/b`. | Pending (1 Pilot Round 1 Pass A draft only, 0/60 completed pairs) |
| 5. Protocol freeze | Review pilot feedback, clarify the codebook, and record the explicit reviewer freeze of the taxonomy, prompts and schema. | Protocol freeze persisted in SQLite and `audit` batch unlocked in the workspace. | Pending |
| 6. Independent Human Audit (240 items) | Annotate all 240 frozen audit items under the two-pass protocol. Keep model suggestions hidden from the auditor. | 240 paired human records completed and validated via a single-snapshot export. | Pending |
| 7. Compare the model candidates | Run both models on the same frozen audit IDs and score each against the human labels. | Report schema-valid rate, domain accuracy, subcategory macro-F1, country-label precision and coverage with denominators, actual billed token cost and latency. Apply the existing roadmap gates. Recommend one qualifying model or stop and report the blocker. | Pending |
| 8. Bulk Dev and error analysis | Run the selected model by explicit ID for both passes on all 1,000 labeled Dev items. Store generated labels separately from human/audit labels and official references. | One model ID covers the full bulk run. The error analysis covers Dev only and excludes model self-judging. | Pending |

Offline preparation is complete. The existing offline runner
([annotation/runner.py](../../../annotation/runner.py)) already covers dry-run
listing, mocked two-pass input boundaries, schema validation, restart resume,
and the single-model bulk guard. Past DeepInfra runs in
[annotation/api_cost_pilot.py](../../../annotation/api_cost_pilot.py) measured
API cost and schema feasibility only and do not qualify models for annotation.
Independent of those cost-only runs, the approval-gated live qualification
smoke remains pending and will use a few already-human-labeled Train items
after human labels lock to check image input, JSON schema support, billed
tokens, and latency. For calibration, obtain separate approval to compare both
candidates on the same already-human-labeled Train IDs after human labels lock,
and use pilot disagreements before the protocol freeze.

## Execution notes

- **2026-12-02 (Task 1 freeze verified):** Generated and verified the default freeze at `results/annotation/sampling_v0.2` using `python -m annotation.sampling` and `python -m annotation.sampling --verify`. Verified counts: **192 Train / 48 Dev** audit, **30 + 30 Train** pilot rounds, **277 excluded**, eligible frame **9,754 Train + 969 Dev** at pinned dataset revision `41c0b5…`.
- **2026-12-02 (Documentation alignment):** Updated [annotation/README.md](../../../annotation/README.md) with the exact default paths (`results/annotation/sampling_v0.2`, `results/annotation/runtime/annotation.sqlite3`, `results/annotation/exports`), default CLI commands, Task 1 sample design/thresholds, locked manifest file list, probability scope caveats, and `tests/test_annotation_sampling.py` test command. No shell or git commands were run during this documentation-only update.
- **2026-12-02 (App verified):** The loopback server returned `ok`. A real-image AppTest session persisted one test annotation pair in a scratch database and returned to a blind Pass A view. Strict startup rejected a copy of the frozen manifest after a file checksum changed. The default annotation database was absent at handoff.
- **2026-12-06 (Design accepted):** Recorded the Train calibration, independent two-model audit and single-model Dev scope. This update covered project documentation only. Runner work, dry-run, mocked checks and live runs remain pending.
- **2026-12-07 (Offline runner verified at `6aa90bf`):** Implemented `annotation/runner.py` and verified all 20 runner tests, the offline fake CLI demo, and a local real-data dry-run listing the frozen 192 Train / 48 Dev audit IDs and 1,000 Dev IDs.
- **2026-12-20 (Status sync and CI guard update on `codex/mmqa-api-cost-pilot`):** App code at `3a3ec7e` covers the strict A+B API cost pilot with safe resume (`annotation/api_cost_pilot.py`), mock-only Qwen Pass A comparison (`annotation/reasoning_pilot.py`), and localized Vietnamese Streamlit workspace and guide (`annotation/app.py`). Commit `9ed2911` added `.github/workflows/annotation-ci.yml`. Read-only local aggregate checks under `results/annotation` verified that all four `sampling_v0.2` artifact checksums and sizes match freeze metadata, all SQLite batch IDs match, and `runtime/annotation.sqlite3` holds 1 Pilot Round 1 Pass A draft only (0 completed human pairs across both 30-item Train rounds, 0 protocol freezes, Human Audit not started). The `source_report_sha256` field stored in `api_cost_pilot/live-strict-ab-resume/run.json` matches the SHA-256 of the original `api_cost_pilot/live-strict-ab/run.json` file (lineage check, not equality of the two reports), with 39 cumulative attempts, Qwen 10/10 and MiMo 9/10 valid pairs (1 attempt cost unknown), and 5 samples from each Train pilot round with 0 in audit. Sample overlap alone does not establish annotator exposure, and pilot outputs stay hidden from human annotators until human labels lock. Local clean-snapshot offline checks on the tested archive at `ae7f435` (not hosted CI) passed schema checks, 158 annotation pytest tests (1 local-only skip for absent `live-strict-ab` artifact / Train Parquet), and the fake CLI dry/fresh/restart smoke check. Commit `ad38a0b` moved layout and feature guards before pytest in `annotation-ci.yml` (29 local synthetic and repo guard checks passed), requiring shared, reasoning, and runner checks on the current tree while explicitly allowing legacy `EDA` (`61e4eca`, lacking `api_cost_pilot.py`) to skip reasoning and legacy `main` (`c57a9f1`, lacking runner and dependent features) to skip runner and reasoning. Offline prep is complete, while the approval-gated live qualification smoke remains pending and independent of past cost-only runs.
- **Next unchecked step:** Resume Pilot Round 1 first (1 Pass A draft only, 0 completed pairs in `runtime/annotation.sqlite3` under `results/annotation`), keeping API cost pilot outputs hidden until human labels lock, and collect codebook feedback during manual annotation.

## Closure

*In progress.* Update this section and move the plan to [completed](../completed/) once all exit checks are verified or the work is explicitly closed, then update [STATUS](../../STATUS.md) with verified check results.
