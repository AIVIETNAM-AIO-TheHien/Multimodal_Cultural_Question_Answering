# Annotation Phase 2 — Frozen sampling and independent Human Audit

## Goal and scope

- **Observable outcome:** Complete 240 paired human labels under the v0.2 reviewer freeze and compare both DeepInfra candidates against independent Human Audit labels (192 Train, 48 Dev). If a candidate qualifies, use one explicitly selected model for bulk annotation and error analysis on the 1,000-item labeled Dev split. See the [annotation runbook](../../../annotation/README.md#31-model-calibration-and-audit) for the candidate IDs and protocol.
- **Branch and starting revision:** `EDA` at `38ad997`. The sampling implementation is committed at `214e4fd`.
- **Owner:** MMQA annotation workflow contributor.
- **Files and datasets affected:**
  - Protocol and code: [annotation/README.md](../../../annotation/README.md), [annotation/sampling.py](../../../annotation/sampling.py), [annotation/store.py](../../../annotation/store.py), [annotation/app.py](../../../annotation/app.py), [annotation/guide.py](../../../annotation/guide.py), [annotation/validator.py](../../../annotation/validator.py), [annotation/runner.py](../../../annotation/runner.py), [annotation/api_cost_pilot.py](../../../annotation/api_cost_pilot.py), [annotation/reasoning_pilot.py](../../../annotation/reasoning_pilot.py), and [.github/workflows/annotation-ci.yml](../../../.github/workflows/annotation-ci.yml).
  - Local datasets (read-only): `data/mmcqa/rows/qa_mena_train_en.parquet`, `data/mmcqa/rows/qa_mena_dev_en.parquet`, `data/mmcqa/images/`.
  - Git-ignored runtime artifacts (under `results/annotation`): `sampling_v0.2/` (frozen manifests), `runtime/annotation.sqlite3` (SQLite store), `exports/` (paired JSONL/ZIP exports), and `api_cost_pilot/` (cost-pilot reports).
- **Exclusions:** Bulk annotation is limited to Dev. `devtest` is excluded from sampling, annotation and exposure collection for this protocol. The separate Train QA baseline retains its own protocol. Downloaded datasets, frozen manifests, SQLite state, and exports stay out of Git.
- **Approvals:** Taxonomy or schema changes require approval. The reviewer must freeze the protocol before Human Audit. Both Train pilots are optional. Obtain separate approval before the pending live qualification smoke or human-labeled calibration run (independent of past cost-only API runs) and before any live Qwen reasoning smoke.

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
| 4. Optional Train calibration | Keep two disjoint 30-item pilot sets for development. Record how many pairs were complete before freeze. | Report actual counts. Separate any later work from pre-freeze calibration. | **Skipped before freeze** (0/60 completed pairs) |
| 5. Protocol freeze | Record the explicit reviewer confirmation for the current protocol and manifest. | SQLite persists the freeze and actual pilot counts. The audit queue opens. | **Done** on 2026-12-27 ICT |
| 6. Independent Human Audit | Hiển covers positions 1–120 and Phát covers 121–240. Lock blind A before B. Keep model suggestions hidden. | Validate both exported JSONLs from one audit snapshot and match the 240 unique IDs to the manifest. | **In progress** · [local counts](../../STATUS.md#human-audit-progress) |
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
tokens, and latency. Any later Train calibration comparison also needs
separate approval and the same locked human-labeled Train IDs for both
candidates. Changes to the frozen protocol require a fresh independent
audit before claiming qualification.

## Execution notes

- **2026-12-02 (Task 1 freeze verified):** Generated and verified the default freeze at `results/annotation/sampling_v0.2` using `python -m annotation.sampling` and `python -m annotation.sampling --verify`. Verified counts: **192 Train / 48 Dev** audit, **30 + 30 Train** pilot rounds, **277 excluded**, eligible frame **9,754 Train + 969 Dev** at pinned dataset revision `41c0b5…`.
- **2026-12-02 (Documentation alignment):** Updated [annotation/README.md](../../../annotation/README.md) with the exact default paths (`results/annotation/sampling_v0.2`, `results/annotation/runtime/annotation.sqlite3`, `results/annotation/exports`), default CLI commands, Task 1 sample design/thresholds, locked manifest file list, probability scope caveats, and `tests/test_annotation_sampling.py` test command. No shell or git commands were run during this documentation-only update.
- **2026-12-02 (App verified):** The loopback server returned `ok`. A real-image AppTest session persisted one test annotation pair in a scratch database and returned to a blind Pass A view. Strict startup rejected a copy of the frozen manifest after a file checksum changed. The default annotation database was absent at handoff.
- **2026-12-06 (Design accepted):** Recorded the Train calibration, independent two-model audit and single-model Dev scope. This update covered project documentation only. Runner work, dry-run, mocked checks and live runs remain pending.
- **2026-12-07 (Offline runner verified at `6aa90bf`):** Implemented `annotation/runner.py` and verified all 20 runner tests, the offline fake CLI demo, and a local real-data dry-run listing the frozen 192 Train / 48 Dev audit IDs and 1,000 Dev IDs.
- **2026-12-20 (Status sync and CI guard update on `codex/mmqa-api-cost-pilot`):** App code at `3a3ec7e` covers the strict A+B API cost pilot with safe resume (`annotation/api_cost_pilot.py`), mock-only Qwen Pass A comparison (`annotation/reasoning_pilot.py`), and localized Vietnamese Streamlit workspace and guide (`annotation/app.py`). Commit `9ed2911` added `.github/workflows/annotation-ci.yml`. Read-only local aggregate checks under `results/annotation` verified that all four `sampling_v0.2` artifact checksums and sizes match freeze metadata, all SQLite batch IDs match, and `runtime/annotation.sqlite3` holds 1 Pilot Round 1 Pass A draft only (0 completed human pairs across both 30-item Train rounds, 0 protocol freezes, Human Audit not started). The `source_report_sha256` field stored in `api_cost_pilot/live-strict-ab-resume/run.json` matches the SHA-256 of the original `api_cost_pilot/live-strict-ab/run.json` file (lineage check, not equality of the two reports), with 39 cumulative attempts, Qwen 10/10 and MiMo 9/10 valid pairs (1 attempt cost unknown), and 5 samples from each Train pilot round with 0 in audit. Sample overlap alone does not establish annotator exposure, and pilot outputs stay hidden from human annotators until human labels lock. Local clean-snapshot offline checks on the tested archive at `ae7f435` (not hosted CI) passed schema checks, 158 annotation pytest tests (1 local-only skip for absent `live-strict-ab` artifact / Train Parquet), and the fake CLI dry/fresh/restart smoke check. Commit `ad38a0b` moved layout and feature guards before pytest in `annotation-ci.yml` (29 local synthetic and repo guard checks passed), requiring shared, reasoning, and runner checks on the current tree while explicitly allowing legacy `EDA` (`61e4eca`, lacking `api_cost_pilot.py`) to skip reasoning and legacy `main` (`c57a9f1`, lacking runner and dependent features) to skip runner and reasoning. Offline prep is complete, while the approval-gated live qualification smoke remains pending and independent of past cost-only runs.
- **2026-12-26** · `9e3661a` added Vietnamese label definitions and examples in the guide and forms, plus translations for the 60 pilot questions.
- **2026-12-27** · `d629f9a` made Train pilots optional, retained the reviewer freeze, and added audit translations, country lookup and deferred verification. `577f5dd` split the audit into two queues without changing the manifest. See the [manual workflow](../../../annotation/README.md#3-pilot-and-audit-workflow).
- **2026-12-27 verification** · Checked the four sampling artifact hashes and sizes, SQLite queue order, freeze counts, Pass A/B status and translation coverage at `577f5dd`. See the [snapshot](../../STATUS.md#human-audit-progress). The reviewer freeze preceded any completed pilot pairs. Keep this limitation visible in the research report.
- **Offline checks at `577f5dd`** · `python -B -m pytest -q -ra -p no:cacheprovider tests/test_annotation_app.py -k "audit or country or translation or lookup or guide or freeze"` passed 9 tests with 59 deselected. This was a focused local run.
- **Next unchecked step** · Resume Human Audit in the existing database. Resolve pending country checks, complete both passes and validate the audit-only export against the frozen IDs. Model qualification and bulk Dev remain pending.

## Closure

*In progress.* Update this section and move the plan to [completed](../completed/) once all exit checks are verified or the work is explicitly closed, then update [STATUS](../../STATUS.md) with verified check results.
