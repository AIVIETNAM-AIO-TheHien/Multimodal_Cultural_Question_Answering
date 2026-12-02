# Current status

Evidence reviewed 2026-12-02 on branch `EDA` at `bdfef02`. This is a checkout snapshot. Recheck the branch and evidence before resuming. **Implemented** means the mechanism exists. **Tested** names the check performed. **Completed** applies to the named run or deliverable. **Proposed** work still needs execution evidence.

| Work | State and evidence | Limit of the claim |
| --- | --- | --- |
| English/MENA data and EDA | **Completed local EDA run.** The [EDA record](../results/eda/README.md) documents 12,000 decoded paths and 11,999 distinct CLIP vectors, with Train-fit clustering. | Generated evidence is partly Git-ignored. Four clusters have weak separation. Exact UMAP coordinate reproducibility remains open. |
| Public zero-shot benchmark | **Completed recorded devtest runs.** [Leaderboard rows](../results/leaderboard.csv) and [predictions](../results/predictions/) cover seven configurations. This review checked each file against the local devtest Parquet: 1,000 matching IDs, English language and nonempty answers throughout. | Scores are repository-recorded public results. Some run, code and scorer provenance fields are blank. No independent leaderboard rescore or GPU timing verification in this review. |
| Exploratory research | **Completed report pilots.** The [report §§3.1, 8.1–9](../output/pdf/MMCultureQA_Task2_English_Research_Report.pdf) records the CLIP domain pilot, image/no-image and prompt comparisons on 12 previously reviewed Dev IDs, and a Train metric-sensitivity pilot. | The 12-item comparisons share examples used in development. The report's paired 200-item baseline and held-out confirmation are separate proposed experiments. |
| Annotation v0.2 | **Implemented and tested.** [Prompts, codebook, schemas and offline validator](../annotation/README.md) exist. The schema check matched both committed schemas to the taxonomy. | The historical v0.1 Dev worksheet and validator tests do not establish v0.2 label accuracy. The checkout provides no completion evidence for the two 30-item rounds, frozen audit or full annotation. |
| Local regression suite | **Tested at this revision.** `python -m pytest -q` suite scope: 85 passed, one Windows symlink fixture skipped. See [tests](../tests/). | The installed local Conda prefix alone lacked NumPy and joblib. The successful run used that Python plus the existing EDA dependency directories on PYTHONPATH. The skip requires symlink creation privileges. |

## Active work, blockers and next action

The next documented research task is v0.2 codebook calibration. No active research execution plan or in-progress annotation batch was verified in this checkout. Use [active plans](plans/active/) for work actually underway.

1. Reconcile exposed Train/Dev examples and near-duplicate groups before allocating independent items. Record ID roles and selection provenance under the [research design](ROADMAP.md).
2. Run the two Train calibration rounds under the [two-pass protocol](../annotation/README.md). Freeze the codebook and prompts before independent audit. The missing freeze and reviewed audit records block any claim of annotation readiness at scale.
3. Use paired Train validation evidence before promoting interventions. The public devtest scores and small Dev pilots answer different questions.

Update after a verified milestone, new active plan, change of blocker or handoff. Cite the artifact, revision and check. Mark an unverified outcome explicitly.
