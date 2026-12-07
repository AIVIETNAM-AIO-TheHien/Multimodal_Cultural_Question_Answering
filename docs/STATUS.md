# Current status

Evidence reviewed 2026-12-02 on branch `EDA` with the Phase 2 annotation changes. Recheck the branch and evidence before resuming. **Implemented** means the mechanism exists. **Tested** names the check performed. **Completed** applies to the named run or deliverable. **Proposed** work still needs execution evidence.

| Work | State and evidence | Limit of the claim |
| --- | --- | --- |
| English/MENA data and EDA | **Completed local EDA run.** The [EDA record](../results/eda/README.md) documents 12,000 decoded paths and 11,999 distinct CLIP vectors, with Train-fit clustering. | Generated evidence is partly Git-ignored. Four clusters have weak separation. Exact UMAP coordinate reproducibility remains open. |
| Public zero-shot benchmark | **Completed recorded devtest runs.** [Leaderboard rows](../results/leaderboard.csv) and [predictions](../results/predictions/) cover seven configurations. This review checked each file against the local devtest Parquet: 1,000 matching IDs, English language and nonempty answers throughout. | Scores are repository-recorded public results. Some run, code and scorer provenance fields are blank. No independent leaderboard rescore or GPU timing verification in this review. |
| L4 extended zero-shot benchmark | **Tested locally.** [Notebook 04](../notebooks/04_zeroshot_L4_extended.ipynb) clones `EDA` and uses the shared automatic dataset setup with the [extended model profile](../configs/l4_extended.yaml). Local processor checks used one real Dev image. See the [active plan](plans/active/2026-12-04-l4-extended-zeroshot.md) and [regression tests](../tests/test_l4_extended.py). | Full-weight Colab L4 smoke and Devtest runs remain pending. |
| Exploratory research | **Completed report pilots.** The [report §§3.1, 8.1–9](../output/pdf/MMCultureQA_Task2_English_Research_Report.pdf) records the CLIP domain pilot, image/no-image and prompt comparisons on 12 previously reviewed Dev IDs, and a Train metric-sensitivity pilot. | The 12-item comparisons share examples used in development. The report's paired 200-item baseline and held-out confirmation are separate proposed experiments. |
| Annotation v0.2 | **Sampling freeze verified. App exercised on real data.** The [annotation runbook](../annotation/README.md) records the verified local 192 Train / 48 Dev audit and two 30-item Train pilot manifests. A scratch Streamlit session exercised image zoom, Pass A lock, reference reveal, claim editing, navigation, and paired JSONL export. | The taxonomy remains provisional. Both pilot rounds and Human Audit still need human annotation. Audit weights represent the 10,723 eligible QA rows after exposure exclusions. |
| Offline machine runner | **Tested 2026-12-07** on the `EDA` working tree at `6aa90bf`. All 20 [runner tests](../tests/test_annotation_runner.py) passed. The [offline CLI demo](../annotation/README.md#offline-machine-runner) saved four synthetic pairs using eight fake requests and skipped all four on restart. Local dry-run found the frozen 192 Train / 48 Dev audit IDs and all 1,000 Dev IDs for bulk. | The offline checks verify request boundaries, output validation, resume and SQLite isolation. Candidate performance remains unmeasured. |
| Local regression suite | **Tested with Phase 2.** `python -m pytest -q -ra` reported 107 passed and one skipped. The annotation schemas match the registry. See [tests](../tests/). | The run used Python 3.11 with separate local CPU annotation and EDA dependency directories. The Windows symlink fixture was skipped because the account cannot create symlinks. |

## Active work, blockers and next action

The next documented research task is v0.2 codebook calibration. Start Pilot Round 1 in the local workspace and use the [Phase 2 plan](plans/active/2026-12-02-annotation-phase-2.md) to record progress. Track Colab L4 smoke and Devtest execution in the [L4 extended plan](plans/active/2026-12-04-l4-extended-zeroshot.md).

1. Run the two Train calibration rounds under the [two-pass protocol](../annotation/README.md), then freeze the codebook and prompts in the tool.
2. Annotate the locked Human Audit and evaluate quality with the denominators and uncertainty in the [research design](ROADMAP.md).
3. Use paired Train validation evidence before promoting interventions.

Update after a verified milestone, new active plan, change of blocker or handoff. Cite the artifact, revision and check. Mark an unverified outcome explicitly.
