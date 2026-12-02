# Engineering and research decisions

Accepted entries describe practice adopted in this checkout. A proposal becomes accepted when a decision is recorded with its supporting evidence. Record the date and reason when superseding a decision, and link the replacement.

| Status | Decision and rationale | Authority |
| --- | --- | --- |
| Accepted | Keep zero-shot stages comparable using pinned revisions, common nested dev samples and consistent decoding. Record dataset, track/split, code and model revisions, GPU/precision, prompt, generation limits, seed, intended/actual counts and predictions. Changed settings identify a separate comparison. | [Benchmark protocol](../README.md) · [Orchestrator](../src/benchmark.py) |
| Accepted | Score labelled splits with the official BERTScore F1 configuration. Preserve evaluation labels for measurement. Record metric, scorer revision, scored count and source log or leaderboard evidence before adding a score. Identify mock, smoke, full-split and public leaderboard results explicitly. | [Evaluation](../src/evaluation.py) · [Recorded public results](../results/zeroshot_results.csv) |
| Accepted | Verify the intended track, phase and split. Export one JSON object per ID in an array with id, answer and lang (en). Run the official checker with `--ids` on the actual submission file, including ZIP when applicable. Record checker revision, matched IDs, empty answers and artifact path to catch packaging or coverage errors. | [Submission check example](../README.md) · [Artifact publication](../src/artifacts.py) |
| Accepted | Fit visual transforms on Train. Keep pHash matches as review candidates and cultural or country claims evidence-specific. This preserves split independence and distinguishes resemblance from verified leakage. | [EDA methods](../results/eda/README.md) |
| Accepted for provisional v0.2 | Apply the two-pass Train/Dev protocol. Save blind A before exposing the reference for B. Retain both assessments separately, joined by trusted sample ID. Keep Devtest outside annotation. Schema validity establishes structural consistency. Human review assesses factual support. | [Protocol and codebook](../annotation/README.md) |
| Proposed | Refine v0.2 on development examples, freeze the protocol and audit independent examples before expanding automatic labels. The probability sample estimates quality. Deliberately difficult cases diagnose failure modes. | [Research report §7](../output/pdf/MMCultureQA_Task2_English_Research_Report.pdf) |
| Proposed | Choose prompt, OCR, retrieval or adaptation experiments using confirmed failure types. Retain improvements using paired evidence, cultural-error review and a feasible GPU budget. | [Research gates](ROADMAP.md) · [Report §§10–14](../output/pdf/MMCultureQA_Task2_English_Research_Report.pdf) |

Update when a protocol choice is adopted, revised or retired, or when a proposal gains a concrete rationale and decision criterion. Keep execution progress in [STATUS](STATUS.md).
