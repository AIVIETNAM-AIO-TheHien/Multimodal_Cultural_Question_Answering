# Offline research lab, 2026-12-25

Start at `codex/mmqa-api-cost-pilot` / `e1eb28e`. Astra owns external screening, probes and evidence. Neon owns new offline tools and synthetic tests in [readiness](../../../experiments/readiness/). Sol checks the pinned result independently.

Follow [decisions](../../DECISIONS.md), [roadmap](../../ROADMAP.md) and [source inventory](../../../experiments/readiness/DATA.md). Keep public candidates quarantined. Do not read prediction or annotation files, fit on evaluation data, use Devtest QA, touch frozen IDs or change the two-pass protocol. No API, GPU, training or model selection. Use only precomputed image fingerprints for Devtest overlap.

1. Verify local source digests and screen cross-source duplicates. Check a small sample before larger runs.
2. Exercise lexical retrieval on external alias queries and verify evidence identifiers. Keep the question and answer data out of the index.
3. Exercise multimodal formatting and archive verification. Check group leakage before any later split.
4. Exercise paired estimates on synthetic scores. Record CLI checks, limitations and research directions. Resume human calibration independently.

## Execution and closure

On 25 December the CLI at `8884e9b` passed 13 readiness tests via `.venv-research\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/readiness`. A three-row export preceded the full quarantined run. The [report](../../../experiments/readiness/REPORT.md) records input checks, external retrieval controls, 27 reproduced files, paired fixture and limitations. Sol verified label isolation and unequal group resampling, then flagged degenerate single-group intervals. See the follow-up validation below.

The offline preparation ends here. Future owners should check non-landmark retrieval, rights, remaining overlaps and model-specific preprocessing. The two human pilot rounds and frozen audit remain separate prerequisites for model selection. No scorer, API or GPU run.

Follow-up validation on 25 December: the CLI rejects fewer than two distinct image groups or fewer than two bootstrap draws. All 10 lab tests passed, including both regression cases. The 10-group control produced byte-identical output after the fix. These minimums are guardrails only. Keep 2,000 draws for the documented fixture. Local document links resolved.
