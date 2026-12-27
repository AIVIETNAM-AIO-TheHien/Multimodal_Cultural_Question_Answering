# MMQA Offline CPU Readiness Kit

See [dense retrieval](DENSE.md) for cosine search, metrics and rank fusion, and the [external encoder report](ENCODERS.md) for image controls and text retrieval experiments.

See [MENA data inventory and admission checks](DATA.md) for the separate local research cache.

Use the [offline lab CLI](LAB.md) for document retrieval, verified multimodal exports and paired confidence intervals. The [December probe report](REPORT.md) records the local inputs, results and limitations.

Local, offline CPU readiness smoke checks for lexical retrieval (`rank_bm25` + exact-cosine FAISS `IndexFlatIP`) and tiny randomly initialized PEFT LoRA (`transformers` + `peft` + `safetensors`), plus a short decision guide aligned with [ROADMAP](../../docs/ROADMAP.md) and [DECISIONS](../../docs/DECISIONS.md).

> **Scope boundary:** No research intervention is selected yet. This kit verifies local software mechanics only. It does **not** modify baseline dependencies (`requirements.txt`, `environment.yml`, `annotation/requirements.txt`), does **not** touch datasets, private results, credentials, or annotation state, and does **not** download models or run GPU/production jobs. No empirical results are claimed or reported here.

## 1. Rerunnable Windows `uv` Setup (CPU-only, Python 3.11)

Use the [Windows CPU lock](requirements-win-cpu.lock) in an isolated untracked environment. On the MMQA workstation, the local uv executable is at `E:\MMQA\.phase1-tools\bin\uv.exe`.

```powershell
# From repository root (Windows PowerShell)
uv venv .venv-research --python 3.11
uv pip install --python .venv-research\Scripts\python.exe -r experiments\readiness\requirements-win-cpu.lock
```

## 2. Offline CPU Smoke Commands

[smoke.py](smoke.py) enforces offline/CPU environment variables (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, `CUDA_VISIBLE_DEVICES=""`) at import time and fails loudly on any assertion or flag violation.

```powershell
# Optional explicit shell flags (also enforced inside smoke.py)
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:HF_DATASETS_OFFLINE = "1"
$env:CUDA_VISIBLE_DEVICES = ""

# 1) Lexical-only RAG smoke: BM25Okapi + L2-normalized TF-IDF exact cosine in FAISS IndexFlatIP
.venv-research\Scripts\python.exe -B experiments\readiness\smoke.py --mode rag

# 2) Tiny CPU-only PEFT LoRA smoke: local LlamaConfig init, frozen base, 1 synthetic adapter step, safetensors parity
.venv-research\Scripts\python.exe -B experiments\readiness\smoke.py --mode lora

# 3) Run both checks
.venv-research\Scripts\python.exe -B experiments\readiness\smoke.py --mode all

# 4) Minimal pytest suite
.venv-research\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments\readiness\test_readiness.py
```

### What each smoke verifies (and does not claim)

- **`--mode rag` (explicitly lexical only):** Runs `rank_bm25.BM25Okapi` and exact cosine search via `faiss.IndexFlatIP` over unit L2-normalized `sklearn` TF-IDF vectors on a 6-item deterministic synthetic toy corpus, asserting top-1 relevance, exact dot-product cosine agreement, and temp-directory `write_index`/`read_index` equivalence. It makes **no dense or semantic text-embedding claims**.
- **`--mode lora` (tiny synthetic CPU-only):** Instantiates a tiny `transformers.LlamaForCausalLM` purely from a local `LlamaConfig` on CPU (zero downloads, zero competition examples, no real training), wraps `q_proj`/`v_proj` with `peft.LoraConfig`, verifies all base weights remain frozen before and after one synthetic backward/SGD step while LoRA adapter weights update, saves `adapter_model.safetensors` to a temp directory, reloads into a fresh local base model via `PeftModel.from_pretrained`, and asserts logits parity (`atol=1e-6`, `rtol=1e-5`).

---

## 3. Actionable Research Decision Guide

Align every modeling choice with [ROADMAP](../../docs/ROADMAP.md) Phases 1–5 and [DECISIONS](../../docs/DECISIONS.md). Advance one gate at a time; stop if evidence does not clear the gate.

### A. Paired Train 200 Plan (Only After Locked Grouping & Audit)
1. **Lock partitions first (Phase 1):** Confirm pinned ID roles, Train partition grouped by image, duplicate groups, and exposed Dev IDs before sampling or scoring any validation slice.
2. **Complete annotation governance (Phase 2):** Keep the [ongoing Human Audit](../../docs/STATUS.md#human-audit-progress) and optional Train pilots separate from intervention experiments. Preserve the reviewer freeze. Make **no annotation changes** without explicit protocol approval.
3. **Run paired baselines (Phase 3):** Evaluate candidate open-weights baselines (e.g., 4B, 27B, InternVL) on the **same locked 200 Train validation IDs** under matched image/token budgets. Save per-ID predictions, official BERTScore F1, latency, VRAM, and error logs, and compute paired differences with 95% confidence intervals.
4. **Isolate one intervention at a time (Phase 4):** Test prompting (`P1`) first. Only open OCR (`P2`), retrieval (`R1`), or LoRA (`T1`) when audited failure counts confirm enough target errors to justify the engineering and GPU budget.

### B. OCR Controls (`P2`)
- Gate `P2` on confirmed OCR/text-reading failures in error analysis.
- Compare `P2` against the matched `P1` baseline on the same 200 paired Train IDs with identical token/decoding caps.
- Break out OCR-needed vs. non-OCR items so noisy OCR strings do not degrade non-text images.

### C. Retrieval Controls (`R1`: `recall@3` vs. Oracle, No-Context, and Shuffled)
Before adopting RAG, separate **retrieval quality** from **reader utilization** using four paired conditions on the same locked slice:
1. **`no-context`:** Paired `P1` baseline without external passages.
2. **`oracle evidence`:** Upper-bound check with gold/relevant evidence to verify whether the reader actually improves when given the right facts.
3. **`retrieved evidence`:** Real retriever gated on evidence `recall@3` before full answer runs. For multimodal cultural QA, evaluate two-stage retrieval—visual candidate retrieval followed by question-aware reranking—rather than relying on lexical overlap alone ([EMNLP 2024 Findings](https://aclanthology.org/2024.findings-emnlp.83/)).
4. **`shuffled / mismatched evidence`:** Negative control supplying mismatched passages of matched length/format to rule out prompt-length or formatting artifacts.

### D. Answer Quality vs. Retrieval Gate
- Track retrieval (`recall@3`) and answer quality (official BERTScore F1) separately.
- Apply the [ROADMAP](../../docs/ROADMAP.md) retention rule to end-to-end answers: retain an intervention only when **ΔF1 ≥ 0.003**, the **paired 95% CI is strictly above zero**, and **severe cultural errors do not increase on audit**.
- Reject any retriever that improves `recall@3` without clearing the paired answer F1 gate, or any gain that also appears under `shuffled` evidence.

### E. LoRA Adaptation Gates (`T1`)
Open `T1` only after `P1`/`P2`/`R1` leave confirmed, learnable residual errors:
- **Data gate:** Sufficient audited, image-grouped Train supervision with zero split overlap.
- **Compliance & mechanics gate:** Open-weights base model complying with competition rules ([SemEval 2027 Task 2 Participate](https://mmcultureqa-semeval27.github.io/participate/)), PEFT adapter config and safetensors parity verified ([HF PEFT LoRA](https://huggingface.co/docs/peft/en/package_reference/lora)).
- **Evidence gate:** Same paired retention bar (`ΔF1 ≥ 0.003`, 95% CI > 0, no increase in severe cultural errors) within a feasible GPU VRAM and inference runtime budget.
- **Scope note:** Culturally grounded tuning at scale ([arXiv:2508.07414](https://arxiv.org/abs/2508.07414)) motivates investigating cultural adaptation in principle, but it is **not** proof that LoRA will help on MMCultureQA Task 2.

### F. Held-Out Confirmation, Contamination, No Devtest, No Annotation Changes
- **Open weights & no leakage:** Follow [SemEval 2027 Task 2 Participate](https://mmcultureqa-semeval27.github.io/participate/) strictly; prevent reference-answer and evaluation-data leakage.
- **Knowledge-base screening:** Check image, QA, and source-document overlap against Dev/Devtest before admitting any external corpus content into a retriever.
- **No Devtest leakage:** Keep `devtest` strictly outside annotation, retrieval tuning, prompt tuning, and model selection.
- **Held-out confirmation:** Confirm locked candidates by image group on Dev; if Dev examples are ever used for tuning, reserve a separate untouched held-out confirmation subset and prohibit model self-judging ([DECISIONS](../../docs/DECISIONS.md)).
- **No annotation changes:** Keep v0.2 manifests, blind Pass A / Pass B workflow, and frozen audit boundaries intact.

## 4. References

- SemEval 2027 Task 2 participation rules (open weights and no leakage): <https://mmcultureqa-semeval27.github.io/participate/>
- Visual candidate retrieval followed by question-aware reranking: <https://aclanthology.org/2024.findings-emnlp.83/>
- Culturally grounded tuning at scale (contextual motivation only, not MMQA proof): <https://arxiv.org/abs/2508.07414>
- Hugging Face PEFT LoRA API reference: <https://huggingface.co/docs/peft/en/package_reference/lora>
