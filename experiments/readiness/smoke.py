"""Offline CPU readiness smoke checks for lexical retrieval and PEFT LoRA.

This module intentionally runs without network access, GPU devices, pretrained
checkpoints, competition datasets, or credentials:
- ``--mode rag`` verifies lexical retrieval only (BM25 + L2-normalized TF-IDF
  exact cosine search in FAISS ``IndexFlatIP``) with temp-dir save/reload.
  It makes no dense or semantic embedding claims.
- ``--mode lora`` verifies PEFT LoRA on a tiny randomly initialized local
  ``LlamaForCausalLM`` from ``LlamaConfig`` on CPU only, confirming frozen base
  weights, one synthetic adapter-only update, safetensors serialization, and
  restored logits parity.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

OFFLINE_ENV_DEFAULTS: dict[str, str] = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "CUDA_VISIBLE_DEVICES": "",
}


def enforce_offline_cpu_env() -> dict[str, str]:
    """Force offline and CPU-only environment variables before ML imports."""
    for key, value in OFFLINE_ENV_DEFAULTS.items():
        os.environ[key] = value
    return {key: os.environ[key] for key in OFFLINE_ENV_DEFAULTS}


def assert_offline_cpu_env() -> dict[str, str]:
    """Fail loudly if required offline/CPU environment flags are not active."""
    active = {key: os.environ.get(key) for key in OFFLINE_ENV_DEFAULTS}
    mismatches = {
        key: (active[key], expected)
        for key, expected in OFFLINE_ENV_DEFAULTS.items()
        if active[key] != expected
    }
    if mismatches:
        raise RuntimeError(f"Offline/CPU environment flags not enforced: {mismatches}")
    return {key: str(val) for key, val in active.items()}


# Enforce immediately on import so downstream HF/torch imports start offline on CPU.
enforce_offline_cpu_env()

TOY_CORPUS: tuple[dict[str, str], ...] = (
    {
        "doc_id": "toy-01",
        "text": "sourdough starter fermentation uses wild yeast flour and warm water",
    },
    {
        "doc_id": "toy-02",
        "text": "bicycle derailleur shifts the chain across rear cassette sprockets",
    },
    {
        "doc_id": "toy-03",
        "text": "solar eclipse occurs when the moon casts an umbra shadow across earth",
    },
    {
        "doc_id": "toy-04",
        "text": "glassblowing shapes molten silica glass inside a high temperature furnace",
    },
    {
        "doc_id": "toy-05",
        "text": "coral reef polyps build calcium carbonate skeletons in shallow ocean water",
    },
    {
        "doc_id": "toy-06",
        "text": "barometer instrument measures atmospheric air pressure for weather forecasting",
    },
)

TOY_QUERY = "how does a bicycle derailleur shift chain across cassette sprockets"
EXPECTED_TOP_DOC_ID = "toy-02"


def _tokenize_lexical(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def run_rag_smoke() -> dict[str, Any]:
    """Run deterministic lexical BM25 + exact-cosine FAISS IndexFlatIP smoke."""
    assert_offline_cpu_env()

    import faiss
    import numpy as np
    from rank_bm25 import BM25Okapi
    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = [row["text"] for row in TOY_CORPUS]
    doc_ids = [row["doc_id"] for row in TOY_CORPUS]

    # 1. Real BM25 lexical retrieval via rank_bm25.
    tokenized_docs = [_tokenize_lexical(text) for text in texts]
    bm25 = BM25Okapi(tokenized_docs)
    bm25_scores = np.asarray(
        bm25.get_scores(_tokenize_lexical(TOY_QUERY)), dtype=np.float64
    )
    bm25_order = np.argsort(-bm25_scores, kind="stable")
    bm25_top_id = doc_ids[int(bm25_order[0])]
    bm25_top_score = float(bm25_scores[int(bm25_order[0])])
    bm25_second_score = float(bm25_scores[int(bm25_order[1])])

    if bm25_top_id != EXPECTED_TOP_DOC_ID:
        raise AssertionError(
            f"BM25 top match mismatch: expected {EXPECTED_TOP_DOC_ID}, got {bm25_top_id}"
        )
    if not (bm25_top_score > bm25_second_score and bm25_top_score > 0.0):
        raise AssertionError(
            f"BM25 top score did not separate cleanly: top={bm25_top_score}, second={bm25_second_score}"
        )

    # 2. Exact cosine FAISS IndexFlatIP on L2-normalized sklearn TF-IDF vectors.
    vectorizer = TfidfVectorizer(lowercase=True, norm="l2", dtype=np.float32)
    doc_matrix = np.ascontiguousarray(
        vectorizer.fit_transform(texts).toarray(), dtype=np.float32
    )
    query_matrix = np.ascontiguousarray(
        vectorizer.transform([TOY_QUERY]).toarray(), dtype=np.float32
    )

    faiss.normalize_L2(doc_matrix)
    faiss.normalize_L2(query_matrix)

    doc_norms = np.linalg.norm(doc_matrix, axis=1)
    query_norm = float(np.linalg.norm(query_matrix[0]))
    if not np.allclose(doc_norms, 1.0, atol=1e-6):
        raise AssertionError(f"TF-IDF document vectors are not unit-normalized: {doc_norms}")
    if not np.isclose(query_norm, 1.0, atol=1e-6):
        raise AssertionError(f"TF-IDF query vector is not unit-normalized: {query_norm}")

    dim = int(doc_matrix.shape[1])
    top_k = 3
    index = faiss.IndexFlatIP(dim)
    index.add(doc_matrix)
    if index.ntotal != len(TOY_CORPUS):
        raise AssertionError(
            f"FAISS index count mismatch: expected {len(TOY_CORPUS)}, got {index.ntotal}"
        )

    faiss_scores, faiss_indices = index.search(query_matrix, top_k)
    faiss_top_id = doc_ids[int(faiss_indices[0, 0])]
    faiss_top_score = float(faiss_scores[0, 0])
    faiss_second_score = float(faiss_scores[0, 1])

    if faiss_top_id != EXPECTED_TOP_DOC_ID:
        raise AssertionError(
            f"FAISS top match mismatch: expected {EXPECTED_TOP_DOC_ID}, got {faiss_top_id}"
        )
    if not (0.0 < faiss_top_score <= 1.0 + 1e-6 and faiss_top_score > faiss_second_score):
        raise AssertionError(
            f"FAISS cosine score check failed: top={faiss_top_score}, second={faiss_second_score}"
        )

    # Confirm IndexFlatIP matches exact numpy dot-product cosine similarity.
    exact_cosines = doc_matrix @ query_matrix[0]
    expected_top_scores = exact_cosines[faiss_indices[0]]
    if not np.allclose(faiss_scores[0], expected_top_scores, atol=1e-6):
        raise AssertionError(
            f"FAISS scores diverged from exact cosine: {faiss_scores[0]} vs {expected_top_scores}"
        )

    # 3. Save/reload equivalence in an isolated temporary directory.
    with tempfile.TemporaryDirectory(prefix="mmqa_rag_smoke_") as tmp_dir:
        index_path = Path(tmp_dir) / "toy_lexical_index.faiss"
        faiss.write_index(index, str(index_path))
        if not index_path.is_file():
            raise AssertionError(f"FAISS index file was not created: {index_path}")
        index_bytes = index_path.stat().st_size

        reloaded = faiss.read_index(str(index_path))
        if reloaded.ntotal != index.ntotal or reloaded.d != index.d:
            raise AssertionError(
                f"Reloaded FAISS metadata mismatch: ({reloaded.ntotal}, {reloaded.d}) "
                f"vs ({index.ntotal}, {index.d})"
            )

        reloaded_scores, reloaded_indices = reloaded.search(query_matrix, top_k)
        if not np.array_equal(faiss_indices, reloaded_indices):
            raise AssertionError(
                f"Reloaded FAISS indices mismatch: {reloaded_indices} vs {faiss_indices}"
            )
        max_reload_diff = float(np.max(np.abs(faiss_scores - reloaded_scores)))
        if not np.allclose(faiss_scores, reloaded_scores, atol=1e-7, rtol=0.0):
            raise AssertionError(
                f"Reloaded FAISS scores mismatch (max_diff={max_reload_diff})"
            )

    return {
        "status": "ok",
        "retrieval_scope": "lexical_only_bm25_and_tfidf_cosine",
        "semantic_or_dense_claims": False,
        "corpus_size": len(TOY_CORPUS),
        "tfidf_dim": dim,
        "expected_top_doc_id": EXPECTED_TOP_DOC_ID,
        "bm25_top_doc_id": bm25_top_id,
        "bm25_top_score": round(bm25_top_score, 6),
        "bm25_second_score": round(bm25_second_score, 6),
        "faiss_top_doc_id": faiss_top_id,
        "faiss_top_score": round(faiss_top_score, 6),
        "faiss_second_score": round(faiss_second_score, 6),
        "faiss_top_k_ids": [doc_ids[int(idx)] for idx in faiss_indices[0]],
        "faiss_index_bytes": index_bytes,
        "reload_exact_id_match": True,
        "reload_max_score_diff": max_reload_diff,
    }


def run_lora_smoke(seed: int = 17) -> dict[str, Any]:
    """Run CPU-only PEFT LoRA smoke on a tiny local config-initialized Llama."""
    assert_offline_cpu_env()

    import numpy as np
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from safetensors.torch import load_file as load_safetensors
    from transformers import LlamaConfig, LlamaForCausalLM

    device = torch.device("cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Tiny randomly initialized local model from config only (zero downloads).
    config = LlamaConfig(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        rms_norm_eps=1e-6,
        use_cache=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )

    base_model = LlamaForCausalLM(config).to(device=device, dtype=torch.float32)
    initial_base_state = {
        key: tensor.detach().cpu().clone()
        for key, tensor in base_model.state_dict().items()
    }

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        bias="none",
        target_modules=["q_proj", "v_proj"],
    )
    peft_model = get_peft_model(base_model, lora_config).to(device=device)

    base_params: dict[str, torch.nn.Parameter] = {}
    lora_params: dict[str, torch.nn.Parameter] = {}
    for name, param in peft_model.named_parameters():
        if param.device.type != "cpu":
            raise AssertionError(f"Expected CPU-only parameter, found {name} on {param.device}")
        if "lora_" in name:
            lora_params[name] = param
        else:
            base_params[name] = param

    if not base_params or not lora_params:
        raise AssertionError(
            f"Unexpected parameter split: base={len(base_params)}, lora={len(lora_params)}"
        )

    unfrozen_base = [name for name, p in base_params.items() if p.requires_grad]
    if unfrozen_base:
        raise AssertionError(f"Base weights are not frozen: {unfrozen_base[:5]}")

    frozen_lora = [name for name, p in lora_params.items() if not p.requires_grad]
    if frozen_lora:
        raise AssertionError(f"LoRA adapter weights are not trainable: {frozen_lora[:5]}")

    total_param_count = sum(p.numel() for p in peft_model.parameters())
    trainable_param_count = sum(p.numel() for p in lora_params.values())
    frozen_param_count = sum(p.numel() for p in base_params.values())
    if not (0 < trainable_param_count < total_param_count):
        raise AssertionError(
            f"Invalid trainable parameter count: {trainable_param_count}/{total_param_count}"
        )

    base_before = {name: p.detach().clone() for name, p in base_params.items()}
    lora_before = {name: p.detach().clone() for name, p in lora_params.items()}

    # Purely synthetic token batch (no competition examples).
    input_ids = torch.tensor(
        [
            [1, 7, 19, 42, 13, 88, 5, 2],
            [1, 31, 14, 9, 77, 63, 11, 2],
        ],
        dtype=torch.long,
        device=device,
    )
    attention_mask = torch.ones_like(input_ids, device=device)

    peft_model.eval()
    with torch.no_grad():
        logits_before_step = peft_model(
            input_ids=input_ids, attention_mask=attention_mask
        ).logits.detach().clone()

    # One synthetic backward/update step touching only LoRA adapter parameters.
    peft_model.train()
    optimizer = torch.optim.SGD(list(lora_params.values()), lr=0.1)
    optimizer.zero_grad(set_to_none=True)
    outputs = peft_model(
        input_ids=input_ids, attention_mask=attention_mask, labels=input_ids
    )
    loss = outputs.loss
    if loss is None or not torch.isfinite(loss).item():
        raise AssertionError(f"Synthetic training loss is not finite: {loss}")
    loss_value = float(loss.detach().item())

    loss.backward()

    base_with_grad = [name for name, p in base_params.items() if p.grad is not None]
    if base_with_grad:
        raise AssertionError(f"Frozen base parameters received gradients: {base_with_grad[:5]}")

    nonzero_grad_lora = [
        name
        for name, p in lora_params.items()
        if p.grad is not None and float(p.grad.detach().abs().max().item()) > 0.0
    ]
    if not nonzero_grad_lora:
        raise AssertionError("No LoRA adapter parameter received a non-zero gradient")

    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    changed_base = [
        name for name, p in base_params.items() if not torch.equal(base_before[name], p.detach())
    ]
    if changed_base:
        raise AssertionError(f"Frozen base weights changed after step: {changed_base[:5]}")

    lora_deltas = {
        name: float((p.detach() - lora_before[name]).abs().max().item())
        for name, p in lora_params.items()
    }
    changed_lora = [name for name, delta in lora_deltas.items() if delta > 0.0]
    max_lora_delta = max(lora_deltas.values())
    if not changed_lora or max_lora_delta <= 0.0:
        raise AssertionError("LoRA adapter weights did not update after optimizer step")

    peft_model.eval()
    with torch.no_grad():
        logits_after_step = peft_model(
            input_ids=input_ids, attention_mask=attention_mask
        ).logits.detach().clone()

    pre_vs_post_logits_diff = float(
        (logits_after_step - logits_before_step).abs().max().item()
    )
    if pre_vs_post_logits_diff <= 0.0:
        raise AssertionError("Updated LoRA adapter had zero effect on output logits")

    # Safetensors save, fresh local base reload, and strict logits parity check.
    with tempfile.TemporaryDirectory(prefix="mmqa_lora_smoke_") as tmp_dir:
        adapter_dir = Path(tmp_dir) / "tiny_lora_adapter"
        peft_model.save_pretrained(str(adapter_dir), safe_serialization=True)

        safetensors_path = adapter_dir / "adapter_model.safetensors"
        legacy_bin_path = adapter_dir / "adapter_model.bin"
        if not safetensors_path.is_file():
            raise AssertionError(f"Missing safetensors artifact: {safetensors_path}")
        if legacy_bin_path.exists():
            raise AssertionError(f"Unexpected non-safetensors artifact: {legacy_bin_path}")

        saved_adapter_tensors = load_safetensors(str(safetensors_path), device="cpu")
        if len(saved_adapter_tensors) != len(lora_params):
            raise AssertionError(
                f"Saved safetensors tensor count mismatch: "
                f"{len(saved_adapter_tensors)} vs {len(lora_params)}"
            )
        safetensors_bytes = safetensors_path.stat().st_size

        restored_base = LlamaForCausalLM(config).to(device=device, dtype=torch.float32)
        restored_base.load_state_dict(initial_base_state, strict=True)
        restored_model = PeftModel.from_pretrained(
            restored_base,
            str(adapter_dir),
            is_trainable=False,
        ).to(device=device)
        restored_model.eval()

        with torch.no_grad():
            restored_logits = restored_model(
                input_ids=input_ids, attention_mask=attention_mask
            ).logits.detach().clone()

        max_logits_diff = float((logits_after_step - restored_logits).abs().max().item())
        if not torch.allclose(logits_after_step, restored_logits, atol=1e-6, rtol=1e-5):
            raise AssertionError(
                f"Restored safetensors LoRA logits parity failed: max_diff={max_logits_diff}"
            )

    return {
        "status": "ok",
        "device": str(device),
        "pretrained_checkpoints_downloaded": False,
        "seed": seed,
        "total_params": total_param_count,
        "frozen_base_params": frozen_param_count,
        "trainable_lora_params": trainable_param_count,
        "lora_tensor_count": len(lora_params),
        "changed_lora_tensor_count": len(changed_lora),
        "synthetic_step_loss": round(loss_value, 6),
        "max_lora_weight_delta": round(max_lora_delta, 6),
        "pre_vs_post_logits_max_diff": round(pre_vs_post_logits_diff, 6),
        "safetensors_tensor_count": len(saved_adapter_tensors),
        "safetensors_bytes": safetensors_bytes,
        "restored_logits_max_diff": max_logits_diff,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Offline CPU readiness smoke checks for lexical BM25+FAISS retrieval "
            "and tiny config-initialized PEFT LoRA."
        )
    )
    parser.add_argument(
        "--mode",
        choices=("rag", "lora", "all"),
        default="all",
        help="Smoke check to execute: 'rag' (lexical only), 'lora' (tiny CPU PEFT), or 'all'.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=17,
        help="Deterministic seed for tiny local LoRA initialization.",
    )
    return parser


def run_smoke(mode: str, seed: int = 17) -> dict[str, Any]:
    env_flags = assert_offline_cpu_env()
    report: dict[str, Any] = {
        "mode": mode,
        "offline_env": env_flags,
        "checks": {},
    }
    if mode in ("rag", "all"):
        report["checks"]["rag"] = run_rag_smoke()
    if mode in ("lora", "all"):
        report["checks"]["lora"] = run_lora_smoke(seed=seed)
    return report


def main(argv: list[str] | None = None) -> int:
    enforce_offline_cpu_env()
    args = build_parser().parse_args(argv)
    report = run_smoke(mode=args.mode, seed=args.seed)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
