"""Minimal offline pytest suite for the MMQA readiness smoke entry point."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

READINESS_DIR = Path(__file__).resolve().parent
SMOKE_SCRIPT = READINESS_DIR / "smoke.py"

if str(READINESS_DIR) not in sys.path:
    sys.path.insert(0, str(READINESS_DIR))

import smoke  # noqa: E402


def test_rag_lexical_smoke() -> None:
    result = smoke.run_rag_smoke()
    assert result["status"] == "ok"
    assert result["retrieval_scope"] == "lexical_only_bm25_and_tfidf_cosine"
    assert result["semantic_or_dense_claims"] is False
    assert result["bm25_top_doc_id"] == smoke.EXPECTED_TOP_DOC_ID
    assert result["faiss_top_doc_id"] == smoke.EXPECTED_TOP_DOC_ID
    assert result["reload_exact_id_match"] is True
    assert result["reload_max_score_diff"] <= 1e-7


def test_lora_cpu_smoke() -> None:
    result = smoke.run_lora_smoke(seed=17)
    assert result["status"] == "ok"
    assert result["device"] == "cpu"
    assert result["pretrained_checkpoints_downloaded"] is False
    assert result["trainable_lora_params"] > 0
    assert result["frozen_base_params"] > result["trainable_lora_params"]
    assert result["changed_lora_tensor_count"] > 0
    assert result["max_lora_weight_delta"] > 0.0
    assert result["pre_vs_post_logits_max_diff"] > 0.0
    assert result["safetensors_tensor_count"] == result["lora_tensor_count"]
    assert result["restored_logits_max_diff"] <= 1e-6


def test_cli_modes_and_fail_loudly() -> None:
    rag_proc = subprocess.run(
        [sys.executable, "-B", str(SMOKE_SCRIPT), "--mode", "rag"],
        capture_output=True,
        text=True,
        check=True,
    )
    rag_payload = json.loads(rag_proc.stdout)
    assert rag_payload["mode"] == "rag"
    assert list(rag_payload["checks"].keys()) == ["rag"]
    assert rag_payload["offline_env"]["HF_HUB_OFFLINE"] == "1"
    assert rag_payload["offline_env"]["TRANSFORMERS_OFFLINE"] == "1"

    bad_proc = subprocess.run(
        [sys.executable, "-B", str(SMOKE_SCRIPT), "--mode", "invalid"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode != 0


def test_offline_guard_fails_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    with pytest.raises(RuntimeError, match="Offline/CPU environment flags not enforced"):
        smoke.assert_offline_cpu_env()
