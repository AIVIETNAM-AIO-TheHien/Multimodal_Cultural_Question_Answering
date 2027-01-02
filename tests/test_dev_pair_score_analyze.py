"""Offline synthetic tests for CPU per-ID scoring CLI, provenance, strict join, and human review sheet."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from annotation.store import (
    canonical_json as annotation_canonical_json,
    load_protocol_snapshot,
    sha256_bytes as annotation_sha256_bytes,
)
from src.dev_pair_analyze import (
    JoinValidationError,
    load_and_validate_neon_jsonl,
    main as analyze_main,
    neon_raw_record_sha256,
    run_paired_analysis,
)
from src.dev_pair_manifest import (
    EXPECTED_BERTSCORE_HUB_REVISION,
    EXPECTED_DEV_PAIR_CONFIG_SHA256,
    EXPECTED_NEON_MODEL,
    EXPECTED_NEON_PROTOCOL_FINGERPRINT,
    EXPECTED_PROMPT_SHA256,
    ManifestDriftError,
    canonical_json,
    compute_source_code_sha256,
    sha256_file,
    sha256_ids_lf,
    sha256_text,
)
from src.dev_pair_runner import run_dev_pair
from src.dev_pair_score import (
    ScorerProvenanceError,
    main as score_main,
    run_isolated_cpu_scorer,
    score_predictions_in_process,
    verify_clean_official_checkout,
    verify_score_provenance,
)
from src.dev_pair_worker import run_worker_request
from src.evaluation import OFFICIAL_REVISION


def _init_fake_official_repo(repo_dir: Path, *, exact_match_float32_noise: bool = False) -> str:
    """Create a minimal clean git repo implementing the exact organizer scorer interface."""
    (repo_dir / "scorer").mkdir(parents=True, exist_ok=True)
    (repo_dir / "format_checker").mkdir(parents=True, exist_ok=True)
    (repo_dir / "requirements.txt").write_text("bert-score==0.3.13\n", encoding="utf-8")
    (repo_dir / "format_checker" / "check_format.py").write_text("print('ok')\n", encoding="utf-8")

    exact_val = "1.0000001192092896" if exact_match_float32_noise else "1.0"
    (repo_dir / "scorer" / "backbone.py").write_text(
        f'''
from __future__ import annotations
import json
from pathlib import Path

HUB_MODEL = "jhu-clsp/mmBERT-base"
HUB_REVISION = "c5955035435e2bf121cde7f3c8863ef52ff35d82"
NUM_LAYERS = 17
BATCH_SIZE = 64
MAX_CHARS = 5000
CALL_LOG = {{"score_calls": [], "pin_revisions": []}}

def _clean(x) -> str:
    if x is None:
        return ""
    return str(x).strip()[:MAX_CHARS]

def read_submission(path: str):
    p = Path(path)
    text = p.read_text(encoding="utf-8-sig").lstrip()
    if text.startswith("["):
        rows = json.loads(text)
    else:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return rows, p.name

def parse_predictions(rows, gold_ids, form_lang, fname):
    preds = {{}}
    for row in rows:
        rid = str(row["id"]).strip()
        if rid in preds:
            raise ValueError(f"duplicate id {{rid}}")
        preds[rid] = _clean(row["answer"])
    missing = gold_ids - set(preds)
    extra = set(preds) - gold_ids
    if missing or extra:
        raise ValueError(f"id mismatch: missing={{len(missing)}}, extra={{len(extra)}}")
    return form_lang or "en", preds

class _StubScorer:
    def score(self, cands, refs, verbose=False, batch_size=64):
        assert verbose is False
        assert batch_size == BATCH_SIZE
        CALL_LOG["score_calls"].append((list(cands), list(refs), verbose, batch_size))
        p, r, f = [], [], []
        for cand, ref in zip(cands, refs):
            if cand.lower() == ref.lower():
                p.append({exact_val})
                r.append({exact_val})
                f.append({exact_val})
                continue
            c_toks = set(cand.lower().split())
            r_toks = set(ref.lower().split())
            overlap = len(c_toks & r_toks)
            pv = overlap / len(c_toks) if c_toks else 0.0
            rv = overlap / len(r_toks) if r_toks else 0.0
            fv = (2 * pv * rv / (pv + rv)) if (pv + rv) else 0.0
            p.append(round(pv, 6))
            r.append(round(rv, 6))
            f.append(round(fv, 6))
        return p, r, f

def get_scorer():
    return _StubScorer()
''',
        encoding="utf-8",
    )

    (repo_dir / "scorer" / "score.py").write_text(
        '''
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backbone

def pin_weights(revision):
    assert os.environ.get("MMCQA_MODEL_DIR") is None, "MMCQA_MODEL_DIR must not bypass pin_weights"
    assert revision == "c5955035435e2bf121cde7f3c8863ef52ff35d82"
    backbone.CALL_LOG["pin_revisions"].append(revision)
''',
        encoding="utf-8",
    )

    subprocess.run(["git", "init", str(repo_dir)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-m", "stub official"], check=True, capture_output=True)
    head = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()
    return head


def _make_dev_parquet(root: Path, items: list[dict]) -> tuple[Path, str, str]:
    (root / "images").mkdir(parents=True, exist_ok=True)
    for item in items:
        img_path = root / item["image"]
        if not img_path.exists():
            Image.new("RGB", (8, 8), color=(90, 100, 110)).save(img_path)
    table = pa.table(
        {
            "id": pa.array([r["id"] for r in items], type=pa.string()),
            "image": pa.array([r["image"] for r in items], type=pa.string()),
            "question": pa.array([r["question"] for r in items], type=pa.string()),
            "answer": pa.array([r["answer"] for r in items], type=pa.string()),
        }
    )
    parquet = root / "rows" / "qa_mena_dev_en.parquet"
    parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, parquet)
    return parquet, sha256_file(parquet), sha256_ids_lf([r["id"] for r in items])


def _make_neon_record(
    sample_id: str,
    *,
    domain: str,
    subcategory: str,
    skills: list[str],
    intent_primary: str = "identification",
    intent_secondary: str | None = None,
    compound: bool = False,
    evidence: list[str] | None = None,
    evidence_notes: str = "Synthetic evidence note.",
    country_source: str = "none",
    country_name: str | None = None,
    answer_type: str = "name",
    answerability: str = "answerable",
    reference_uncertainty: str = "none_observed",
    required_claims: list[dict] | None = None,
) -> dict:
    pass_a = {
        "sample_id": sample_id,
        "taxonomy_version": "0.2",
        "pass": "A",
        "domain": domain,
        "subcategory": subcategory,
        "intent_primary": intent_primary,
        "intent_secondary": intent_secondary,
        "compound": compound,
        "skills": skills,
        "evidence": evidence or ["direct_visual"],
        "evidence_notes": evidence_notes,
        "country": (
            {"name": None, "attributed_to": None, "source": "none", "basis": None}
            if country_source == "none"
            else {
                "name": country_name or "Egypt",
                "attributed_to": "subject",
                "source": country_source,
                "basis": "Explicit cue in synthetic fixture.",
            }
        ),
        "image_attributes": {"type": "photo", "subject_count": 1, "flags": []},
    }
    if required_claims is None:
        if reference_uncertainty == "missing_or_unusable":
            claims = []
        else:
            claims = [
                {
                    "claim": f"Synthetic claim for {sample_id}.",
                    "evidence": ["direct_visual"],
                    "support": "grounded",
                    "notes": "Synthetic claim note.",
                }
            ]
    else:
        claims = required_claims

    pass_b = {
        "sample_id": sample_id,
        "taxonomy_version": "0.2",
        "pass": "B",
        "answer_type": "unknown" if reference_uncertainty == "missing_or_unusable" else answer_type,
        "required_claims": claims,
        "extra_reference_details": [],
        "answerability": answerability,
        "reference_uncertainty": reference_uncertainty,
        "disagreement_notes": None,
    }
    return {
        "split": "dev",
        "sample_id": sample_id,
        "model": EXPECTED_NEON_MODEL,
        "protocol_fingerprint": EXPECTED_NEON_PROTOCOL_FINGERPRINT,
        "provenance": {"run_id": "synthetic-neon-run", "source": "offline-test"},
        "pass_a": pass_a,
        "pass_b": pass_b,
        "pass_a_sha256": neon_raw_record_sha256(pass_a),
        "pass_b_sha256": neon_raw_record_sha256(pass_b),
    }


def _rehash_score_json(data: dict) -> dict:
    per_id = data["per_id"]
    n = len(per_id)
    n_empty = sum(1 for r in per_id if r["is_empty"])
    data["summary"]["n_items"] = n
    data["summary"]["n_empty"] = n_empty
    data["summary"]["n_nonempty"] = n - n_empty
    data["summary"]["coverage"] = round((n - n_empty) / n, 6)
    data["summary"]["bert_score_f1"] = round(sum(r["bert_score_f1"] for r in per_id) / n, 6)
    data["summary"]["bert_score_p"] = round(sum(r["bert_score_p"] for r in per_id) / n, 6)
    data["summary"]["bert_score_r"] = round(sum(r["bert_score_r"] for r in per_id) / n, 6)
    data["provenance"]["per_id_scores_sha256"] = sha256_text(canonical_json(per_id))
    return data


def _run_synthetic_pair(tmp_path: Path, items: list[dict], answer_table: dict, *, smoke_count: int):
    data_root = tmp_path / "data"
    parquet, p_sha, ids_sha = _make_dev_parquet(data_root, items)

    class _FakeOOM(RuntimeError):
        pass

    backend = {
        "ensure_single_gpu": lambda: {"gpu_device_name": "NVIDIA L4", "gpu_total_gib": 22.5},
        "set_seed": lambda _s: None,
        "sync_device": lambda: None,
        "reset_peak": lambda: None,
        "peak_memory_gib": lambda: (8.0, 9.5),
        "empty_cache": lambda: None,
        "load_model": lambda spec: ({}, {}, {"compute_dtype": spec["dtype"]}),
        "load_image": lambda _p: Image.new("RGB", (8, 8)),
        "generate": lambda _m, _p, spec, _img, q, _inst, _tok: answer_table[(spec["id"], q)],
        "oom_error_type": _FakeOOM,
    }

    def fake_executor(req_path: Path, _py: Path) -> int:
        req = json.loads(req_path.read_text(encoding="utf-8"))
        ev = run_worker_request(req, runtime_backend=backend)
        return 0 if ev["status"] == "complete" else 1

    run_out = tmp_path / "run_out"
    pair_summary = run_dev_pair(
        data_root=data_root,
        output_dir=run_out,
        mode="smoke_then_full",
        require_opt_in=True,
        allow_live_run=True,
        require_nonempty_smoke=False,
        worker_executor=fake_executor,
        expected_parquet_sha256=p_sha,
        expected_ids_lf_sha256=ids_sha,
        expected_row_count=len(items),
        smoke_count_override=smoke_count,
    )
    assert pair_summary["status"] == "complete"
    return parquet, p_sha, ids_sha, run_out, pair_summary


def test_scorer_does_not_require_pyyaml():
    script = (
        "import sys; sys.modules['yaml'] = None; "
        "import src.dev_pair_score as s; "
        "from src.dev_pair_manifest import compute_expected_pair_and_model_manifests, compute_source_code_sha256; "
        "assert len(compute_source_code_sha256()) == 64; "
        "assert hasattr(s, 'score_predictions_in_process')"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_production_clis_have_no_synthetic_bypass_flags():
    with pytest.raises(SystemExit) as exc_s:
        score_main(["score", "--allow-synthetic-parquet"])
    assert exc_s.value.code == 2

    with pytest.raises(SystemExit) as exc_a:
        analyze_main(["--allow-synthetic-parquet"])
    assert exc_a.value.code == 2


def test_cpu_scorer_float32_epsilon_exact_match_locks_and_rehashed_f1_1_5(tmp_path, monkeypatch):
    """Verify exact-match float32 noise (1.000000119) is preserved untouched, while 1.5/-0.05 & lock drifts fail."""
    official_dir = tmp_path / "official"
    fake_head = _init_fake_official_repo(official_dir, exact_match_float32_noise=True)

    with pytest.raises(ScorerProvenanceError, match="revision mismatch"):
        verify_clean_official_checkout(official_dir, expected_revision=OFFICIAL_REVISION)

    (official_dir / "scorer" / "score.py").write_text("# dirty\n", encoding="utf-8")
    with pytest.raises(ScorerProvenanceError, match="dirty"):
        verify_clean_official_checkout(official_dir, expected_revision=fake_head)
    subprocess.run(["git", "-C", str(official_dir), "checkout", "--", "scorer/score.py"], check=True)

    with pytest.raises(ScorerProvenanceError, match="Separate scorer environment required"):
        run_isolated_cpu_scorer(
            scorer_python=Path(sys.executable),
            official_dir=official_dir,
            parquet_path=tmp_path / "dev.parquet",
            prediction_path=tmp_path / "pred.json",
            prediction_manifest_path=tmp_path / "pred.manifest.json",
            output_json=tmp_path / "scores.json",
        )

    items = [
        {"id": "dev_002", "image": "images/a.png", "question": "Q2?", "answer": "alpha beta"},
        {"id": "dev_001", "image": "images/b.png", "question": "Q1?", "answer": "gamma delta"},
        {"id": "dev_003", "image": "images/c.png", "question": "Q3?", "answer": "epsilon zeta"},
    ]
    answers = {
        ("Qwen/Qwen3-VL-4B-Instruct", "Q2?"): "alpha beta",  # exact match -> 1.0000001192092896
        ("Qwen/Qwen3-VL-4B-Instruct", "Q1?"): "   ",         # blank -> 0.0
        ("Qwen/Qwen3-VL-4B-Instruct", "Q3?"): "epsilon other",
        ("Qwen/Qwen3-VL-8B-Instruct", "Q2?"): "alpha beta",
        ("Qwen/Qwen3-VL-8B-Instruct", "Q1?"): "gamma delta",
        ("Qwen/Qwen3-VL-8B-Instruct", "Q3?"): "epsilon zeta",
    }
    parquet, p_sha, ids_sha, run_out, pair_summary = _run_synthetic_pair(tmp_path, items, answers, smoke_count=2)
    m_a = pair_summary["models"][0]["stages"]["full-dev"]
    pred_path = run_out / m_a["prediction_path"]
    man_path = run_out / m_a["prediction_manifest_path"]

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("MMCQA_MODEL_DIR", "/tmp/untrusted_bypass_dir")

    # Wrong source_code_sha256 (valid 64-hex, but not actual LF-normalized lock) rejected by scorer
    for bad_field, bad_val, match in (
        ("source_code_sha256", "a" * 64, "source_code_sha256 mismatch"),
        ("config_sha256", "b" * 64, "config_sha256 mismatch"),
        ("pair_manifest_sha256", "c" * 64, "pair_manifest_sha256 mismatch"),
        ("model_manifest_sha256", "d" * 64, "model_manifest_sha256 mismatch"),
        ("gpu_device_name", None, "requires an L4 GPU"),
        ("gpu_device_name", "Tesla T4", "requires an L4 GPU"),
    ):
        bad_man = tmp_path / f"bad_{bad_field}_{bad_val}.json"
        d = json.loads(man_path.read_text(encoding="utf-8"))
        d[bad_field] = bad_val
        bad_man.write_text(json.dumps(d), encoding="utf-8")
        with pytest.raises(ManifestDriftError, match=match):
            score_predictions_in_process(
                official_dir=official_dir,
                parquet_path=parquet,
                prediction_path=pred_path,
                prediction_manifest_path=bad_man,
                output_json=tmp_path / f"fail_{bad_field}.json",
                stage="full-dev",
                model_id="Qwen/Qwen3-VL-4B-Instruct",
                model_revision="ebb281ec70b05090aa6165b016eac8ec08e71b17",
                expected_official_revision=fake_head,
                expected_parquet_sha256=p_sha,
                expected_ids_lf_sha256=ids_sha,
                expected_row_count=3,
                smoke_count_override=2,
            )

    # Valid production scoring with exact-match float32 noise preserved untouched
    out_json = tmp_path / "scores" / "model_a.json"
    result = score_predictions_in_process(
        official_dir=official_dir,
        parquet_path=parquet,
        prediction_path=pred_path,
        prediction_manifest_path=man_path,
        output_json=out_json,
        stage="full-dev",
        model_id="Qwen/Qwen3-VL-4B-Instruct",
        model_revision="ebb281ec70b05090aa6165b016eac8ec08e71b17",
        expected_official_revision=fake_head,
        expected_parquet_sha256=p_sha,
        expected_ids_lf_sha256=ids_sha,
        expected_row_count=3,
        smoke_count_override=2,
    )
    assert os.environ.get("MMCQA_MODEL_DIR") is None
    by_id = {row["id"]: row for row in result["per_id"]}
    assert by_id["dev_001"]["is_empty"] is True and by_id["dev_001"]["bert_score_f1"] == 0.0
    # Preserves raw float32 exact-match noise without silently clamping it!
    assert by_id["dev_002"]["bert_score_f1"] == pytest.approx(1.0000001192092896, rel=0, abs=1e-12)
    assert by_id["dev_003"]["bert_score_f1"] == 0.5
    assert result["provenance"]["source_code_sha256"] == compute_source_code_sha256()
    assert result["provenance"]["config_sha256"] == EXPECTED_DEV_PAIR_CONFIG_SHA256
    assert result["provenance"]["gpu_device_name"] == "NVIDIA L4"

    verify_score_provenance(
        out_json,
        expected_official_revision=fake_head,
        expected_parquet_sha256=p_sha,
        expected_parquet_ids_lf_sha256=ids_sha,
        expected_prediction_path=pred_path,
        expected_model_id="Qwen/Qwen3-VL-4B-Instruct",
        expected_stage="full-dev",
    )

    # Rehashed impossible F1 = 1.5 and -0.05 MUST fail even with consistent hashes
    for bad_f1 in (1.5, -0.05):
        rehashed = json.loads(out_json.read_text(encoding="utf-8"))
        rehashed["per_id"][1]["bert_score_f1"] = bad_f1
        _rehash_score_json(rehashed)
        bad_p = tmp_path / f"rehashed_{bad_f1}.json"
        bad_p.write_text(json.dumps(rehashed), encoding="utf-8")
        with pytest.raises(ScorerProvenanceError, match="impossible bert_score_f1"):
            verify_score_provenance(bad_p, expected_official_revision=fake_head)


def test_end_to_end_worker_to_scorer_to_strict_analysis_and_all_regressions(tmp_path, monkeypatch):
    """End-to-end + regressions: recomputed pair/model digests, observed L4, smoke reject, wrong IDs, U+2028."""
    assert load_protocol_snapshot().protocol_fingerprint == EXPECTED_NEON_PROTOCOL_FINGERPRINT
    official_dir = tmp_path / "official"
    fake_head = _init_fake_official_repo(official_dir, exact_match_float32_noise=True)

    items = [
        {"id": "dev_001", "image": "images/1.png", "question": "Q1?", "answer": "alpha beta"},
        {"id": "dev_002", "image": "images/2.png", "question": "Q2?", "answer": "gamma delta"},
        {"id": "dev_003", "image": "images/3.png", "question": "Q3?", "answer": "epsilon zeta"},
        {"id": "dev_004", "image": "images/4.png", "question": "Q4?", "answer": "eta theta"},
    ]
    answer_table = {
        ("Qwen/Qwen3-VL-4B-Instruct", "Q1?"): "alpha beta",
        ("Qwen/Qwen3-VL-4B-Instruct", "Q2?"): "",
        ("Qwen/Qwen3-VL-4B-Instruct", "Q3?"): "epsilon wrong",
        ("Qwen/Qwen3-VL-4B-Instruct", "Q4?"): "wrong wrong",
        ("Qwen/Qwen3-VL-8B-Instruct", "Q1?"): "alpha wrong",
        ("Qwen/Qwen3-VL-8B-Instruct", "Q2?"): "gamma delta",
        ("Qwen/Qwen3-VL-8B-Instruct", "Q3?"): "epsilon zeta",
        ("Qwen/Qwen3-VL-8B-Instruct", "Q4?"): "nope nope",
    }
    parquet, p_sha, ids_sha, run_out, pair_summary = _run_synthetic_pair(tmp_path, items, answer_table, smoke_count=2)

    m_a = pair_summary["models"][0]["stages"]["full-dev"]
    m_b = pair_summary["models"][1]["stages"]["full-dev"]
    pred_a = run_out / m_a["prediction_path"]
    man_a = run_out / m_a["prediction_manifest_path"]
    pred_b = run_out / m_b["prediction_path"]
    man_b = run_out / m_b["prediction_manifest_path"]

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    scores_a = tmp_path / "scores_a.json"
    scores_b = tmp_path / "scores_b.json"

    score_predictions_in_process(
        official_dir=official_dir,
        parquet_path=parquet,
        prediction_path=pred_a,
        prediction_manifest_path=man_a,
        output_json=scores_a,
        stage="full-dev",
        model_id="Qwen/Qwen3-VL-4B-Instruct",
        model_revision="ebb281ec70b05090aa6165b016eac8ec08e71b17",
        expected_official_revision=fake_head,
        expected_parquet_sha256=p_sha,
        expected_ids_lf_sha256=ids_sha,
        expected_row_count=4,
        smoke_count_override=2,
    )
    score_predictions_in_process(
        official_dir=official_dir,
        parquet_path=parquet,
        prediction_path=pred_b,
        prediction_manifest_path=man_b,
        output_json=scores_b,
        stage="full-dev",
        model_id="Qwen/Qwen3-VL-8B-Instruct",
        model_revision="0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
        expected_official_revision=fake_head,
        expected_parquet_sha256=p_sha,
        expected_ids_lf_sha256=ids_sha,
        expected_row_count=4,
        smoke_count_override=2,
    )

    # Legacy 27B model_id in prediction manifest MUST be rejected by scorer!
    old_27b_man = tmp_path / "old_27b.manifest.json"
    d_27b = json.loads(man_b.read_text(encoding="utf-8"))
    d_27b["model_id"] = "Qwen/Qwen3.6-27B"
    d_27b["model_revision"] = "1cda14dd71a3f47115850eb790f416f165da1cb5"
    old_27b_man.write_text(json.dumps(d_27b), encoding="utf-8")
    with pytest.raises(ManifestDriftError, match="not a pinned dev_pair model"):
        score_predictions_in_process(
            official_dir=official_dir,
            parquet_path=parquet,
            prediction_path=pred_b,
            prediction_manifest_path=old_27b_man,
            output_json=tmp_path / "fail_27b.json",
            stage="full-dev",
            expected_official_revision=fake_head,
            expected_parquet_sha256=p_sha,
            expected_ids_lf_sha256=ids_sha,
            expected_row_count=4,
            smoke_count_override=2,
        )

    neon_records = [
        _make_neon_record(
            "dev_001",
            domain="food_beverage",
            subcategory="dish_beverage",
            skills=["visual_perception", "entity_recognition"],
            evidence_notes="Note with literal\u2028line sep and\u2029para sep.",
            answerability="answerable",
            required_claims=[
                {
                    "claim": "Dish claim with literal\u2028separator inside string.",
                    "evidence": ["direct_visual"],
                    "support": "grounded",
                    "notes": "Grounded visually.",
                }
            ],
        ),
        _make_neon_record(
            "dev_002",
            domain="architecture",
            subcategory="building_landmark",
            skills=["cultural_historical_geographical_knowledge"],
            evidence=["external_knowledge"],
            country_source="question",
            country_name="Morocco",
            answerability="requires_external_knowledge",
            required_claims=[
                {
                    "claim": "Identify historic landmark.",
                    "evidence": ["external_knowledge"],
                    "support": "external_needed",
                    "notes": "Requires external knowledge.",
                }
            ],
        ),
        _make_neon_record(
            "dev_003",
            domain="everyday_life",
            subcategory="daily_life_landscape",
            skills=["reasoning"],
            intent_primary="explanation",
            compound=True,
            intent_secondary="description",
            answerability="partially_answerable",
            reference_uncertainty="unsupported_detail",
            required_claims=[
                {
                    "claim": "Unsupported detail in reference.",
                    "evidence": ["direct_visual"],
                    "support": "unsupported",
                    "notes": "Not supported visually.",
                }
            ],
        ),
        _make_neon_record(
            "dev_004",
            domain="other_or_unknown",
            subcategory="unknown",
            skills=[],
            answerability="unanswerable",
            reference_uncertainty="missing_or_unusable",
            required_claims=[],
        ),
    ]
    neon_path = tmp_path / "dev1000.jsonl"
    neon_path.write_bytes(
        ("\n".join(json.dumps(r, ensure_ascii=False) for r in neon_records) + "\n").encode("utf-8")
    )

    def _mutate_both_scores_and_expect_fail(field: str, bad_value, match: str):
        fa = tmp_path / f"mut_a_{field}.json"
        fb = tmp_path / f"mut_b_{field}.json"
        da = json.loads(scores_a.read_text(encoding="utf-8"))
        db = json.loads(scores_b.read_text(encoding="utf-8"))
        da["provenance"][field] = bad_value
        db["provenance"][field] = bad_value
        fa.write_text(json.dumps(da), encoding="utf-8")
        fb.write_text(json.dumps(db), encoding="utf-8")
        with pytest.raises((ScorerProvenanceError, JoinValidationError), match=match):
            run_paired_analysis(
                parquet_path=parquet,
                pred_a_path=pred_a,
                scores_a_path=fa,
                pred_b_path=pred_b,
                scores_b_path=fb,
                neon_jsonl_path=neon_path,
                weak_cutoff=0.60,
                output_dir=tmp_path / f"out_fail_{field}",
                expected_parquet_sha256=p_sha,
                expected_ids_lf_sha256=ids_sha,
                expected_row_count=4,
                expected_official_revision=fake_head,
                smoke_count_override=2,
            )

    # All of these MUST fail even when BOTH Model A and Model B have identically forged digests!
    _mutate_both_scores_and_expect_fail("stage", "smoke", "stage")
    _mutate_both_scores_and_expect_fail("parquet_ids_lf_sha256", "e" * 64, "parquet_ids_lf_sha256")
    _mutate_both_scores_and_expect_fail("source_code_sha256", "f" * 64, "source_code_sha256")
    _mutate_both_scores_and_expect_fail("config_sha256", "1" * 64, "config_sha256")
    _mutate_both_scores_and_expect_fail("pair_manifest_sha256", "2" * 64, "pair_manifest_sha256")
    _mutate_both_scores_and_expect_fail("model_manifest_sha256", "3" * 64, "model_manifest_sha256")
    _mutate_both_scores_and_expect_fail("gpu_device_name", None, "requires an L4 GPU")

    # Swapped sides rejected
    with pytest.raises((JoinValidationError, ScorerProvenanceError)):
        run_paired_analysis(
            parquet_path=parquet,
            pred_a_path=pred_b,
            scores_a_path=scores_b,
            pred_b_path=pred_a,
            scores_b_path=scores_a,
            neon_jsonl_path=neon_path,
            weak_cutoff=0.60,
            output_dir=tmp_path / "swapped",
            expected_parquet_sha256=p_sha,
            expected_ids_lf_sha256=ids_sha,
            expected_row_count=4,
            expected_official_revision=fake_head,
            smoke_count_override=2,
        )

    # Valid strict join & full report generation
    out_dir = tmp_path / "analysis"
    summary = run_paired_analysis(
        parquet_path=parquet,
        pred_a_path=pred_a,
        scores_a_path=scores_a,
        pred_b_path=pred_b,
        scores_b_path=scores_b,
        neon_jsonl_path=neon_path,
        weak_cutoff=0.60,
        output_dir=out_dir,
        expected_parquet_sha256=p_sha,
        expected_ids_lf_sha256=ids_sha,
        expected_row_count=4,
        expected_official_revision=fake_head,
        smoke_count_override=2,
    )

    overall = summary["overall"]
    assert overall["n"] == 4
    assert overall["triage_only"] is True
    assert overall["both_weak_n"] == 1
    assert overall["only_a_weak_n"] == 2
    assert overall["only_b_weak_n"] == 1
    assert overall["one_weak_n"] == 3
    assert overall["neither_weak_n"] == 0
    assert summary["model_a"] == "Qwen/Qwen3-VL-4B-Instruct"
    assert summary["model_b"] == "Qwen/Qwen3-VL-8B-Instruct"
    assert "8B" in overall["delta_f1_definition"] and "4B" in overall["delta_f1_definition"]
    # Explicit B minus A (8B - 4B) delta sign verification:
    # dev_001: 8B=0.5, 4B=1.0 -> delta=-0.5 (4B better)
    # dev_002: 8B=1.0, 4B=0.0 -> delta=+1.0 (8B better)
    # dev_003: 8B=1.0, 4B=0.5 -> delta=+0.5 (8B better)
    # dev_004: 8B=0.0, 4B=0.0 -> delta=0.0  (tie)
    assert overall["b_better_count"] == 2
    assert overall["a_better_count"] == 1
    assert overall["tie_count"] == 1
    joined_rows = json.loads((out_dir / "joined_per_id.json").read_text(encoding="utf-8"))
    by_joined = {r["id"]: r for r in joined_rows}
    assert by_joined["dev_001"]["delta_f1"] == pytest.approx(-0.5, abs=1e-5)
    assert by_joined["dev_002"]["delta_f1"] == pytest.approx(1.0, abs=1e-5)
    assert by_joined["dev_003"]["delta_f1"] == pytest.approx(0.5, abs=1e-5)
    assert by_joined["dev_004"]["delta_f1"] == 0.0
    assert summary["provenance"]["scores_a"]["prompt_sha256"] == EXPECTED_PROMPT_SHA256
    assert summary["unattributed_counts"]["intent_secondary_null_count"] == 3
    assert summary["unattributed_counts"]["skills_empty_list_count"] == 1
    assert summary["unattributed_counts"]["country_name_null_count"] == 3

    for rel_plot in summary["plots"].values():
        svg_text = (out_dir / rel_plot).read_text(encoding="utf-8")
        assert svg_text.startswith("<svg ") and "</svg>" in svg_text
        assert "Qwen3-VL-8B-Instruct" in svg_text
        assert "Qwen3-VL-4B-Instruct" in svg_text
        assert "27B" not in svg_text

    with (out_dir / "human_review_required_claims.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    by_id = {r["sample_id"]: r for r in rows}
    assert "\u2028" in by_id["dev_001"]["claim_text"]
    assert by_id["dev_001"]["suspect_recognition"] == "True"
    assert by_id["dev_002"]["suspect_cultural_knowledge"] == "True"
    assert by_id["dev_003"]["suspect_unsupported"] == "True"
    assert by_id["dev_003"]["suspect_reasoning"] == "True"
    assert by_id["dev_004"]["suspect_missing"] == "True"
    for row in rows:
        assert row["evidence_tier"] == "machine_provisional_suspect"
        assert row["machine_provisional"] == "True"
        assert row["verified_status"] == "unverified"
        assert row["verified_categories"] == ""
        assert row["verified_evidence_basis"] == ""
        assert row["verified_reviewer"] == ""


def test_strict_neon_crlf_hash_and_error_cases(tmp_path):
    base = _make_neon_record(
        "dev_001",
        domain="food_beverage",
        subcategory="dish_beverage",
        skills=["visual_perception"],
    )

    def _write_and_check(records, match):
        p = tmp_path / "bad_neon.jsonl"
        p.write_text("\n".join(records) + "\n", encoding="utf-8")
        with pytest.raises(JoinValidationError, match=match):
            load_and_validate_neon_jsonl(p)

    canonical_sha = annotation_sha256_bytes(annotation_canonical_json(base["pass_a"]).encode("utf-8"))
    assert canonical_sha != base["pass_a_sha256"]
    _write_and_check([json.dumps({**base, "pass_a_sha256": canonical_sha})], "pass_a_sha256 mismatch")

    _write_and_check([json.dumps({**base, "split": "train"})], "wrong split")
    _write_and_check([json.dumps({**base, "model": "other-model"})], "wrong model")
    _write_and_check([json.dumps({**base, "protocol_fingerprint": "0" * 64})], "protocol_fingerprint")
    _write_and_check([json.dumps({**base, "provenance": "not-a-dict"})], "provenance")
    _write_and_check([json.dumps(base), json.dumps(base)], "duplicate sample_id")

    bad_inner = json.loads(json.dumps(base))
    bad_inner["pass_a"]["sample_id"] = "dev_999"
    _write_and_check([json.dumps(bad_inner)], "does not match outer sample_id")

    bad_schema = json.loads(json.dumps(base))
    bad_schema["pass_a"]["subcategory"] = "building_landmark"
    bad_schema["pass_a_sha256"] = neon_raw_record_sha256(bad_schema["pass_a"])
    _write_and_check([json.dumps(bad_schema)], "pass_a schema validation failed")

    bad_nan = json.dumps(base).replace('"subject_count": 1', '"subject_count": NaN')
    _write_and_check([bad_nan], "invalid strict JSON")
