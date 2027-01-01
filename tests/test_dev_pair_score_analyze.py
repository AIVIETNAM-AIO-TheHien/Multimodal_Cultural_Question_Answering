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
    neon_raw_record_sha256,
    run_paired_analysis,
)
from src.dev_pair_manifest import (
    EXPECTED_BERTSCORE_HUB_REVISION,
    EXPECTED_NEON_MODEL,
    EXPECTED_NEON_PROTOCOL_FINGERPRINT,
    EXPECTED_PROMPT_SHA256,
    ManifestDriftError,
    sha256_file,
    sha256_ids_lf,
)
from src.dev_pair_runner import run_dev_pair
from src.dev_pair_score import (
    ScorerProvenanceError,
    run_isolated_cpu_scorer,
    score_predictions_in_process,
    verify_clean_official_checkout,
    verify_score_provenance,
)
from src.dev_pair_worker import run_worker_request
from src.evaluation import OFFICIAL_REVISION


def _init_fake_official_repo(repo_dir: Path) -> str:
    """Create a minimal clean git repo implementing the exact organizer scorer interface."""
    (repo_dir / "scorer").mkdir(parents=True, exist_ok=True)
    (repo_dir / "format_checker").mkdir(parents=True, exist_ok=True)
    (repo_dir / "requirements.txt").write_text("bert-score==0.3.13\n", encoding="utf-8")
    (repo_dir / "format_checker" / "check_format.py").write_text("print('ok')\n", encoding="utf-8")

    (repo_dir / "scorer" / "backbone.py").write_text(
        '''
from __future__ import annotations
import json
from pathlib import Path

HUB_MODEL = "jhu-clsp/mmBERT-base"
HUB_REVISION = "c5955035435e2bf121cde7f3c8863ef52ff35d82"
NUM_LAYERS = 17
BATCH_SIZE = 64
MAX_CHARS = 5000
CALL_LOG = {"score_calls": [], "pin_revisions": []}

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
    preds = {}
    for row in rows:
        rid = str(row["id"]).strip()
        if rid in preds:
            raise ValueError(f"duplicate id {rid}")
        preds[rid] = _clean(row["answer"])
    missing = gold_ids - set(preds)
    extra = set(preds) - gold_ids
    if missing or extra:
        raise ValueError(f"id mismatch: missing={len(missing)}, extra={len(extra)}")
    return form_lang or "en", preds

class _StubScorer:
    def score(self, cands, refs, verbose=False, batch_size=64):
        assert verbose is False
        assert batch_size == BATCH_SIZE
        CALL_LOG["score_calls"].append((list(cands), list(refs), verbose, batch_size))
        p, r, f = [], [], []
        for cand, ref in zip(cands, refs):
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
        "evidence_notes": "Synthetic evidence note.",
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
    # Real Neon contract: SHA-256 of raw Windows indent=2 CRLF bytes (no trailing newline), insertion order.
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


def test_scorer_does_not_require_pyyaml():
    """Standalone organizer scorer venv lacks PyYAML; dev_pair_score must import cleanly without yaml."""
    script = (
        "import sys; sys.modules['yaml'] = None; "
        "import src.dev_pair_score as s; "
        "assert hasattr(s, 'score_predictions_in_process')"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_cpu_scorer_official_checkout_env_guard_manifest_and_blank_zero(tmp_path, monkeypatch):
    official_dir = tmp_path / "official"
    fake_head = _init_fake_official_repo(official_dir)

    # Wrong revision rejected against OFFICIAL_REVISION
    with pytest.raises(ScorerProvenanceError, match="revision mismatch"):
        verify_clean_official_checkout(official_dir, expected_revision=OFFICIAL_REVISION)

    # Dirty checkout rejected
    (official_dir / "scorer" / "score.py").write_text("# dirty\n", encoding="utf-8")
    with pytest.raises(ScorerProvenanceError, match="dirty"):
        verify_clean_official_checkout(official_dir, expected_revision=fake_head)
    subprocess.run(["git", "-C", str(official_dir), "checkout", "--", "scorer/score.py"], check=True)

    # Separate environment guard refuses same Python executable
    with pytest.raises(ScorerProvenanceError, match="Separate scorer environment required"):
        run_isolated_cpu_scorer(
            scorer_python=Path(sys.executable),
            official_dir=official_dir,
            parquet_path=tmp_path / "dev.parquet",
            prediction_path=tmp_path / "pred.json",
            output_json=tmp_path / "scores.json",
        )

    items = [
        {"id": "dev_002", "image": "images/a.png", "question": "Q2?", "answer": "alpha beta"},
        {"id": "dev_001", "image": "images/b.png", "question": "Q1?", "answer": "gamma delta"},
        {"id": "dev_003", "image": "images/c.png", "question": "Q3?", "answer": "epsilon zeta"},
    ]
    parquet, p_sha, ids_sha = _make_dev_parquet(tmp_path / "data", items)

    pred_path = tmp_path / "pred.json"
    pred_path.write_text(
        json.dumps(
            [
                {"id": "dev_002", "answer": "alpha beta", "lang": "en"},
                {"id": "dev_001", "answer": "   ", "lang": "en"},  # blank -> MUST score 0.0
                {"id": "dev_003", "answer": "epsilon other", "lang": "en"},
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    # Ambient MMCQA_MODEL_DIR must be stripped so pin_weights(HUB_REVISION) is never bypassed!
    monkeypatch.setenv("MMCQA_MODEL_DIR", "/tmp/untrusted_bypass_dir")

    # Production requires prediction manifest
    with pytest.raises(ScorerProvenanceError, match="requires --prediction-manifest"):
        score_predictions_in_process(
            official_dir=official_dir,
            parquet_path=parquet,
            prediction_path=pred_path,
            output_json=tmp_path / "scores_missing_manifest.json",
            stage="full-dev",
            require_prediction_manifest=True,
            expected_official_revision=fake_head,
            expected_parquet_sha256=p_sha,
            expected_ids_lf_sha256=ids_sha,
            expected_row_count=3,
        )

    out_json = tmp_path / "scores" / "model_a.json"
    result = score_predictions_in_process(
        official_dir=official_dir,
        parquet_path=parquet,
        prediction_path=pred_path,
        output_json=out_json,
        stage="full-dev",
        model_id="Qwen/Qwen3-VL-4B-Instruct",
        model_revision="ebb281ec70b05090aa6165b016eac8ec08e71b17",
        require_prediction_manifest=False,
        expected_official_revision=fake_head,
        expected_parquet_sha256=p_sha,
        expected_ids_lf_sha256=ids_sha,
        expected_row_count=3,
    )
    assert os.environ.get("MMCQA_MODEL_DIR") is None
    assert [row["id"] for row in result["per_id"]] == ["dev_001", "dev_002", "dev_003"]
    by_id = {row["id"]: row for row in result["per_id"]}
    assert by_id["dev_001"]["is_empty"] is True
    assert by_id["dev_001"]["bert_score_f1"] == 0.0
    assert by_id["dev_002"]["bert_score_f1"] == 1.0
    assert by_id["dev_003"]["bert_score_f1"] == 0.5
    assert result["provenance"]["hub_revision"] == EXPECTED_BERTSCORE_HUB_REVISION
    assert result["provenance"]["device"] == "cpu"
    assert out_json.with_suffix(".csv").is_file()

    verify_score_provenance(
        out_json,
        expected_official_revision=fake_head,
        expected_parquet_sha256=p_sha,
        expected_prediction_path=pred_path,
        expected_model_id="Qwen/Qwen3-VL-4B-Instruct",
    )

    # Tampered score JSON fails provenance check
    tampered = json.loads(out_json.read_text(encoding="utf-8"))
    tampered["per_id"][1]["bert_score_f1"] = 0.123
    tampered_path = tmp_path / "tampered_scores.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ScorerProvenanceError, match="per_id_scores_sha256"):
        verify_score_provenance(tampered_path, expected_official_revision=fake_head)


def test_end_to_end_worker_to_scorer_to_strict_analysis_and_side_guards(tmp_path, monkeypatch):
    """End-to-end: actual run_dev_pair exports -> CPU scorer with export manifest -> strict Neon join."""
    assert load_protocol_snapshot().protocol_fingerprint == EXPECTED_NEON_PROTOCOL_FINGERPRINT
    official_dir = tmp_path / "official"
    fake_head = _init_fake_official_repo(official_dir)

    items = [
        {"id": "dev_001", "image": "images/1.png", "question": "Q1?", "answer": "alpha beta"},
        {"id": "dev_002", "image": "images/2.png", "question": "Q2?", "answer": "gamma delta"},
        {"id": "dev_003", "image": "images/3.png", "question": "Q3?", "answer": "epsilon zeta"},
        {"id": "dev_004", "image": "images/4.png", "question": "Q4?", "answer": "eta theta"},
    ]
    data_root = tmp_path / "data"
    parquet, p_sha, ids_sha = _make_dev_parquet(data_root, items)

    # Answers by (model_id, question) -> exact deterministic F1s after scoring:
    # A (4B):  dev_001=1.0, dev_002=0.0 (blank), dev_003=0.5, dev_004=0.0
    # B (27B): dev_001=0.5, dev_002=1.0,         dev_003=1.0, dev_004=0.0
    answer_table = {
        ("Qwen/Qwen3-VL-4B-Instruct", "Q1?"): "alpha beta",
        ("Qwen/Qwen3-VL-4B-Instruct", "Q2?"): "",
        ("Qwen/Qwen3-VL-4B-Instruct", "Q3?"): "epsilon wrong",
        ("Qwen/Qwen3-VL-4B-Instruct", "Q4?"): "wrong wrong",
        ("Qwen/Qwen3.6-27B", "Q1?"): "alpha wrong",
        ("Qwen/Qwen3.6-27B", "Q2?"): "gamma delta",
        ("Qwen/Qwen3.6-27B", "Q3?"): "epsilon zeta",
        ("Qwen/Qwen3.6-27B", "Q4?"): "nope nope",
    }

    class _FakeOOM(RuntimeError):
        pass

    backend = {
        "ensure_single_gpu": lambda: None,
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
        require_nonempty_smoke=False,  # dev_002 intentionally empty to test blank->0.0
        worker_executor=fake_executor,
        expected_parquet_sha256=p_sha,
        expected_ids_lf_sha256=ids_sha,
        expected_row_count=4,
        smoke_count_override=2,
    )
    assert pair_summary["status"] == "complete"

    m_a = pair_summary["models"][0]["stages"]["full-dev"]
    m_b = pair_summary["models"][1]["stages"]["full-dev"]
    pred_a = run_out / m_a["prediction_path"]
    man_a = run_out / m_a["prediction_manifest_path"]
    pred_b = run_out / m_b["prediction_path"]
    man_b = run_out / m_b["prediction_manifest_path"]

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    scores_a = tmp_path / "scores_a.json"
    scores_b = tmp_path / "scores_b.json"

    # Tampered prediction manifest rows_sha256 rejected by scorer
    bad_man = tmp_path / "bad_man.json"
    bad_man_data = json.loads(man_a.read_text(encoding="utf-8"))
    bad_man_data["rows_sha256"] = "0" * 64
    bad_man.write_text(json.dumps(bad_man_data), encoding="utf-8")
    with pytest.raises(ManifestDriftError, match="rows_sha256 mismatch"):
        score_predictions_in_process(
            official_dir=official_dir,
            parquet_path=parquet,
            prediction_path=pred_a,
            prediction_manifest_path=bad_man,
            require_prediction_manifest=True,
            output_json=tmp_path / "should_fail.json",
            stage="full-dev",
            model_id="Qwen/Qwen3-VL-4B-Instruct",
            model_revision="ebb281ec70b05090aa6165b016eac8ec08e71b17",
            expected_official_revision=fake_head,
            expected_parquet_sha256=p_sha,
            expected_ids_lf_sha256=ids_sha,
            expected_row_count=4,
        )

    # Score actual worker outputs with full export manifest verification
    score_predictions_in_process(
        official_dir=official_dir,
        parquet_path=parquet,
        prediction_path=pred_a,
        prediction_manifest_path=man_a,
        require_prediction_manifest=True,
        output_json=scores_a,
        stage="full-dev",
        model_id="Qwen/Qwen3-VL-4B-Instruct",
        model_revision="ebb281ec70b05090aa6165b016eac8ec08e71b17",
        expected_official_revision=fake_head,
        expected_parquet_sha256=p_sha,
        expected_ids_lf_sha256=ids_sha,
        expected_row_count=4,
    )
    score_predictions_in_process(
        official_dir=official_dir,
        parquet_path=parquet,
        prediction_path=pred_b,
        prediction_manifest_path=man_b,
        require_prediction_manifest=True,
        output_json=scores_b,
        stage="full-dev",
        model_id="Qwen/Qwen3.6-27B",
        model_revision="1cda14dd71a3f47115850eb790f416f165da1cb5",
        expected_official_revision=fake_head,
        expected_parquet_sha256=p_sha,
        expected_ids_lf_sha256=ids_sha,
        expected_row_count=4,
    )

    neon_records = [
        _make_neon_record(
            "dev_001",
            domain="food_beverage",
            subcategory="dish_beverage",
            skills=["visual_perception", "entity_recognition"],
            answerability="answerable",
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
    neon_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in neon_records) + "\n",
        encoding="utf-8",
    )

    # Reject swapped model sides (27B as A, 4B as B)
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
        )

    # Reject identical model sides (4B as both A and B)
    with pytest.raises((JoinValidationError, ScorerProvenanceError)):
        run_paired_analysis(
            parquet_path=parquet,
            pred_a_path=pred_a,
            scores_a_path=scores_a,
            pred_b_path=pred_a,
            scores_b_path=scores_a,
            neon_jsonl_path=neon_path,
            weak_cutoff=0.60,
            output_dir=tmp_path / "identical",
            model_b_label="Qwen/Qwen3-VL-4B-Instruct",
            expected_parquet_sha256=p_sha,
            expected_ids_lf_sha256=ids_sha,
            expected_row_count=4,
            expected_official_revision=fake_head,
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
    )

    overall = summary["overall"]
    assert overall["n"] == 4
    assert overall["triage_only"] is True
    assert overall["weak_cutoff"] == 0.60
    assert overall["both_weak_n"] == 1
    assert overall["only_a_weak_n"] == 2
    assert overall["only_b_weak_n"] == 1
    assert overall["one_weak_n"] == 3
    assert overall["neither_weak_n"] == 0
    assert summary["provenance"]["scores_a"]["prompt_sha256"] == EXPECTED_PROMPT_SHA256

    # No fake missing labels
    assert summary["unattributed_counts"]["intent_secondary_null_count"] == 3
    assert summary["unattributed_counts"]["skills_empty_list_count"] == 1
    assert summary["unattributed_counts"]["country_name_null_count"] == 3

    for rel_plot in summary["plots"].values():
        svg_text = (out_dir / rel_plot).read_text(encoding="utf-8")
        assert svg_text.startswith("<svg ") and "</svg>" in svg_text

    # Required-claims human review sheet separates machine-provisional suspect vs verified columns
    with (out_dir / "human_review_required_claims.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    by_id = {r["sample_id"]: r for r in rows}
    assert by_id["dev_001"]["suspect_recognition"] == "True"
    assert by_id["dev_002"]["suspect_cultural_knowledge"] == "True"
    assert by_id["dev_002"]["suspect_missing"] == "True"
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

    # Canonical JSON hash (wrong) must be rejected; only raw Windows indent=2 CRLF bytes hash passes!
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
