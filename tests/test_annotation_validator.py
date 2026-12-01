import json

from jsonschema import Draft202012Validator
import pytest

from annotation.validator import SCHEMA_PATHS, build_schemas, load_taxonomy, main, prepare_input

TAXONOMY = load_taxonomy()
SCHEMAS = build_schemas(TAXONOMY)
VAL_A = Draft202012Validator(SCHEMAS["a"])
VAL_B = Draft202012Validator(SCHEMAS["b"])

DOMAINS = {code: set(domain["subcategories"]) for code, domain in TAXONOMY["axes"]["domains"].items()}

def _valid_a(**overrides):
    return {
        "sample_id": "fixture", "taxonomy_version": "0.2", "pass": "A",
        "domain": "food_beverage", "subcategory": "dish_beverage",
        "intent_primary": "identification", "intent_secondary": None, "compound": False,
        "skills": ["visual_perception"], "evidence": ["direct_visual"], "evidence_notes": "Test cue",
        "country": {"name": None, "attributed_to": None, "source": "none", "basis": None},
        "image_attributes": {"type": "photo", "subject_count": 1, "flags": []},
        **overrides,
    }

def _valid_b(**overrides):
    return {
        "sample_id": "fixture", "taxonomy_version": "0.2", "pass": "B", "answer_type": "name",
        "required_claims": [{"claim": "It is a dish", "evidence": ["direct_visual"], "support": "grounded", "notes": "Visible"}],
        "extra_reference_details": [], "answerability": "answerable",
        "reference_uncertainty": "none_observed", "disagreement_notes": None,
        **overrides,
    }

def test_committed_schemas_draft_2020_12_and_reproducible():
    assert set(SCHEMA_PATHS) >= {"a", "b"}
    assert build_schemas(load_taxonomy()) == SCHEMAS
    for key in ("a", "b"):
        path = SCHEMA_PATHS[key]
        assert path.is_file()
        committed = json.loads(path.read_text(encoding="utf-8"))
        assert "2020-12" in committed.get("$schema", "")
        Draft202012Validator.check_schema(committed)
        assert committed == SCHEMAS[key]

def test_valid_baseline_and_all_taxonomy_domain_subcategory_pairs():
    assert VAL_A.is_valid(_valid_a()) and VAL_B.is_valid(_valid_b())
    assert len(DOMAINS) == 7
    for domain, subs in DOMAINS.items():
        assert subs
        for sub in subs:
            assert VAL_A.is_valid(_valid_a(domain=domain, subcategory=sub)), (domain, sub)

def test_standalone_domain_subcategory_mismatch_and_unknown():
    for domain, subs in DOMAINS.items():
        other_subs = sorted(set().union(*DOMAINS.values()) - subs)
        assert other_subs
        for subcategory in other_subs:
            assert not VAL_A.is_valid(_valid_a(domain=domain, subcategory=subcategory))
    assert not VAL_A.is_valid(_valid_a(domain="__unknown_domain__"))
    assert not VAL_A.is_valid(_valid_a(subcategory="__unknown_subcategory__"))

@pytest.mark.parametrize("field,value", [
    ("skills", ["visual_perception", "visual_perception"]), ("skills", ["__unknown__"]),
    ("evidence", []), ("evidence", ["direct_visual", "direct_visual"]), ("evidence", ["__unknown__"]),
])
def test_pass_a_duplicate_labels_and_invalid_evidence(field, value):
    assert not VAL_A.is_valid(_valid_a(**{field: value}))

def test_pass_a_country_missing_basis():
    base = {"name": "Jordan", "attributed_to": "landmark location", "source": "question", "basis": "Explicit cue"}
    assert VAL_A.is_valid(_valid_a(country=base))
    assert not VAL_A.is_valid(_valid_a(country={**base, "basis": None}))
    assert not VAL_A.is_valid(_valid_a(country={k: v for k, v in base.items() if k != "basis"}))
    assert not VAL_A.is_valid(_valid_a(country={**base, "source": "none"}))

@pytest.mark.parametrize("compound,secondary,ok", [
    (False, None, True), (True, "description", True), (False, "description", False),
    (True, None, True), (True, "identification", False), (False, "identification", False),
])
def test_pass_a_duplicate_intent_and_noncompound_secondary(compound, secondary, ok):
    assert VAL_A.is_valid(_valid_a(compound=compound, intent_secondary=secondary)) is ok

def test_unresolved_subject_can_have_no_inferred_skill():
    assert VAL_A.is_valid(_valid_a(domain="other_or_unknown", subcategory="unknown", skills=[]))

@pytest.mark.parametrize("ans_type,unc,ok", [
    ("unknown", "missing_or_unusable", True), ("unknown", "none_observed", False),
    ("name", "missing_or_unusable", False), ("name", "none_observed", False),
])
def test_pass_b_empty_claims_and_unknown_cases(ans_type, unc, ok):
    assert VAL_B.is_valid(_valid_b(answer_type=ans_type, reference_uncertainty=unc, required_claims=[])) is ok

@pytest.mark.parametrize("mut", [
    lambda r: r["required_claims"][0].pop("evidence"),
    lambda r: r["required_claims"][0].__setitem__("evidence", []),
    lambda r: r["required_claims"][0].__setitem__("evidence", ["direct_visual", "direct_visual"]),
    lambda r: r.__setitem__("answer_type", "__unknown__"),
    lambda r: r.__setitem__("answerability", "__unknown__"),
    lambda r: r.__setitem__("reference_uncertainty", "__unknown__"),
])
def test_pass_b_missing_claim_evidence_and_unknown_enums(mut):
    rec = _valid_b()
    mut(rec)
    assert not VAL_B.is_valid(rec)

@pytest.mark.parametrize("p,field", [("a", k) for k in _valid_a()] + [("b", k) for k in _valid_b()])
def test_missing_required_fields(p, field):
    rec = _valid_a() if p == "a" else _valid_b()
    del rec[field]
    assert not (VAL_A if p == "a" else VAL_B).is_valid(rec)

@pytest.mark.parametrize("p,extra", [
    ("a", {"answer_type": "name"}), ("a", {"extra": 1}), ("a", {"pass": "B"}),
    ("b", {"domain": "food_beverage"}), ("b", {"extra": 1}), ("b", {"pass": "A"}),
])
def test_cross_pass_extra_and_strict_schema(p, extra):
    rec = _valid_a(**extra) if p == "a" else _valid_b(**extra)
    assert not (VAL_A if p == "a" else VAL_B).is_valid(rec)

class _AnswerTrapRow(dict):
    def __getitem__(self, k):
        if k == "answer":
            raise AssertionError("Pass A must not read answer")
        return super().__getitem__(k)

    def get(self, k, default=None):
        if k == "answer":
            raise AssertionError("Pass A must not read answer")
        return super().get(k, default)

def test_prepare_input_blind_a_and_b():
    row = {"id": "s1", "image": "images/dish.jpg", "question": "What dish?", "answer": "Ramen"}
    assert prepare_input("a", _AnswerTrapRow(row)) == {"image": "images/dish.jpg", "question": "What dish?"}
    assert prepare_input("a", row) == prepare_input("a", {**row, "answer": "Rice"})
    assert prepare_input("b", row) == {"image": "images/dish.jpg", "question": "What dish?", "reference_answer": "Ramen"}
    with pytest.raises((ValueError, KeyError)):
        prepare_input("c", row)

@pytest.mark.parametrize("p,jsonl", [("a", False), ("b", False), ("a", True), ("b", True)])
def test_cli_valid_json_and_jsonl(tmp_path, p, jsonl):
    fn = _valid_a if p == "a" else _valid_b
    path = tmp_path / (f"ok_{p}.jsonl" if jsonl else f"ok_{p}.json")
    body = f"{json.dumps(fn(sample_id='s1'))}\n{json.dumps(fn(sample_id='s2'))}\n" if jsonl else json.dumps(fn())
    path.write_text(body, encoding="utf-8")
    assert main(["--pass", p, str(path)]) == 0

_DUP = json.dumps(_valid_a(sample_id="d"))
_DUP_KEY = _DUP.replace('"sample_id": "d"', '"sample_id": "d", "sample_id": "d"', 1)

@pytest.mark.parametrize("p,name,body", [
    ("a", "bad_a.json", json.dumps(_valid_a(domain="__bad__"))),
    ("b", "bad_b.json", json.dumps(_valid_b(required_claims=[]))),
    ("a", "wrong_pass.json", json.dumps(_valid_b())),
    ("a", "malformed.json", '{"sample_id": '),
    ("a", "malformed.jsonl", f"{json.dumps(_valid_a())}\n{{bad\n"),
    ("a", "dup.jsonl", f"{_DUP}\n{_DUP_KEY}\n"),
    ("a", "nan.json", json.dumps(_valid_a()).replace('"subject_count": 1', '"subject_count": NaN')),
    ("a", "inf.json", json.dumps(_valid_a()).replace('"subject_count": 1', '"subject_count": Infinity')),
    ("a", "bad_line2.jsonl", f"{json.dumps(_valid_a(sample_id='s1'))}\n{json.dumps(_valid_a(sample_id='s2', evidence=[]))}\n"),
    ("a", "empty.json", ""),
    ("a", "empty.jsonl", "  \n\n"),
])
def test_cli_invalid_inputs(tmp_path, capsys, p, name, body):
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    rc = main(["--pass", p, str(path)])
    out, err = capsys.readouterr()
    assert rc != 0 and (out or err)
    if name == "bad_line2.jsonl":
        assert ":2: $.evidence:" in err
